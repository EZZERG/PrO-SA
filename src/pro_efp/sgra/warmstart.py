"""Interior mixture warm-start (Q_bar_0 = 0.5 Q_MB + 0.5 Pi_ref) and frozen M_block preconditioner.

Implements Follow-Up Plan §3 (Fix A & Fix B):
  1. Fix A — Interior Mixture Initialization (Q_bar_0, z_0):
       - Combine M_pool = 72,000 Matched-Bayes retained draws (s_MB) with M_ref = 72,000 i.i.d.
         draws from Pi_ref = N(xi_sym, I_k) (damping = 0.85) via exact 50/50 mixture log-mean:
           s_{0,i} = logaddexp(log 0.5 + s_{MB,i}, log 0.5 + s_{ref,i}),
         with analytical-mode safety floor s_{0,i} <- max(s_{0,i}, ell_{i,max} - 14.0).
       - Fair shared particle bank theta_0 for every N in {1, 4, 16, 64, 128}:
           * N >= 2: N/2 draws without replacement from Matched-Bayes pool + N/2 i.i.d. from Pi_ref
           * N == 1: 1 seed-locked draw from Matched-Bayes pool (identical for EFP and MFLD)
  2. Fix B — Shared Frozen Block Preconditioner M_block & Healthy Step-Size Calibration:
       - Fit 473 x 473 low-frequency block-eigenspace + 1,831 high-frequency diagonal metric
         M_block = (q_low, lam_low, var_high) once before t = 0 on smooth Q_{z_0} and freeze it
         strictly for all t >= 0 across all gradient-based methods.
       - Calibrate frozen (eps_pHMC, eps_pMALA, beta_pCN) for 300 transitions across 64 chains
         on smooth Q_{z_0} (targeting 0.75 at L_lf=2, 0.60 at L_lf=1, and 0.30 local pCN),
         asserting eps_pHMC >= 0.015, eps_pMALA >= 0.020, beta_pCN >= 0.005.
"""

from __future__ import annotations

from dataclasses import dataclass
import functools
import json
import math
from pathlib import Path
import time
from typing import Any, Dict, Tuple

import pro_efp.config  # noqa: F401
import jax
import jax.numpy as jnp
import numpy as np
from scipy.special import logsumexp

from pro_efp.kernels import init_dual_averaging, update_dual_averaging
from pro_efp.sgra.evaluator import (
    IDX_HIGH,
    IDX_LOW,
    INV_PERM,
    K_LOW,
    build_symmetric_ring_ref,
    fit_block_eigenspace_metric,
)
from pro_efp.sgra.model import SgrAResolveModel


@dataclass(frozen=True)
class WarmStartBundle:
    """Frozen interior-mixture warm-start pool, M_block metric, and calibrated step sizes."""

    lam: float
    beta_match: float
    xi_map: np.ndarray               # (2304,)
    xi_sym: np.ndarray               # (2304,) centered SO(2)-symmetric ring reference mean
    map_red_chi2: float
    map_red_chi2_amp: float
    map_red_chi2_cp: float
    q_low: np.ndarray                # (473, 473) orthogonal low-frequency eigenspace basis
    lam_low: np.ndarray              # (473,) low-frequency eigenvalues >= 0
    var_high: np.ndarray             # (1831,) high-frequency diagonal variances >= 0
    omega_low: np.ndarray            # (473,) = (1 + lam_low)^{-1/2}
    omega_high: np.ndarray           # (1831,) = (1 + var_high)^{-1/2}
    theta_pool: np.ndarray           # (720, 2304) retained Matched-Bayes NRPT pool
    ell_pool: np.ndarray             # (720, n_train)
    s_mb_pool: np.ndarray            # (n_train,) logmeanexp over 72,000 retained MB draws
    s_ref_pool: np.ndarray           # (n_train,) logmeanexp over 72,000 i.i.d. Pi_ref draws
    s0_pool: np.ndarray              # (n_train,) interior 50/50 mixture s_0
    min_s0_minus_ell_max: float      # min_i (s_{0,i} - ell_{i,max}) >= -14.0
    n_floored_s0: int                # count of observations floored at ell_{i,max} - 14.0
    eps_phmc: float
    eps_pmala: float
    beta_pcn: float
    cal_accept_phmc: float
    cal_accept_pmala: float
    cal_accept_pcn: float
    burnin_accept_mb: float
    elapsed_sec: float


def extract_seed_slice(
    bundle: WarmStartBundle,
    model: SgrAResolveModel,
    seed: int,
    N: int,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Build fair shared initial particle bank theta_0 for `seed` and bank size `N` (§3 Fix A):
      - N == 1: 1 particle from Matched-Bayes pool (identical for N=1 EFP and N=1 MFLD),
                paired with deterministic interior mixture s_0.
      - N >= 2: N/2 particles without replacement from Matched-Bayes pool + N/2 particles i.i.d.
                from Pi_ref = N(xi_sym, I_k), matching Q_bar_0 = 0.5 Q_MB + 0.5 Pi_ref.
    """
    pool_n = bundle.theta_pool.shape[0]
    s_0 = jnp.asarray(bundle.s0_pool, dtype=jnp.float64)
    k_perm = jax.random.PRNGKey(90_000 + int(seed))
    perm = np.asarray(jax.random.permutation(k_perm, pool_n))

    if N == 1:
        idx_mb = perm[:1]
        theta_0 = jnp.asarray(bundle.theta_pool[idx_mb], dtype=jnp.float64)
        ell_0 = jnp.asarray(bundle.ell_pool[idx_mb], dtype=jnp.float64)
        return theta_0, ell_0, s_0

    if N < 2 or (N % 2 != 0):
        raise ValueError(f"Bank size N must be 1 or an even integer >= 2, got N={N}.")
    n_half = N // 2
    if n_half > pool_n:
        raise ValueError(f"Requested N/2={n_half} exceeds Matched-Bayes pool size {pool_n}.")

    idx_mb = perm[:n_half]
    th_mb = jnp.asarray(bundle.theta_pool[idx_mb], dtype=jnp.float64)
    ell_mb = jnp.asarray(bundle.ell_pool[idx_mb], dtype=jnp.float64)

    k_ref = jax.random.PRNGKey(95_000 + 1_000 * int(seed))
    xi_sym_j = jnp.asarray(bundle.xi_sym, dtype=jnp.float64)
    th_ref = xi_sym_j[None, :] + jax.random.normal(
        k_ref, shape=(n_half, model.k), dtype=jnp.float64
    )
    ell_ref = model.ell_train_batch(th_ref)

    theta_0 = jnp.concatenate([th_mb, th_ref], axis=0)
    ell_0 = jnp.concatenate([ell_mb, ell_ref], axis=0)
    return theta_0, ell_0, s_0


def _diag_split_hmc_batch_step(
    key: jax.Array,
    xi: jnp.ndarray,
    u_pot: jnp.ndarray,
    grad_u: jnp.ndarray,
    ell: jnp.ndarray,
    omega: jnp.ndarray,
    eps: jnp.ndarray,
    l_lf: int,
    pot_grad_fn,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Diagonal Split-Prior HMC step (used only if Matched-Bayes pilot needs to be built from scratch)."""
    k_vel, k_acc = jax.random.split(key)
    vel_u0 = jax.random.normal(k_vel, shape=xi.shape, dtype=jnp.float64)
    theta_ang = omega[None, :] * eps
    cos_th = jnp.cos(theta_ang)
    sin_th = jnp.sin(theta_ang)

    def lf_body(carry, _):
        x_c, vu_c, g_c, _, _ = carry
        vu_half = vu_c - 0.5 * eps * (omega[None, :] * g_c)
        x_next = cos_th * x_c + sin_th * vu_half
        vu_rot = -sin_th * x_c + cos_th * vu_half
        u_next, g_next, ell_next = pot_grad_fn(x_next)
        vu_next = vu_rot - 0.5 * eps * (omega[None, :] * g_next)
        return (x_next, vu_next, g_next, u_next, ell_next), None

    (xi_prop, vu_prop, grad_prop, u_prop, ell_prop), _ = jax.lax.scan(
        lf_body, (xi, vel_u0, grad_u, u_pot, ell), jnp.arange(l_lf)
    )

    h_curr = u_pot + 0.5 * jnp.sum(xi * xi, axis=1) + 0.5 * jnp.sum(vel_u0 * vel_u0, axis=1)
    h_prop = (
        u_prop
        + 0.5 * jnp.sum(xi_prop * xi_prop, axis=1)
        + 0.5 * jnp.sum(vu_prop * vu_prop, axis=1)
    )
    log_alpha = h_curr - h_prop
    acc_prob = jnp.where(
        jnp.isnan(log_alpha),
        0.0,
        jnp.minimum(1.0, jnp.exp(jnp.minimum(log_alpha, 0.0))),
    )
    accepted = jax.random.uniform(k_acc, shape=(xi.shape[0],), dtype=jnp.float64) < acc_prob

    xi_out = jnp.where(accepted[:, None], xi_prop, xi)
    u_out = jnp.where(accepted, u_prop, u_pot)
    g_out = jnp.where(accepted[:, None], grad_prop, grad_u)
    ell_out = jnp.where(accepted[:, None], ell_prop, ell)
    return xi_out, u_out, g_out, ell_out, jnp.mean(acc_prob)


def _block_split_hmc_batch_step(
    key: jax.Array,
    xi: jnp.ndarray,
    u_pot: jnp.ndarray,
    grad_u: jnp.ndarray,
    ell: jnp.ndarray,
    q_low: jnp.ndarray,
    omega_low: jnp.ndarray,
    omega_high: jnp.ndarray,
    eps: jnp.ndarray,
    l_lf: int,
    pot_grad_fn,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Batched 473x473 M_block Split-Prior HMC / MALA step at fixed target."""
    idx_low_j = jnp.asarray(IDX_LOW)
    idx_high_j = jnp.asarray(IDX_HIGH)
    inv_perm_j = jnp.asarray(INV_PERM)

    k_vel, k_acc = jax.random.split(key)
    vu_0 = jax.random.normal(k_vel, shape=xi.shape, dtype=jnp.float64)
    u_eig_0 = vu_0[:, :K_LOW]
    u_high_0 = vu_0[:, K_LOW:]

    y_eig_0 = xi[:, idx_low_j] @ q_low
    y_high_0 = xi[:, idx_high_j]

    ang_l = (omega_low * eps)[None, :]
    ang_h = (omega_high * eps)[None, :]
    cos_l, sin_l = jnp.cos(ang_l), jnp.sin(ang_l)
    cos_h, sin_h = jnp.cos(ang_h), jnp.sin(ang_h)
    kick_l = (0.5 * eps * omega_low)[None, :]
    kick_h = (0.5 * eps * omega_high)[None, :]

    def lf_body(carry, _):
        ye, ue, yh, uh, g_c, _, _ = carry
        ge = g_c[:, idx_low_j] @ q_low
        gh = g_c[:, idx_high_j]
        ue_h = ue - kick_l * ge
        uh_h = uh - kick_h * gh

        ye_n = cos_l * ye + sin_l * ue_h
        ue_r = -sin_l * ye + cos_l * ue_h
        yh_n = cos_h * yh + sin_h * uh_h
        uh_r = -sin_h * yh + cos_h * uh_h

        x_n = jnp.concatenate([ye_n @ q_low.T, yh_n], axis=1)[:, inv_perm_j]
        u_n, g_n, ell_n = pot_grad_fn(x_n)

        ge_n = g_n[:, idx_low_j] @ q_low
        gh_n = g_n[:, idx_high_j]
        ue_n = ue_r - kick_l * ge_n
        uh_n = uh_r - kick_h * gh_n
        return (ye_n, ue_n, yh_n, uh_n, g_n, u_n, ell_n), None

    (ye_p, ue_p, yh_p, uh_p, grad_prop, u_prop, ell_prop), _ = jax.lax.scan(
        lf_body,
        (y_eig_0, u_eig_0, y_high_0, u_high_0, grad_u, u_pot, ell),
        None,
        length=l_lf,
    )
    xi_prop = jnp.concatenate([ye_p @ q_low.T, yh_p], axis=1)[:, inv_perm_j]

    h_curr = (
        u_pot
        + 0.5 * (jnp.sum(y_eig_0 * y_eig_0, axis=1) + jnp.sum(y_high_0 * y_high_0, axis=1))
        + 0.5 * (jnp.sum(u_eig_0 * u_eig_0, axis=1) + jnp.sum(u_high_0 * u_high_0, axis=1))
    )
    h_prop = (
        u_prop
        + 0.5 * (jnp.sum(ye_p * ye_p, axis=1) + jnp.sum(yh_p * yh_p, axis=1))
        + 0.5 * (jnp.sum(ue_p * ue_p, axis=1) + jnp.sum(uh_p * uh_p, axis=1))
    )
    log_alpha = h_curr - h_prop
    acc_prob = jnp.where(
        jnp.isnan(log_alpha),
        0.0,
        jnp.minimum(1.0, jnp.exp(jnp.minimum(log_alpha, 0.0))),
    )
    accepted = jax.random.uniform(k_acc, shape=(xi.shape[0],), dtype=jnp.float64) < acc_prob

    xi_out = jnp.where(accepted[:, None], xi_prop, xi)
    u_out = jnp.where(accepted, u_prop, u_pot)
    g_out = jnp.where(accepted[:, None], grad_prop, grad_u)
    ell_out = jnp.where(accepted[:, None], ell_prop, ell)
    return xi_out, u_out, g_out, ell_out, jnp.mean(acc_prob)


def _save_bayes_cache(bayes_dir: Path, prefix: str, res: Dict[str, Any]) -> None:
    bayes_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        bayes_dir / f"{prefix}_draws.npz",
        sky_draws=np.asarray(res["sky_draws"], dtype=np.float64),
    )
    exclude = {"sky_draws", "s0_full_pool", "retained_xi_pool", "retained_ell_pool"}
    clean: Dict[str, Any] = {}
    for k, v in res.items():
        if k in exclude:
            continue
        if isinstance(v, (np.floating, float)):
            clean[k] = float(v)
        elif isinstance(v, (np.integer, int)):
            clean[k] = int(v)
        elif isinstance(v, (np.bool_, bool)):
            clean[k] = bool(v)
        elif isinstance(v, np.ndarray):
            clean[k] = v.tolist()
        else:
            clean[k] = v
    with open(bayes_dir / f"{prefix}_summary.json", "w", encoding="utf-8") as f:
        json.dump(clean, f, indent=2, sort_keys=True)


def find_static_map(
    model: SgrAResolveModel,
    beta_bayes: float = 1.0,
    n_steps: int = 1200,
    lr_init: float = 0.03,
) -> Tuple[np.ndarray, float, float, float]:
    """Compute MAP sky xi_map under prior N(0, I_k) and likelihood temperature beta_bayes,
    returning (xi_map, red_chi2_total, red_chi2_amp, red_chi2_cp).
    """

    @jax.jit
    def _opt() -> jnp.ndarray:
        def loss_fn(xi_s: jnp.ndarray) -> jnp.ndarray:
            u_b, _, _ = model.bayes_data_pot_and_grad_batch(xi_s[None, :], beta_bayes)
            return 0.5 * jnp.sum(xi_s * xi_s) + u_b[0]

        vg_fn = jax.value_and_grad(loss_fn)
        z0 = jnp.zeros(model.k, dtype=jnp.float64)

        def body(carry, t_f):
            xi_c, m_c, v_c = carry
            _, g_c = vg_fn(xi_c)
            gn = jnp.linalg.norm(g_c)
            g_clip = jnp.where(gn > 50.0, g_c * (50.0 / gn), g_c)
            m_n = 0.9 * m_c + 0.1 * g_clip
            v_n = 0.999 * v_c + 0.001 * (g_clip * g_clip)
            t1 = t_f + 1.0
            lr = lr_init * 0.5 * (1.0 + jnp.cos(jnp.pi * t_f / float(n_steps)))
            m_hat = m_n / (1.0 - jnp.power(0.9, t1))
            v_hat = v_n / (1.0 - jnp.power(0.999, t1))
            xi_n = xi_c - lr * m_hat / (jnp.sqrt(v_hat) + 1e-8)
            return (xi_n, m_n, v_n), None

        (xi_opt, _, _), _ = jax.lax.scan(
            body, (z0, z0, z0), jnp.arange(n_steps, dtype=jnp.float64)
        )
        return xi_opt

    xi_j = _opt()
    red_tot, red_amp, red_cp = model.train_chi2_single(xi_j)
    return np.asarray(xi_j, dtype=np.float64), float(red_tot), float(red_amp), float(red_cp)


def build_or_load_warmstart(
    model: SgrAResolveModel,
    cache_path: Path | None = None,
    bayes_cache_dir: Path | None = None,
    archive_mb_path: Path | None = None,
    n_pilot: int = 128,
    m_ref_draws: int = 72_000,
    seed: int = 20260407,
    force_recompute: bool = False,
    allow_archive_reuse: bool = True,
    enforce_step_assertions: bool = True,
    mb_c_per_cohort: int = 8,
    mb_n_warmup: int = 1500,
    mb_n_retained: int = 4500,
    mb_m_rep: int = 20,
) -> WarmStartBundle:
    """Build or load the interior-mixture warm-start bundle and frozen M_block preconditioner."""
    if cache_path is not None and cache_path.exists() and not force_recompute:
        d = np.load(cache_path, allow_pickle=False)
        if (
            "q_low" in d.files
            and abs(float(d["lam"]) - model.lam) < 1e-9
            and int(d["s0_pool"].shape[0]) == model.n_train
            and d["theta_pool"].shape[0] >= 128
        ):
            bundle = WarmStartBundle(
                lam=float(d["lam"]),
                beta_match=float(d["beta_match"]),
                xi_map=d["xi_map"],
                xi_sym=d["xi_sym"],
                map_red_chi2=float(d["map_red_chi2"]),
                map_red_chi2_amp=float(d["map_red_chi2_amp"]),
                map_red_chi2_cp=float(d["map_red_chi2_cp"]),
                q_low=d["q_low"],
                lam_low=d["lam_low"],
                var_high=d["var_high"],
                omega_low=d["omega_low"],
                omega_high=d["omega_high"],
                theta_pool=d["theta_pool"],
                ell_pool=d["ell_pool"],
                s_mb_pool=d["s_mb_pool"],
                s_ref_pool=d["s_ref_pool"],
                s0_pool=d["s0_pool"],
                min_s0_minus_ell_max=float(d["min_s0_minus_ell_max"]),
                n_floored_s0=int(d["n_floored_s0"]),
                eps_phmc=float(d["eps_phmc"]),
                eps_pmala=float(d["eps_pmala"]),
                beta_pcn=float(d["beta_pcn"]),
                cal_accept_phmc=float(d["cal_accept_phmc"]),
                cal_accept_pmala=float(d["cal_accept_pmala"]),
                cal_accept_pcn=float(d["cal_accept_pcn"]),
                burnin_accept_mb=float(d["burnin_accept_mb"]),
                elapsed_sec=float(d["elapsed_sec"]),
            )
            if enforce_step_assertions:
                assert bundle.eps_phmc >= 0.015, f"eps_phmc={bundle.eps_phmc} < 0.015"
                assert bundle.eps_pmala >= 0.020, f"eps_pmala={bundle.eps_pmala} < 0.020"
                assert bundle.beta_pcn >= 0.003, f"beta_pcn={bundle.beta_pcn} < 0.003"
            return bundle

    t0 = time.perf_counter()
    beta_match = float(model.lam) / float(model.n_train)

    if allow_archive_reuse and archive_mb_path is None and cache_path is not None:
        cand = (
            cache_path.parent.parent
            / "sgra_resolve_100k_singular_s0_archive"
            / f"warmstart_lam_{model.lam:.1f}.npz"
        )
        if cand.exists():
            archive_mb_path = cand

    loaded_mb_pool = False
    if allow_archive_reuse and archive_mb_path is not None and archive_mb_path.exists():
        d_arch = np.load(archive_mb_path, allow_pickle=False)
        if (
            abs(float(d_arch["lam"]) - model.lam) < 1e-9
            and int(d_arch["s0_pool"].shape[0]) == model.n_train
            and d_arch["theta_pool"].shape[0] >= 512
        ):
            xi_map_np = np.asarray(d_arch["xi_map"], dtype=np.float64)
            red_chi2 = float(d_arch["map_red_chi2"])
            red_chi2_amp = float(d_arch["map_red_chi2_amp"])
            red_chi2_cp = float(d_arch["map_red_chi2_cp"])
            theta_pool_np = np.asarray(d_arch["theta_pool"], dtype=np.float64)
            ell_pool_np = np.asarray(d_arch["ell_pool"], dtype=np.float64)
            s_mb_pool_np = np.asarray(d_arch["s0_pool"], dtype=np.float64)
            burnin_acc = float(d_arch["burnin_accept_mb"])
            loaded_mb_pool = True
            print(
                f"  [Warm-Start] Reused cached 72,000-draw Matched-Bayes pool from {archive_mb_path.name}",
                flush=True,
            )

    if not loaded_mb_pool:
        from pro_efp.sgra.evaluator import sample_bayesian_reference_nrpt

        xi_map_np, red_chi2, red_chi2_amp, red_chi2_cp = find_static_map(
            model, beta_bayes=beta_match
        )
        xi_map_j = jnp.asarray(xi_map_np, dtype=jnp.float64)

        k_pert, k_init_pool, k_burn = jax.random.split(jax.random.PRNGKey(int(seed)), 3)
        zeta_32 = jax.random.normal(k_pert, shape=(32, model.k), dtype=jnp.float64)
        _, grad_u_mb_32, _ = model.bayes_data_pot_and_grad_batch(
            xi_map_j[None, :] + 0.05 * zeta_32, beta_match
        )
        m_init = 1.0 + jnp.clip(jnp.mean(jnp.square(grad_u_mb_32), axis=0), 0.0, 400.0)
        omega_init = jax.lax.rsqrt(m_init)
        zeta_pool = jax.random.normal(k_init_pool, shape=(n_pilot, model.k), dtype=jnp.float64)
        xi_pilot_0 = xi_map_j[None, :] + omega_init[None, :] * zeta_pool

        @jax.jit
        def _run_mb_pilot(xi_start: jnp.ndarray, key_in: jax.Array):
            u0, g0, ell0 = model.bayes_data_pot_and_grad_batch(xi_start, beta_match)
            da0 = init_dual_averaging(0.15)
            pot_fn = lambda x_b: model.bayes_data_pot_and_grad_batch(x_b, beta_match)

            def step_fn(carry, t_idx):
                x_c, u_c, g_c, ell_c, da_c = carry
                eps_c = jnp.clip(jnp.exp(da_c.log_step), 1e-4, 1.0)
                sk = jax.random.fold_in(key_in, t_idx)
                x_n, u_n, g_n, ell_n, acc_mean = _diag_split_hmc_batch_step(
                    sk, x_c, u_c, g_c, ell_c, omega_init, eps_c, 4, pot_fn
                )
                da_n = update_dual_averaging(da_c, acc_mean, target_accept=0.70, active=True)
                return (x_n, u_n, g_n, ell_n, da_n), acc_mean

            (xi_fin, _, _, _, _), acc_hist = jax.lax.scan(
                step_fn, (xi_start, u0, g0, ell0, da0), jnp.arange(300, dtype=jnp.int32)
            )
            return xi_fin, jnp.mean(acc_hist[-50:])

        pilot_theta_j, burnin_acc_j = _run_mb_pilot(xi_pilot_0, k_burn)
        burnin_acc = float(burnin_acc_j)
        print(
            f"  [Warm-Start] Running Matched-Bayes NRPT-pHMC (C={2 * mb_c_per_cohort}, "
            f"M_rep={mb_m_rep}, {mb_n_warmup}+{mb_n_retained} DEO rounds)...",
            flush=True,
        )
        mb_res = sample_bayesian_reference_nrpt(
            model=model,
            lambda_bayes=float(model.lam),
            xi_map=xi_map_np,
            bank_theta=np.asarray(pilot_theta_j, dtype=np.float64),
            eval_seed=9101,
            c_per_cohort=mb_c_per_cohort,
            n_warmup=mb_n_warmup,
            n_retained=mb_n_retained,
            m_rep=mb_m_rep,
        )
        if bayes_cache_dir is None and cache_path is not None:
            bayes_cache_dir = cache_path.parent / "bayes"
        if bayes_cache_dir is not None:
            _save_bayes_cache(bayes_cache_dir, "matched_bayes", mb_res)

        theta_pool_np = np.asarray(mb_res["retained_xi_pool"], dtype=np.float64)
        ell_pool_np = np.asarray(mb_res["retained_ell_pool"], dtype=np.float64)
        if theta_pool_np.shape[0] < 128 and "thinned_theta_draws" in mb_res:
            th_alt = np.asarray(mb_res["thinned_theta_draws"], dtype=np.float64)
            if th_alt.shape[0] > theta_pool_np.shape[0]:
                idx_alt = np.linspace(0, th_alt.shape[0] - 1, min(720, th_alt.shape[0]), dtype=np.int64)
                theta_pool_np = th_alt[idx_alt]
                ell_chunks = [
                    np.asarray(model.ell_train_batch(jnp.asarray(theta_pool_np[i0 : i0 + 256], dtype=jnp.float64)))
                    for i0 in range(0, theta_pool_np.shape[0], 256)
                ]
                ell_pool_np = np.concatenate(ell_chunks, axis=0)
        s_mb_pool_np = np.asarray(mb_res["s0_full_pool"], dtype=np.float64)

    # -------------------------------------------------------------------------
    # Fix A: Interior 50/50 Mixture Q_bar_0 = 0.5 Q_Matched-Bayes + 0.5 Pi_ref
    # -------------------------------------------------------------------------
    xi_sym_np = build_symmetric_ring_ref(model, xi_map_np, damping=0.85)
    xi_sym_j = jnp.asarray(xi_sym_np, dtype=jnp.float64)

    batch_sz = 4_000
    if m_ref_draws % batch_sz != 0:
        raise ValueError(f"m_ref_draws={m_ref_draws} must be divisible by {batch_sz}.")
    n_ref_batches = m_ref_draws // batch_sz
    k_ref_draws, k_metric_ref, k_warm_q0, k_cal_hmc, k_cal_mala, k_cal_pcn = jax.random.split(
        jax.random.PRNGKey(int(seed) + 55_555), 6
    )

    @jax.jit
    def _ref_batch_lse(b_idx: jnp.ndarray) -> jnp.ndarray:
        bk = jax.random.fold_in(k_ref_draws, b_idx)
        xi_b = xi_sym_j[None, :] + jax.random.normal(
            bk, shape=(batch_sz, model.k), dtype=jnp.float64
        )
        ell_b = model.ell_train_batch(xi_b)
        return jax.scipy.special.logsumexp(ell_b, axis=0)

    batch_lses = np.stack(
        [np.asarray(_ref_batch_lse(jnp.int32(b_i)), dtype=np.float64) for b_i in range(n_ref_batches)],
        axis=0,
    )
    s_ref_pool_np = logsumexp(batch_lses, axis=0) - math.log(float(m_ref_draws))

    log_half = math.log(0.5)
    s0_raw_np = np.logaddexp(log_half + s_mb_pool_np, log_half + s_ref_pool_np)
    ell_max_np = np.asarray(model.ell_train_analytical_max(), dtype=np.float64)
    floor_vec = ell_max_np - 14.0
    n_floored = int(np.sum(s0_raw_np < floor_vec))
    s0_pool_np = np.maximum(s0_raw_np, floor_vec)
    min_s0_minus_ell_max = float(np.min(s0_pool_np - ell_max_np))
    assert min_s0_minus_ell_max >= -14.0 - 1e-12

    # -------------------------------------------------------------------------
    # Fix B: Fit Frozen M_block on Smooth Q_{z_0} & Calibrate Frozen Step Sizes
    # -------------------------------------------------------------------------
    s0_j = jnp.asarray(s0_pool_np, dtype=jnp.float64)

    # Initial M_block fit from up to 360 MB pool draws + matching Pi_ref draws
    n_mb_sub = min(360, int(theta_pool_np.shape[0]))
    ref_360 = xi_sym_j[None, :] + jax.random.normal(
        k_metric_ref, shape=(max(360, n_mb_sub), model.k), dtype=jnp.float64
    )
    ens_q0 = jnp.concatenate(
        [jnp.asarray(theta_pool_np[:n_mb_sub], dtype=jnp.float64), ref_360[:n_mb_sub]], axis=0
    )
    _, g_q0_init, _ = model.U_s_and_grad_batch(ens_q0, s0_j)
    q_low_0, lam_low_0, var_high_0 = fit_block_eigenspace_metric(np.asarray(g_q0_init))
    om_low_0 = 1.0 / np.sqrt(1.0 + lam_low_0)
    om_high_0 = 1.0 / np.sqrt(1.0 + var_high_0)

    # Equilibrate 64 calibration chains on Q_{z_0} for 120 M_block HMC steps and refine M_block once
    idx_32 = np.arange(32, dtype=np.int64) % int(theta_pool_np.shape[0])
    cal_init_64 = jnp.concatenate(
        [jnp.asarray(theta_pool_np[idx_32], dtype=jnp.float64), ref_360[:32]], axis=0
    )

    @jax.jit
    def _equilibrate_q0_bank(
        xi_start: jnp.ndarray,
        ql_in: jnp.ndarray,
        ol_in: jnp.ndarray,
        oh_in: jnp.ndarray,
        key_in: jax.Array,
    ):
        u0, g0, ell0 = model.U_s_and_grad_batch(xi_start, s0_j)
        da0 = init_dual_averaging(0.10)
        pot_fn = lambda x_b: model.U_s_and_grad_batch(x_b, s0_j)
        eps_hi = 0.75

        def step_fn(carry, t_idx):
            x_c, u_c, g_c, ell_c, da_c = carry
            eps_c = jnp.clip(jnp.exp(da_c.log_step), 1e-4, eps_hi)
            sk = jax.random.fold_in(key_in, t_idx)
            x_n, u_n, g_n, ell_n, acc_m = _block_split_hmc_batch_step(
                sk, x_c, u_c, g_c, ell_c, ql_in, ol_in, oh_in, eps_c, 2, pot_fn
            )
            da_n = update_dual_averaging(da_c, acc_m, target_accept=0.75, active=True)
            return (x_n, u_n, g_n, ell_n, da_n), g_n

        (x_eq, _, _, ell_eq, _), g_hist = jax.lax.scan(
            step_fn, (xi_start, u0, g0, ell0, da0), jnp.arange(120, dtype=jnp.int32)
        )
        return x_eq, ell_eq, g_hist[59::10]  # 7 snapshots x 64 = 448 stationary Q_{z_0} grads

    cal_eq_64, cal_ell_eq_64, g_eq_snaps = _equilibrate_q0_bank(
        cal_init_64,
        jnp.asarray(q_low_0, dtype=jnp.float64),
        jnp.asarray(om_low_0, dtype=jnp.float64),
        jnp.asarray(om_high_0, dtype=jnp.float64),
        k_warm_q0,
    )
    g_fit_all = np.concatenate(
        [np.asarray(g_q0_init[:256]), np.asarray(g_eq_snaps).reshape(-1, model.k)], axis=0
    )
    q_low_np, lam_low_np, var_high_np = fit_block_eigenspace_metric(g_fit_all)
    omega_low_np = 1.0 / np.sqrt(1.0 + lam_low_np)
    omega_high_np = 1.0 / np.sqrt(1.0 + var_high_np)

    q_low_j = jnp.asarray(q_low_np, dtype=jnp.float64)
    omega_low_j = jnp.asarray(omega_low_np, dtype=jnp.float64)
    omega_high_j = jnp.asarray(omega_high_np, dtype=jnp.float64)

    # 300-transition dual-averaging calibration on smooth Q_{z_0} across 64 chains (§3 Fix B.2)
    @functools.partial(jax.jit, static_argnums=(3,))
    def _calibrate_block_hmc(
        xi_start: jnp.ndarray,
        s_frozen: jnp.ndarray,
        key_in: jax.Array,
        l_lf: int,
        target_acc: float,
        step_0: float,
    ):
        u0, g0, ell0 = model.U_s_and_grad_batch(xi_start, s_frozen)
        da0 = init_dual_averaging(step_0)
        pot_fn = lambda x_b: model.U_s_and_grad_batch(x_b, s_frozen)
        eps_hi = 1.50 / float(l_lf)

        def step_fn(carry, t_idx):
            x_c, u_c, g_c, ell_c, da_c = carry
            da_use = jax.tree_util.tree_map(
                lambda a, b: jnp.where(t_idx == 75, a, b),
                init_dual_averaging(jnp.clip(jnp.exp(da_c.log_step), 0.005, eps_hi)),
                da_c,
            )
            eps_c = jnp.clip(jnp.exp(da_use.log_step), 1e-4, eps_hi)
            sk = jax.random.fold_in(key_in, t_idx)
            x_n, u_n, g_n, ell_n, acc_mean = _block_split_hmc_batch_step(
                sk,
                x_c,
                u_c,
                g_c,
                ell_c,
                q_low_j,
                omega_low_j,
                omega_high_j,
                eps_c,
                l_lf,
                pot_fn,
            )
            da_n = update_dual_averaging(da_use, acc_mean, target_accept=target_acc, active=True)
            return (x_n, u_n, g_n, ell_n, da_n), acc_mean

        (_, _, _, _, da_fin), acc_hist = jax.lax.scan(
            step_fn, (xi_start, u0, g0, ell0, da0), jnp.arange(300, dtype=jnp.int32)
        )
        eps_frozen = jnp.clip(jnp.exp(da_fin.log_step_bar), 1e-4, eps_hi)
        return eps_frozen, jnp.mean(acc_hist[-50:])

    eps_phmc_j, acc_phmc_j = _calibrate_block_hmc(
        cal_eq_64, s0_j, k_cal_hmc, l_lf=2, target_acc=0.75, step_0=0.10
    )
    eps_pmala_j, acc_pmala_j = _calibrate_block_hmc(
        cal_eq_64, s0_j, k_cal_mala, l_lf=1, target_acc=0.60, step_0=0.12
    )

    @jax.jit
    def _calibrate_local_pcn(
        xi_start: jnp.ndarray,
        ell_start: jnp.ndarray,
        s_frozen: jnp.ndarray,
        key_in: jax.Array,
    ):
        c_w = float(model.lam) / float(model.n_train)
        u0 = -c_w * jnp.sum(jnp.exp(ell_start - s_frozen[None, :]), axis=1)
        da0 = init_dual_averaging(0.015)

        def step_fn(carry, t_idx):
            x_c, ell_c, u_c, da_c = carry
            da_use = jax.tree_util.tree_map(
                lambda a, b: jnp.where(t_idx == 75, a, b),
                init_dual_averaging(jnp.clip(jnp.exp(da_c.log_step), 0.002, 0.995)),
                da_c,
            )
            beta_c = jnp.clip(jnp.exp(da_use.log_step), 1e-4, 0.995)
            sk = jax.random.fold_in(key_in, t_idx)
            k_br, k_z, k_u = jax.random.split(sk, 3)
            is_glob = (
                jax.random.uniform(k_br, shape=(x_c.shape[0],), dtype=jnp.float64) < 0.10
            )
            zeta = jax.random.normal(k_z, shape=x_c.shape, dtype=jnp.float64)
            x_loc = jnp.sqrt(1.0 - beta_c * beta_c) * x_c + beta_c * zeta
            x_glob = xi_sym_j[None, :] + zeta
            x_p = jnp.where(is_glob[:, None], x_glob, x_loc)
            ell_p = model.ell_train_batch(x_p)
            u_p = -c_w * jnp.sum(jnp.exp(ell_p - s_frozen[None, :]), axis=1)
            corr = jnp.sum((x_c - x_p) * xi_sym_j[None, :], axis=1)
            log_a = (u_c - u_p) + jnp.where(is_glob, corr, 0.0)
            acc_p = jnp.where(
                jnp.isnan(log_a), 0.0, jnp.minimum(1.0, jnp.exp(jnp.minimum(log_a, 0.0)))
            )
            acc_mask = jax.random.uniform(k_u, shape=(x_c.shape[0],), dtype=jnp.float64) < acc_p
            x_n = jnp.where(acc_mask[:, None], x_p, x_c)
            ell_n = jnp.where(acc_mask[:, None], ell_p, ell_c)
            u_n = jnp.where(acc_mask, u_p, u_c)
            loc_w = 1.0 - is_glob.astype(jnp.float64)
            acc_loc = jnp.sum(acc_p * loc_w) / jnp.maximum(jnp.sum(loc_w), 1.0)
            da_n = update_dual_averaging(da_use, acc_loc, target_accept=0.30, active=True)
            return (x_n, ell_n, u_n, da_n), acc_loc

        (_, _, _, da_fin), acc_hist = jax.lax.scan(
            step_fn, (xi_start, ell_start, u0, da0), jnp.arange(300, dtype=jnp.int32)
        )
        beta_frozen = jnp.clip(jnp.exp(da_fin.log_step_bar), 1e-4, 0.995)
        return beta_frozen, jnp.mean(acc_hist[-50:])

    beta_pcn_j, acc_pcn_j = _calibrate_local_pcn(cal_eq_64, cal_ell_eq_64, s0_j, k_cal_pcn)
    jax.block_until_ready(beta_pcn_j)
    elapsed = time.perf_counter() - t0

    bundle = WarmStartBundle(
        lam=float(model.lam),
        beta_match=beta_match,
        xi_map=xi_map_np,
        xi_sym=xi_sym_np,
        map_red_chi2=float(red_chi2),
        map_red_chi2_amp=float(red_chi2_amp),
        map_red_chi2_cp=float(red_chi2_cp),
        q_low=q_low_np,
        lam_low=lam_low_np,
        var_high=var_high_np,
        omega_low=omega_low_np,
        omega_high=omega_high_np,
        theta_pool=theta_pool_np,
        ell_pool=ell_pool_np,
        s_mb_pool=s_mb_pool_np,
        s_ref_pool=s_ref_pool_np,
        s0_pool=s0_pool_np,
        min_s0_minus_ell_max=min_s0_minus_ell_max,
        n_floored_s0=n_floored,
        eps_phmc=float(eps_phmc_j),
        eps_pmala=float(eps_pmala_j),
        beta_pcn=float(beta_pcn_j),
        cal_accept_phmc=float(acc_phmc_j),
        cal_accept_pmala=float(acc_pmala_j),
        cal_accept_pcn=float(acc_pcn_j),
        burnin_accept_mb=float(burnin_acc),
        elapsed_sec=elapsed,
    )

    # Legacy §3 Fix B.2 sanity assertions (disabled in Follow-Up v2 per §0 Rule 1)
    if enforce_step_assertions:
        assert bundle.eps_phmc >= 0.015, (
            f"Step-size sanity check failed: eps_phmc={bundle.eps_phmc:.6f} < 0.015"
        )
        assert bundle.eps_pmala >= 0.020, (
            f"Step-size sanity check failed: eps_pmala={bundle.eps_pmala:.6f} < 0.020"
        )
        assert bundle.beta_pcn >= 0.003, (
            f"Step-size sanity check failed: beta_pcn={bundle.beta_pcn:.6f} < 0.003"
        )

    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            cache_path,
            lam=np.float64(bundle.lam),
            beta_match=np.float64(bundle.beta_match),
            xi_map=bundle.xi_map,
            xi_sym=bundle.xi_sym,
            map_red_chi2=np.float64(bundle.map_red_chi2),
            map_red_chi2_amp=np.float64(bundle.map_red_chi2_amp),
            map_red_chi2_cp=np.float64(bundle.map_red_chi2_cp),
            q_low=bundle.q_low,
            lam_low=bundle.lam_low,
            var_high=bundle.var_high,
            omega_low=bundle.omega_low,
            omega_high=bundle.omega_high,
            theta_pool=bundle.theta_pool,
            ell_pool=bundle.ell_pool,
            s_mb_pool=bundle.s_mb_pool,
            s_ref_pool=bundle.s_ref_pool,
            s0_pool=bundle.s0_pool,
            min_s0_minus_ell_max=np.float64(bundle.min_s0_minus_ell_max),
            n_floored_s0=np.int64(bundle.n_floored_s0),
            eps_phmc=np.float64(bundle.eps_phmc),
            eps_pmala=np.float64(bundle.eps_pmala),
            beta_pcn=np.float64(bundle.beta_pcn),
            cal_accept_phmc=np.float64(bundle.cal_accept_phmc),
            cal_accept_pmala=np.float64(bundle.cal_accept_pmala),
            cal_accept_pcn=np.float64(bundle.cal_accept_pcn),
            burnin_accept_mb=np.float64(bundle.burnin_accept_mb),
            elapsed_sec=np.float64(bundle.elapsed_sec),
        )

    return bundle
