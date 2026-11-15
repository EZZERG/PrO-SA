"""Shared Matched-Bayes NRPT-pooled warm-start and frozen diagonal Split-Prior preconditioner (§5.2).

Order of operations:
  1. Pure-JAX 1,200-step cosine-decayed clipped Adam MAP solver on Matched-Bayes (from xi = 0).
  2. Short 300-step local Split-Prior HMC pilot (128 particles) to disperse Cohort 2 initial seeds.
  3. Full NRPT-pHMC pass on Matched-Bayes (M_rep = 20, 1,500 warm-up + 4,500 retained DEO rounds,
     16 chains = 72,000 retained draws):
       - s_{0,i} = logsumexp_r ell_i(xi_MB^(r)) - log(M_pool) over all 72,000 retained draws
       - theta_pool = 720 stratified retained draws across cohorts (from which each seed subsamples N)
  4. Freeze diagonal mass M and calibrate (eps_pHMC, eps_pMALA, beta_pCN) on frozen Q_{z_0}.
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

from pro_efp.kernels import init_dual_averaging, update_dual_averaging
from pro_efp.sgra.model import SgrAResolveModel


@dataclass(frozen=True)
class WarmStartBundle:
    """Frozen warm-start pool, MAP, diagonal mass M, and calibrated step sizes (§5.2)."""

    lam: float
    beta_match: float
    xi_map: np.ndarray               # (2304,)
    map_red_chi2: float
    map_red_chi2_amp: float
    map_red_chi2_cp: float
    m_diag: np.ndarray               # (2304,)
    omega: np.ndarray                # (2304,) = m_diag^{-1/2}
    theta_pool: np.ndarray           # (720, 2304) retained Matched-Bayes NRPT pool
    ell_pool: np.ndarray             # (720, n_train)
    s0_pool: np.ndarray              # (n_train,) logmeanexp over all 72,000 retained MB draws
    eps_phmc: float
    eps_pmala: float
    beta_pcn: float
    cal_accept_phmc: float
    cal_accept_pmala: float
    cal_accept_pcn: float
    burnin_accept_mb: float
    elapsed_sec: float


def extract_seed_slice(
    bundle: WarmStartBundle, seed: int, N: int
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Subsample N initial particles theta_0 for `seed` from the Matched-Bayes NRPT retained pool,
    paired with the shared full-pool s_0 = logsumexp_r ell_i(xi_MB^(r)) - log(M_pool).
    """
    pool_n = bundle.theta_pool.shape[0]
    if N > pool_n:
        raise ValueError(f"Requested N={N} exceeds warm-start pool size {pool_n}.")
    perm = np.asarray(jax.random.permutation(jax.random.PRNGKey(90_000 + int(seed)), pool_n))
    idx = perm[:N]
    theta_0 = jnp.asarray(bundle.theta_pool[idx], dtype=jnp.float64)
    ell_0 = jnp.asarray(bundle.ell_pool[idx], dtype=jnp.float64)
    s_0 = jnp.asarray(bundle.s0_pool, dtype=jnp.float64)
    return theta_0, ell_0, s_0


def _split_hmc_batch_step(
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
    """Batched Split-Prior HMC transition reusing (u_pot, grad_u, ell) at fixed target."""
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

    init_carry = (xi, vel_u0, grad_u, u_pot, ell)
    (xi_prop, vu_prop, grad_prop, u_prop, ell_prop), _ = jax.lax.scan(
        lf_body, init_carry, jnp.arange(l_lf)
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


def build_or_load_warmstart(
    model: SgrAResolveModel,
    cache_path: Path | None = None,
    bayes_cache_dir: Path | None = None,
    n_pilot: int = 128,
    seed: int = 20260407,
    force_recompute: bool = False,
) -> WarmStartBundle:
    """Build or load the Matched-Bayes NRPT-pooled warm-start bundle and frozen preconditioner."""
    if cache_path is not None and cache_path.exists() and not force_recompute:
        d = np.load(cache_path, allow_pickle=False)
        if abs(float(d["lam"]) - model.lam) < 1e-9 and d["theta_pool"].shape[0] >= 512:
            return WarmStartBundle(
                lam=float(d["lam"]),
                beta_match=float(d["beta_match"]),
                xi_map=d["xi_map"],
                map_red_chi2=float(d["map_red_chi2"]),
                map_red_chi2_amp=float(d["map_red_chi2_amp"]),
                map_red_chi2_cp=float(d["map_red_chi2_cp"]),
                m_diag=d["m_diag"],
                omega=d["omega"],
                theta_pool=d["theta_pool"],
                ell_pool=d["ell_pool"],
                s0_pool=d["s0_pool"],
                eps_phmc=float(d["eps_phmc"]),
                eps_pmala=float(d["eps_pmala"]),
                beta_pcn=float(d["beta_pcn"]),
                cal_accept_phmc=float(d["cal_accept_phmc"]),
                cal_accept_pmala=float(d["cal_accept_pmala"]),
                cal_accept_pcn=float(d["cal_accept_pcn"]),
                burnin_accept_mb=float(d["burnin_accept_mb"]),
                elapsed_sec=float(d["elapsed_sec"]),
            )

    from pro_efp.sgra.evaluator import sample_bayesian_reference_nrpt

    t0 = time.perf_counter()
    beta_match = float(model.lam) / float(model.n_train)

    # 1. Pure-JAX Matched-Bayes MAP solver (1,200 cosine-decayed clipped Adam steps from xi = 0)
    @jax.jit
    def _find_mb_map() -> jnp.ndarray:
        def loss_fn(xi_s: jnp.ndarray) -> jnp.ndarray:
            u_b, _, _ = model.bayes_data_pot_and_grad_batch(xi_s[None, :], beta_match)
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
            lr = 0.03 * 0.5 * (1.0 + jnp.cos(jnp.pi * t_f / 1200.0))
            m_hat = m_n / (1.0 - jnp.power(0.9, t1))
            v_hat = v_n / (1.0 - jnp.power(0.999, t1))
            xi_n = xi_c - lr * m_hat / (jnp.sqrt(v_hat) + 1e-8)
            return (xi_n, m_n, v_n), None

        (xi_opt, _, _), _ = jax.lax.scan(
            body, (z0, z0, z0), jnp.arange(1200, dtype=jnp.float64)
        )
        return xi_opt

    xi_map_j = _find_mb_map()
    red_chi2, red_chi2_amp, red_chi2_cp = model.train_chi2_single(xi_map_j)

    # 2. Local pilot Split-Prior HMC burn-in (128 particles) to disperse Cohort 2 initial seeds for MB NRPT
    root_key = jax.random.PRNGKey(int(seed))
    k_pert, k_init_pool, k_burn, k_cal_hmc, k_cal_mala, k_cal_pcn = jax.random.split(
        root_key, 6
    )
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
            x_n, u_n, g_n, ell_n, acc_mean = _split_hmc_batch_step(
                sk, x_c, u_c, g_c, ell_c, omega_init, eps_c, 4, pot_fn
            )
            da_n = update_dual_averaging(da_c, acc_mean, target_accept=0.70, active=True)
            return (x_n, u_n, g_n, ell_n, da_n), acc_mean

        (xi_fin, _, _, _, _), acc_hist = jax.lax.scan(
            step_fn, (xi_start, u0, g0, ell0, da0), jnp.arange(300, dtype=jnp.int32)
        )
        return xi_fin, jnp.mean(acc_hist[-50:])

    pilot_theta_j, burnin_acc = _run_mb_pilot(xi_pilot_0, k_burn)

    # 3. Run full NRPT-pHMC on Matched-Bayes FIRST (M_rep = 20, 1,500 warm-up + 4,500 retained DEO rounds)!
    print(
        f"  [Warm-Start] Running Matched-Bayes NRPT-pHMC (M_rep=20, 1500+4500 DEO rounds) "
        f"to build full-pool s_0 and retained particle pool...",
        flush=True,
    )
    mb_res = sample_bayesian_reference_nrpt(
        model=model,
        lambda_bayes=float(model.lam),
        xi_map=np.asarray(xi_map_j, dtype=np.float64),
        bank_theta=np.asarray(pilot_theta_j, dtype=np.float64),
        eval_seed=9101,
    )
    print(
        f"  [Warm-Start] Matched-Bayes NRPT done in {mb_res['elapsed_sec']:.1f}s | "
        f"trNLL={mb_res['train_nll']:.4f} | J_PrO={mb_res['primal_obj']:.2f} | "
        f"Rhat={mb_res['rhat_psi']:.4f} | ESS={mb_res['ess_psi']:.0f} | "
        f"min_sw={mb_res['min_swap_accept']:.3f} | RT=({mb_res['round_trips_coh1']},{mb_res['round_trips_coh2']})",
        flush=True,
    )

    if bayes_cache_dir is None and cache_path is not None:
        bayes_cache_dir = cache_path.parent / "bayes"
    if bayes_cache_dir is not None:
        _save_bayes_cache(bayes_cache_dir, "matched_bayes", mb_res)

    theta_pool_np = np.asarray(mb_res["retained_xi_pool"], dtype=np.float64)    # (720, 2304)
    ell_pool_np = np.asarray(mb_res["retained_ell_pool"], dtype=np.float64)     # (720, n_train)
    s0_pool_np = np.asarray(mb_res["s0_full_pool"], dtype=np.float64)           # (n_train,)

    # 4. Freeze diagonal EFP preconditioner M and calibrate (eps_pHMC, eps_pMALA, beta_pCN) on Q_{z_0}
    cal_sub_j = jnp.asarray(theta_pool_np[::3][:240], dtype=jnp.float64)
    s0_j = jnp.asarray(s0_pool_np, dtype=jnp.float64)
    _, grad_u_s0, _ = model.U_s_and_grad_batch(cal_sub_j, s0_j)
    m_diag_j = jnp.maximum(
        1.0 + jnp.clip(jnp.mean(jnp.square(grad_u_s0), axis=0), 0.0, 400.0), m_init
    )
    omega_j = jax.lax.rsqrt(m_diag_j)

    cal_bank_64 = jnp.asarray(theta_pool_np[:64], dtype=jnp.float64)
    cal_ell_64 = jnp.asarray(ell_pool_np[:64], dtype=jnp.float64)

    @functools.partial(jax.jit, static_argnums=(3,))
    def _calibrate_split_hmc(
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
                lambda a, b: jnp.where(t_idx == 40, a, b),
                init_dual_averaging(jnp.clip(jnp.exp(da_c.log_step), 0.02, eps_hi)),
                da_c,
            )
            eps_c = jnp.clip(jnp.exp(da_use.log_step), 1e-4, eps_hi)
            sk = jax.random.fold_in(key_in, t_idx)
            x_n, u_n, g_n, ell_n, acc_mean = _split_hmc_batch_step(
                sk, x_c, u_c, g_c, ell_c, omega_j, eps_c, l_lf, pot_fn
            )
            da_n = update_dual_averaging(da_use, acc_mean, target_accept=target_acc, active=True)
            return (x_n, u_n, g_n, ell_n, da_n), acc_mean

        (_, _, _, _, da_fin), acc_hist = jax.lax.scan(
            step_fn, (xi_start, u0, g0, ell0, da0), jnp.arange(150, dtype=jnp.int32)
        )
        eps_frozen = jnp.clip(jnp.exp(da_fin.log_step_bar), 1e-4, eps_hi)
        return eps_frozen, jnp.mean(acc_hist[-30:])

    eps_phmc_j, acc_phmc_j = _calibrate_split_hmc(
        cal_bank_64, s0_j, k_cal_hmc, l_lf=2, target_acc=0.70, step_0=0.20
    )
    eps_pmala_j, acc_pmala_j = _calibrate_split_hmc(
        cal_bank_64, s0_j, k_cal_mala, l_lf=1, target_acc=0.57, step_0=0.30
    )

    @jax.jit
    def _calibrate_pcn(
        xi_start: jnp.ndarray,
        ell_start: jnp.ndarray,
        s_frozen: jnp.ndarray,
        key_in: jax.Array,
    ):
        c_w = float(model.lam) / float(model.n_train)
        u0 = -c_w * jnp.sum(jnp.exp(ell_start - s_frozen[None, :]), axis=1)
        da0 = init_dual_averaging(0.05)

        def step_fn(carry, t_idx):
            x_c, ell_c, u_c, da_c = carry
            beta_c = jnp.clip(jnp.exp(da_c.log_step), 1e-4, 0.995)
            sk = jax.random.fold_in(key_in, t_idx)
            k_z, k_u = jax.random.split(sk)
            zeta = jax.random.normal(k_z, shape=x_c.shape, dtype=jnp.float64)
            x_p = jnp.sqrt(1.0 - beta_c * beta_c) * x_c + beta_c * zeta
            ell_p = model.ell_train_batch(x_p)
            u_p = -c_w * jnp.sum(jnp.exp(ell_p - s_frozen[None, :]), axis=1)
            log_a = u_c - u_p
            acc_p = jnp.where(
                jnp.isnan(log_a), 0.0, jnp.minimum(1.0, jnp.exp(jnp.minimum(log_a, 0.0)))
            )
            acc_mask = jax.random.uniform(k_u, shape=(x_c.shape[0],), dtype=jnp.float64) < acc_p
            x_n = jnp.where(acc_mask[:, None], x_p, x_c)
            ell_n = jnp.where(acc_mask[:, None], ell_p, ell_c)
            u_n = jnp.where(acc_mask, u_p, u_c)
            acc_mean = jnp.mean(acc_p)
            da_n = update_dual_averaging(da_c, acc_mean, target_accept=0.25, active=True)
            return (x_n, ell_n, u_n, da_n), acc_mean

        (_, _, _, da_fin), acc_hist = jax.lax.scan(
            step_fn, (xi_start, ell_start, u0, da0), jnp.arange(150, dtype=jnp.int32)
        )
        beta_frozen = jnp.clip(jnp.exp(da_fin.log_step_bar), 1e-4, 0.995)
        return beta_frozen, jnp.mean(acc_hist[-30:])

    beta_pcn_j, acc_pcn_j = _calibrate_pcn(cal_bank_64, cal_ell_64, s0_j, k_cal_pcn)
    jax.block_until_ready(beta_pcn_j)
    elapsed = time.perf_counter() - t0

    bundle = WarmStartBundle(
        lam=float(model.lam),
        beta_match=beta_match,
        xi_map=np.asarray(xi_map_j, dtype=np.float64),
        map_red_chi2=float(red_chi2),
        map_red_chi2_amp=float(red_chi2_amp),
        map_red_chi2_cp=float(red_chi2_cp),
        m_diag=np.asarray(m_diag_j, dtype=np.float64),
        omega=np.asarray(omega_j, dtype=np.float64),
        theta_pool=theta_pool_np,
        ell_pool=ell_pool_np,
        s0_pool=s0_pool_np,
        eps_phmc=float(eps_phmc_j),
        eps_pmala=float(eps_pmala_j),
        beta_pcn=float(beta_pcn_j),
        cal_accept_phmc=float(acc_phmc_j),
        cal_accept_pmala=float(acc_pmala_j),
        cal_accept_pcn=float(acc_pcn_j),
        burnin_accept_mb=float(burnin_acc),
        elapsed_sec=elapsed,
    )

    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            cache_path,
            lam=np.float64(bundle.lam),
            beta_match=np.float64(bundle.beta_match),
            xi_map=bundle.xi_map,
            map_red_chi2=np.float64(bundle.map_red_chi2),
            map_red_chi2_amp=np.float64(bundle.map_red_chi2_amp),
            map_red_chi2_cp=np.float64(bundle.map_red_chi2_cp),
            m_diag=bundle.m_diag,
            omega=bundle.omega,
            theta_pool=bundle.theta_pool,
            ell_pool=bundle.ell_pool,
            s0_pool=bundle.s0_pool,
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
