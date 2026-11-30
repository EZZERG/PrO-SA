"""Multi-basin Frozen-Q_z Certification (`DEO-NRPT`, `Prior-Chains`, `Cloud-Chains`)
and Duality-Gap Estimators for Experiment 2 (Continuum X-Ray Tomography).

Implements:
  - D_L(u, z) Bregman divergence and plug-in / bias-corrected split / unbiased
    quadratic gap estimators + leave-one-chain-out jackknife SEs.
  - `certify_chains`: K independent preconditioned inf-GHMC chains at tau=1
    from either prior starts (`Prior-Chains`) or solver particle bank (`Cloud-Chains`).
  - `certify_deo_nrpt`: 4 independent Non-Reversible Deterministic Even-Odd
    Parallel Tempering ladders (tau_0 = 0.0 exact i.i.d. prior regeneration -> tau_R = 1.0)
    with Syed et al. (2022) communication-barrier ladder adaptation and per-rung
    temperature-matched subspace preconditioning + step sizes.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import time
from typing import Dict, Literal, Optional, Tuple

import pro_efp.config  # noqa: F401
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np

from pro_efp.tomography.kernels import (
    compute_split_rhat,
    inf_ghmc_step_batched,
    init_dual_avg,
    update_dual_avg,
)
from pro_efp.tomography.model import SubspacePrecond, TomographyModel


# ---------------------------------------------------------------------------
# Duality Gap & MCMC Diagnostics
# ---------------------------------------------------------------------------


def bregman_d_l(u: np.ndarray, z: np.ndarray, z_floor: float = 1e-4) -> float:
    """Per-observation log-score Bregman divergence D_L(u, z) = mean(u/z - 1 - log(u/z))."""
    z_safe = np.maximum(np.asarray(z, dtype=np.float64), z_floor)
    u_safe = np.maximum(np.asarray(u, dtype=np.float64), 1e-300)
    ratio = u_safe / z_safe
    return float(np.mean(ratio - 1.0 - np.log(ratio)))


def compute_gap_summary(
    mu_per_chain: np.ndarray,  # (K, S_tr, J_tr)
    z_target: np.ndarray,      # (S_tr, J_tr)
    z_floor: float = 1e-4,
) -> Dict[str, float]:
    """Compute plug-in, split, quadratic gaps and jackknife SEs across K independent units."""
    K = mu_per_chain.shape[0]
    half = K // 2
    z_safe = np.maximum(z_target, z_floor)

    mu_all = np.mean(mu_per_chain, axis=0)
    mu_A = np.mean(mu_per_chain[:half], axis=0)
    mu_B = np.mean(mu_per_chain[half : 2 * half], axis=0)

    g_plug = bregman_d_l(mu_all, z_safe, z_floor=z_floor)
    g_A = bregman_d_l(mu_A, z_safe, z_floor=z_floor)
    g_B = bregman_d_l(mu_B, z_safe, z_floor=z_floor)
    g_split = 2.0 * g_plug - 0.5 * (g_A + g_B)
    g_quad = float(0.5 * np.mean(((mu_A / z_safe) - 1.0) * ((mu_B / z_safe) - 1.0)))

    # Leave-one-out jackknife SE of plug-in gap
    if K >= 2:
        total_sum = np.sum(mu_per_chain, axis=0)
        jk_vals = np.empty(K, dtype=np.float64)
        for k in range(K):
            mu_loo = (total_sum - mu_per_chain[k]) / float(K - 1)
            jk_vals[k] = bregman_d_l(mu_loo, z_safe, z_floor=z_floor)
        jk_mean = float(np.mean(jk_vals))
        jk_se = float(np.sqrt(((K - 1.0) / float(K)) * np.sum((jk_vals - jk_mean) ** 2)))
    else:
        jk_se = float("nan")

    return {
        "gap_plug": g_plug,
        "gap_split": g_split,
        "gap_quad": g_quad,
        "jk_se": jk_se,
        "gap_panel_A": g_A,
        "gap_panel_B": g_B,
    }


def compute_ess_1d(chains: np.ndarray) -> float:
    """Multi-chain bulk ESS (Geyer initial positive sequence) on shape (C, S)."""
    C, S = chains.shape
    if S < 8 or C < 1:
        return float("nan")
    # Subtract per-chain mean or pooled mean (pooled Geyer estimator)
    mean_all = np.mean(chains)
    var_all = np.var(chains, ddof=1)
    if var_all <= 1e-30:
        return float(C * S)
    max_lag = min(S - 1, 250)
    acov_sum = 0.0
    centered = chains - mean_all
    prev_pair = float("inf")
    for lag in range(1, max_lag, 2):
        c1 = float(np.mean(centered[:, :-lag] * centered[:, lag:])) / var_all
        if lag + 1 < S:
            c2 = float(np.mean(centered[:, : -(lag + 1)] * centered[:, lag + 1 :])) / var_all
        else:
            c2 = 0.0
        pair = c1 + c2
        if pair <= 0.0:
            break
        pair = min(pair, prev_pair)
        prev_pair = pair
        acov_sum += pair
    tau = max(1.0, 1.0 + 2.0 * acov_sum)
    return float((C * S) / tau)


@dataclass
class CertResult:
    target_name: str
    certifier: str              # "Prior-Chains", "Cloud-Chains", "DEO-NRPT"
    lam: float
    gap_plug: float
    gap_split: float
    gap_quad: float
    jk_se: float
    rhat_logq: float
    max_rhat_16: float
    median_ess_16: float
    mean_logq: float
    sd_logq: float
    delta_cold: float
    accept_cold: float
    min_swap: float
    mean_swap: float
    total_round_trips: int
    f_val_draws: np.ndarray     # (M_draw, J_val)
    f_test_draws: np.ndarray    # (M_draw, J_test)
    sigma_draws: np.ndarray     # (M_draw,)
    mu_hat: np.ndarray          # (S_tr, J_tr)
    wall_time: float


# ---------------------------------------------------------------------------
# Prior-Chains & Cloud-Chains Certifier (Section 3.1 Items 2 & 4)
# ---------------------------------------------------------------------------


def certify_frozen_qz_chains(
    model: TomographyModel,
    precond: SubspacePrecond,
    z_target: np.ndarray,
    lam: float,
    z_floor: float = 1e-4,
    init_mode: Literal["prior", "cloud"] = "prior",
    cloud_bank: Optional[np.ndarray] = None,
    n_chains: int = 32,
    n_warmup: int = 1500,
    n_keep: int = 1000,
    l_lf: int = 3,
    gamma_mom: float = 0.8,
    m_draw: int = 512,
    seed: int = 0,
    target_name: str = "target",
) -> CertResult:
    """Sample frozen Q_z at tau=1 with K independent preconditioned inf-GHMC chains."""
    t0 = time.perf_counter()
    lam_ratio = float(lam) / float(model.n_train)
    pc = precond.with_scale(lam_ratio)
    M = model.M
    z_j = jnp.asarray(z_target, dtype=jnp.float64)

    key = jr.PRNGKey(seed)
    k_init, k_p, k_warm, k_keep = jr.split(key, 4)
    if init_mode == "prior":
        zeta0 = jr.normal(k_init, shape=(n_chains, M, M), dtype=jnp.float64)
        cert_label = "Prior-Chains"
    elif init_mode == "cloud":
        if cloud_bank is None or len(cloud_bank) == 0:
            raise ValueError("cloud_bank is required for init_mode='cloud'")
        idx = np.arange(n_chains) % len(cloud_bank)
        zeta0 = jnp.asarray(cloud_bank[idx], dtype=jnp.float64)
        cert_label = "Cloud-Chains"
    else:
        raise ValueError(f"Unknown init_mode: {init_mode}")

    dyn = model.dyn
    p0 = jr.normal(k_p, shape=(n_chains, M, M), dtype=jnp.float64)
    da0 = init_dual_avg(0.35)
    n_adapt = max(1, n_warmup // 2)

    @jax.jit
    def _run_warmup(z_in, p_in, da_in, kw, d, pc_in, z_tgt):
        m = model.rebind(d)
        _pg = lambda zb: m.efp_tilt_and_grad(zb, z_tgt, lam, z_floor=z_floor)[:2]

        def _body(carry, idx):
            zc, pm, da, k = carry
            k, ks = jr.split(k)
            eps = jnp.where(idx < n_adapt, jnp.exp(da.log_eps), jnp.exp(da.log_eps_bar))
            zn, pn, acc_p, _ = inf_ghmc_step_batched(
                zc, pm, _pg, eps, pc_in, ks, l_lf=l_lf, gamma_mom=gamma_mom
            )
            da_new = update_dual_avg(da, jnp.mean(acc_p), target_accept=0.65)
            da = jax.tree.map(lambda a, b: jnp.where(idx < n_adapt, a, b), da_new, da)
            return (zn, pn, da, k), None

        (zf, pf, daf, _), _ = jax.lax.scan(
            _body, (z_in, p_in, da_in, kw), jnp.arange(n_warmup, dtype=jnp.int64)
        )
        return zf, pf, jnp.exp(daf.log_eps_bar)

    z_w, p_w, delta_frozen = _run_warmup(zeta0, p0, da0, k_warm, dyn, pc, z_j)

    n_snaps = max(16, (m_draw + n_chains - 1) // n_chains)
    n_snaps = min(n_snaps, n_keep)
    stride = max(1, n_keep // n_snaps)
    actual_keep = n_snaps * stride

    @jax.jit
    def _run_keep(z_in, p_in, delta_val, kk, d, pc_in, z_tgt):
        m = model.rebind(d)
        _pg = lambda zb: m.efp_tilt_and_grad(zb, z_tgt, lam, z_floor=z_floor)[:2]

        def _chunk(carry, _):
            zc, pm, k, phi_sum = carry

            def _inner(ic, _):
                zi, pi, ki, ps = ic
                ki, ks = jr.split(ki)
                zn, pn, acc_p, _ = inf_ghmc_step_batched(
                    zi, pi, _pg, delta_val, pc_in, ks, l_lf=l_lf, gamma_mom=gamma_mom
                )
                Fn = m.forward_from_zeta(zn, split="train")
                phin = m.normalized_phi_from_F(Fn)
                return (zn, pn, ki, ps + phin), jnp.mean(acc_p)

            (zf, pf, kf, psf), accs = jax.lax.scan(
                _inner, (zc, pm, k, phi_sum), None, length=stride
            )
            psi_f = m.efp_tilt_only(zf, z_tgt, lam, z_floor=z_floor)
            logq = psi_f - 0.5 * jnp.sum(zf * zf, axis=(-1, -2))
            low16 = zf[:, :4, :4].reshape((n_chains, 16))
            fv = m.forward_from_zeta(zf, split="val")
            ft = m.forward_from_zeta(zf, split="test")
            return (zf, pf, kf, psf), (logq, low16, fv, ft, jnp.mean(accs))

        phi_sum0 = jnp.zeros((n_chains, model.s_train, model.j_train), dtype=jnp.float64)
        (_, _, _, phi_tot), (lq_hist, low16_hist, fv_hist, ft_hist, accs) = jax.lax.scan(
            _chunk, (z_in, p_in, kk, phi_sum0), None, length=n_snaps
        )
        mu_per_chain = phi_tot / float(actual_keep)
        return mu_per_chain, lq_hist, low16_hist, fv_hist, ft_hist, jnp.mean(accs)

    mu_c, lq_h, low16_h, fv_h, ft_h, acc_cold = _run_keep(z_w, p_w, delta_frozen, k_keep, dyn, pc, z_j)
    mu_c.block_until_ready()
    wall = time.perf_counter() - t0

    mu_c_np = np.asarray(mu_c, dtype=np.float64)
    gaps = compute_gap_summary(mu_c_np, z_target, z_floor=z_floor)

    lq_np = np.asarray(lq_h, dtype=np.float64).T  # (n_chains, n_snaps)
    low16_np = np.asarray(low16_h, dtype=np.float64)  # (n_snaps, n_chains, 16)
    rhat_lq = compute_split_rhat(lq_np)
    rhats_16 = [compute_split_rhat(low16_np[:, :, m].T) for m in range(16)]
    ess_16 = [compute_ess_1d(low16_np[:, :, m].T) for m in range(16)]

    fv_all = np.asarray(fv_h, dtype=np.float64).reshape((-1, model.W_val_csr.shape[0]))
    ft_all = np.asarray(ft_h, dtype=np.float64).reshape((-1, model.W_test_csr.shape[0]))
    if len(ft_all) > m_draw:
        idx = np.linspace(0, len(ft_all) - 1, m_draw).astype(int)
        fv_all = fv_all[idx]
        ft_all = ft_all[idx]

    return CertResult(
        target_name=target_name,
        certifier=cert_label,
        lam=float(lam),
        gap_plug=gaps["gap_plug"],
        gap_split=gaps["gap_split"],
        gap_quad=gaps["gap_quad"],
        jk_se=gaps["jk_se"],
        rhat_logq=rhat_lq,
        max_rhat_16=float(np.nanmax(rhats_16)),
        median_ess_16=float(np.nanmedian(ess_16)),
        mean_logq=float(np.mean(lq_np)),
        sd_logq=float(np.std(lq_np)),
        delta_cold=float(delta_frozen),
        accept_cold=float(acc_cold),
        min_swap=float("nan"),
        mean_swap=float("nan"),
        total_round_trips=0,
        f_val_draws=fv_all,
        f_test_draws=ft_all,
        sigma_draws=np.full(len(ft_all), model.sigma, dtype=np.float64),
        mu_hat=np.mean(mu_c_np, axis=0),
        wall_time=wall,
    )


# ---------------------------------------------------------------------------
# DEO-NRPT Multi-Ladder Certifier (Section 3.1 Item 1)
# ---------------------------------------------------------------------------


def _adapt_ladder_taus(
    taus: np.ndarray,
    mean_reject_rates: np.ndarray,
) -> np.ndarray:
    """Syed et al. (2022) monotone communication-barrier quantile update for tau_0=0..tau_{R-1}=1."""
    R = len(taus)
    rej = np.clip(mean_reject_rates, 1e-4, 1.0 - 1e-4)
    # Cumulative communication barrier Lambda(tau_r) = sum_{k<r} r_k
    cum = np.concatenate([[0.0], np.cumsum(rej)])
    total = float(cum[-1])
    if total <= 1e-8 or not np.isfinite(total):
        return taus
    targets = np.linspace(0.0, total, R)
    new_taus = np.interp(targets, cum, taus)
    new_taus[0] = 0.0
    new_taus[-1] = 1.0
    # Ensure strict monotonicity
    for i in range(1, R - 1):
        new_taus[i] = max(new_taus[i], new_taus[i - 1] + 1e-6)
    return new_taus


def certify_deo_nrpt(
    model: TomographyModel,
    precond: SubspacePrecond,
    z_target: np.ndarray,
    lam: float,
    z_floor: float = 1e-4,
    n_ladders: int = 4,
    n_rungs: int = 32,
    n_adapt: int = 1000,
    n_keep: int = 3000,
    n_ladder_rounds: int = 5,
    l_lf: int = 3,
    gamma_mom: float = 0.8,
    n_inner: int = 1,
    step_jitter: float = 0.0,
    m_draw: int = 512,
    seed: int = 0,
    target_name: str = "target",
) -> CertResult:
    """Non-Reversible Deterministic Even-Odd Parallel Tempering (DEO-NRPT) certifier.

    Runs `n_ladders` independent ladders (Panel A = first half, Panel B = second half)
    in parallel on GPU across `n_rungs` temperatures tau_0 = 0.0 -> tau_{R-1} = 1.0:
      - Exact i.i.d. prior regeneration at rung 0 (tau_0 = 0.0) every sweep.
      - Per-rung temperature-matched subspace preconditioning M_r = I + tau_r*(lam/n)*H_GN
        and per-rung dual-averaged step sizes delta_r.
      - Syed et al. (2022) communication-barrier rung adaptation during `n_adapt`,
        frozen strictly for all `n_keep` retained sweeps.
      - Supports `n_inner >= 1` local inf-GHMC steps per rung between DEO swaps
        to decorrelate energies and restore ballistic round-trip transport.
    """
    t0 = time.perf_counter()
    lam_ratio = float(lam) / float(model.n_train)
    M = model.M
    R = int(n_rungs)
    L_lad = int(n_ladders)
    n_in = max(1, int(n_inner))
    z_j = jnp.asarray(z_target, dtype=jnp.float64)

    # Initial geometric-power ladder from 0.0 to 1.0 (dense near tau=0)
    u_grid = np.linspace(0.0, 1.0, R)
    taus_np = u_grid**2.5
    taus_np[0] = 0.0
    taus_np[-1] = 1.0

    key = jr.PRNGKey(seed)
    k_init, k_p, k_run = jr.split(key, 3)
    zeta0 = jr.normal(k_init, shape=(L_lad, R, M, M), dtype=jnp.float64)
    p0 = jr.normal(k_p, shape=(L_lad, R, M, M), dtype=jnp.float64)
    # Per-rung step sizes (log_eps per rung)
    log_eps0 = jnp.full((R,), math.log(0.35), dtype=jnp.float64)

    dyn = model.dyn

    def _one_nrpt_sweep(
        m: TomographyModel,
        pc_in: SubspacePrecond,
        z_tgt: jnp.ndarray,
        zeta_lr: jnp.ndarray,
        p_lr: jnp.ndarray,
        taus: jnp.ndarray,
        eps_r: jnp.ndarray,
        parity: jnp.ndarray,
        dir_lr: jnp.ndarray,
        rt_count: jnp.ndarray,
        ks: jax.Array,
    ):
        k_reg, k_hmc, k_sw = jr.split(ks, 3)
        z_reg = jr.normal(k_reg, shape=(L_lad, M, M), dtype=jnp.float64)
        zeta_lr = zeta_lr.at[:, 0].set(z_reg)

        keys_r = jr.split(k_hmc, R)

        def _update_rung(z_l, p_l, tau_r, d_r, kr):
            scale_r = tau_r * lam_ratio

            def _pot_r(zb):
                psi, g, _ = m.efp_tilt_and_grad(zb, z_tgt, lam, z_floor=z_floor)
                return tau_r * psi, tau_r * g

            if n_in == 1:
                zn, pn, acc_p, _ = inf_ghmc_step_batched(
                    z_l, p_l, _pot_r, d_r, pc_in, kr,
                    l_lf=l_lf, gamma_mom=gamma_mom, scale_override=scale_r, step_jitter=step_jitter,
                )
                acc_m = jnp.mean(acc_p)
            else:
                def _inner_r(ic, _):
                    za, pa, ki, a_acc = ic
                    ki, ks_i = jr.split(ki)
                    zb, pb, ap, _ = inf_ghmc_step_batched(
                        za, pa, _pot_r, d_r, pc_in, ks_i,
                        l_lf=l_lf, gamma_mom=gamma_mom, scale_override=scale_r, step_jitter=step_jitter,
                    )
                    return (zb, pb, ki, a_acc + jnp.mean(ap)), None

                (zn, pn, _, a_tot), _ = jax.lax.scan(
                    _inner_r, (z_l, p_l, kr, jnp.asarray(0.0, dtype=jnp.float64)), None, length=n_in
                )
                acc_m = a_tot / float(n_in)

            is_zero = tau_r == 0.0
            zn = jnp.where(is_zero, z_l, zn)
            acc_out = jnp.where(is_zero, jnp.asarray(1.0, dtype=jnp.float64), acc_m)
            psi_base = m.efp_tilt_only(zn, z_tgt, lam, z_floor=z_floor)
            return zn, pn, psi_base, acc_out

        z_rl = jnp.swapaxes(zeta_lr, 0, 1)
        p_rl = jnp.swapaxes(p_lr, 0, 1)
        # For large meshes (M >= 256), scan in blocks of 8 rungs to bound peak VRAM 4x
        if M >= 256 and (R % 8 == 0):
            n_blk = R // 8
            def _blk_body(_, inputs):
                zb, pb, tb, eb, kb = inputs
                return None, jax.vmap(_update_rung)(zb, pb, tb, eb, kb)

            _, (zn_b, pn_b, psi_b, acc_b) = jax.lax.scan(
                _blk_body,
                None,
                (
                    z_rl.reshape((n_blk, 8, L_lad, M, M)),
                    p_rl.reshape((n_blk, 8, L_lad, M, M)),
                    taus.reshape((n_blk, 8)),
                    eps_r.reshape((n_blk, 8)),
                    keys_r.reshape((n_blk, 8) + keys_r.shape[1:]),
                ),
            )
            zn_rl = zn_b.reshape((R, L_lad, M, M))
            pn_rl = pn_b.reshape((R, L_lad, M, M))
            psi_rl = psi_b.reshape((R, L_lad))
            acc_r = acc_b.reshape((R,))
        else:
            zn_rl, pn_rl, psi_rl, acc_r = jax.vmap(_update_rung)(z_rl, p_rl, taus, eps_r, keys_r)
        zeta_lr = jnp.swapaxes(zn_rl, 0, 1)
        p_lr = jnp.swapaxes(pn_rl, 0, 1)
        psi_lr = jnp.swapaxes(psi_rl, 0, 1)

        d_tau = taus[1:] - taus[:-1]
        log_alpha_all = d_tau[None, :] * (psi_lr[:, :-1] - psi_lr[:, 1:])
        swap_prob_all = jnp.exp(jnp.minimum(0.0, log_alpha_all))
        u_sw = jr.uniform(k_sw, shape=(L_lad, R - 1), dtype=jnp.float64)
        pair_idx = jnp.arange(R - 1)
        active = (pair_idx % 2) == parity
        do_swap = (u_sw < swap_prob_all) & active[None, :]

        base_idx = jnp.broadcast_to(jnp.arange(R)[None, :], (L_lad, R))
        left_sw = jnp.pad(do_swap, ((0, 0), (0, 1)), constant_values=False)
        right_sw = jnp.pad(do_swap, ((0, 0), (1, 0)), constant_values=False)
        perm = jnp.where(left_sw, base_idx + 1, jnp.where(right_sw, base_idx - 1, base_idx))

        lad_rows = jnp.arange(L_lad)[:, None]
        zeta_lr = zeta_lr[lad_rows, perm]
        p_lr = p_lr[lad_rows, perm]
        dir_lr = dir_lr[lad_rows, perm]

        hit_bottom_rt = (dir_lr[:, 0] == -1).astype(jnp.int64)
        rt_count = rt_count + hit_bottom_rt
        dir_lr = dir_lr.at[:, 0].set(1)
        dir_lr = dir_lr.at[:, R - 1].set(jnp.where(dir_lr[:, R - 1] == 1, -1, dir_lr[:, R - 1]))

        return zeta_lr, p_lr, dir_lr, rt_count, acc_r, swap_prob_all, active, psi_lr[:, R - 1]

    steps_per_round = max(20, n_adapt // n_ladder_rounds)

    @jax.jit
    def _run_adapt_round(z_in, p_in, taus_in, log_eps_in, k_in, round_idx, d, pc_in, z_tgt):
        m = model.rebind(d)
        dir0 = jnp.zeros((L_lad, R), dtype=jnp.int8).at[:, 0].set(1)
        rt0 = jnp.zeros((L_lad,), dtype=jnp.int64)

        def _body(carry, step_i):
            zc, pc_m, dc, rtc, le, k = carry
            k, ks = jr.split(k)
            eps_r = jnp.exp(le)
            zn, pn, dn, rtn, acc_r, sw_p, act, _ = _one_nrpt_sweep(
                m, pc_in, z_tgt, zc, pc_m, taus_in, eps_r, step_i % 2, dc, rtc, ks
            )
            eta = 0.08 / jnp.sqrt(1.0 + (round_idx * steps_per_round + step_i).astype(jnp.float64) / 20.0)
            le_new = jnp.clip(le + eta * (acc_r - 0.65), math.log(1e-4), math.log(2.5))
            return (zn, pn, dn, rtn, le_new, k), (sw_p, act.astype(jnp.float64), acc_r)

        (zf, pf, _, _, lef, kf), (sw_h, act_h, acc_h) = jax.lax.scan(
            _body,
            (z_in, p_in, dir0, rt0, log_eps_in, k_in),
            jnp.arange(steps_per_round, dtype=jnp.int64),
        )
        sw_num = jnp.sum(sw_h * act_h[:, None, :], axis=(0, 1))
        sw_den = jnp.maximum(jnp.sum(act_h, axis=0) * float(L_lad), 1.0)
        mean_sw = sw_num / sw_den
        return zf, pf, lef, kf, mean_sw, jnp.mean(acc_h, axis=0)

    z_cur, p_cur, le_cur, k_cur = zeta0, p0, log_eps0, k_run
    for rd in range(n_ladder_rounds):
        z_cur, p_cur, le_cur, k_cur, mean_sw, _ = _run_adapt_round(
            z_cur, p_cur, jnp.asarray(taus_np, dtype=jnp.float64), le_cur, k_cur, rd, dyn, precond, z_j
        )
        if rd < n_ladder_rounds - 1:
            rej_np = 1.0 - np.asarray(mean_sw, dtype=np.float64)
            taus_np = _adapt_ladder_taus(taus_np, rej_np)

    taus_frozen = jnp.asarray(taus_np, dtype=jnp.float64)
    eps_frozen = jnp.exp(le_cur)

    n_snaps = max(32, (m_draw + L_lad - 1) // L_lad)
    n_snaps = min(n_snaps, n_keep)
    stride = max(1, n_keep // n_snaps)
    actual_keep = n_snaps * stride

    @jax.jit
    def _run_keep(z_in, p_in, taus_f, eps_f, kk, d, pc_in, z_tgt):
        m = model.rebind(d)
        dir0 = jnp.zeros((L_lad, R), dtype=jnp.int8).at[:, 0].set(1)
        rt0 = jnp.zeros((L_lad,), dtype=jnp.int64)
        phi_sum0 = jnp.zeros((L_lad, model.s_train, model.j_train), dtype=jnp.float64)
        sw_sum0 = jnp.zeros((R - 1,), dtype=jnp.float64)
        sw_cnt0 = jnp.zeros((R - 1,), dtype=jnp.float64)

        def _chunk(carry, c_idx):
            zc, pm, dc, rtc, k, ps, sws, swc = carry
            step_base = c_idx * stride

            def _inner(ic, off):
                zi, pi, di, rti, ki, psi_acc, sw_a, cnt_a = ic
                ki, ks = jr.split(ki)
                zn, pn, dn, rtn, acc_r, sw_p, act, psi_cold = _one_nrpt_sweep(
                    m, pc_in, z_tgt, zi, pi, taus_f, eps_f, (step_base + off) % 2, di, rti, ks
                )
                z_cold = zn[:, R - 1]
                F_cold = m.forward_from_zeta(z_cold, split="train")
                phi_cold = m.normalized_phi_from_F(F_cold)
                sw_a = sw_a + jnp.mean(sw_p, axis=0) * act.astype(jnp.float64)
                cnt_a = cnt_a + act.astype(jnp.float64)
                return (zn, pn, dn, rtn, ki, psi_acc + phi_cold, sw_a, cnt_a), (
                    acc_r[R - 1],
                    psi_cold,
                )

            (zf, pf, df, rtf, kf, psf, swsf, swcf), (acc_cold_h, psi_cold_h) = jax.lax.scan(
                _inner,
                (zc, pm, dc, rtc, k, ps, sws, swc),
                jnp.arange(stride, dtype=jnp.int64),
            )
            z_cold_f = zf[:, R - 1]
            psi_cf = m.efp_tilt_only(z_cold_f, z_tgt, lam, z_floor=z_floor)
            logq_cold = psi_cf - 0.5 * jnp.sum(z_cold_f * z_cold_f, axis=(-1, -2))
            low16 = z_cold_f[:, :4, :4].reshape((L_lad, 16))
            fv = m.forward_from_zeta(z_cold_f, split="val")
            ft = m.forward_from_zeta(z_cold_f, split="test")
            return (zf, pf, df, rtf, kf, psf, swsf, swcf), (
                logq_cold,
                low16,
                fv,
                ft,
                jnp.mean(acc_cold_h),
            )

        (_, _, _, rt_tot, _, phi_tot, sw_sum, sw_cnt), (lq_h, low16_h, fv_h, ft_h, acc_h) = jax.lax.scan(
            _chunk,
            (z_in, p_in, dir0, rt0, kk, phi_sum0, sw_sum0, sw_cnt0),
            jnp.arange(n_snaps, dtype=jnp.int64),
        )
        mu_per_lad = phi_tot / float(actual_keep)
        swap_rates = sw_sum / jnp.maximum(sw_cnt, 1.0)
        return mu_per_lad, rt_tot, swap_rates, lq_h, low16_h, fv_h, ft_h, jnp.mean(acc_h)

    mu_l, rt_tot, sw_rates, lq_h, low16_h, fv_h, ft_h, acc_cold = _run_keep(
        z_cur, p_cur, taus_frozen, eps_frozen, k_cur, dyn, precond, z_j
    )
    mu_l.block_until_ready()
    wall = time.perf_counter() - t0

    mu_l_np = np.asarray(mu_l, dtype=np.float64)
    gaps = compute_gap_summary(mu_l_np, z_target, z_floor=z_floor)

    lq_np = np.asarray(lq_h, dtype=np.float64).T  # (L_lad, n_snaps)
    low16_np = np.asarray(low16_h, dtype=np.float64)  # (n_snaps, L_lad, 16)
    rhat_lq = compute_split_rhat(lq_np)
    rhats_16 = [compute_split_rhat(low16_np[:, :, m].T) for m in range(16)]
    ess_16 = [compute_ess_1d(low16_np[:, :, m].T) for m in range(16)]

    fv_all = np.asarray(fv_h, dtype=np.float64).reshape((-1, model.W_val_csr.shape[0]))
    ft_all = np.asarray(ft_h, dtype=np.float64).reshape((-1, model.W_test_csr.shape[0]))
    if len(ft_all) > m_draw:
        idx = np.linspace(0, len(ft_all) - 1, m_draw).astype(int)
        fv_all = fv_all[idx]
        ft_all = ft_all[idx]

    sw_np = np.asarray(sw_rates, dtype=np.float64)
    return CertResult(
        target_name=target_name,
        certifier="DEO-NRPT",
        lam=float(lam),
        gap_plug=gaps["gap_plug"],
        gap_split=gaps["gap_split"],
        gap_quad=gaps["gap_quad"],
        jk_se=gaps["jk_se"],
        rhat_logq=rhat_lq,
        max_rhat_16=float(np.nanmax(rhats_16)),
        median_ess_16=float(np.nanmedian(ess_16)),
        mean_logq=float(np.mean(lq_np)),
        sd_logq=float(np.std(lq_np)),
        delta_cold=float(eps_frozen[R - 1]),
        accept_cold=float(acc_cold),
        min_swap=float(np.min(sw_np)),
        mean_swap=float(np.mean(sw_np)),
        total_round_trips=int(np.sum(np.asarray(rt_tot))),
        f_val_draws=fv_all,
        f_test_draws=ft_all,
        sigma_draws=np.full(len(ft_all), model.sigma, dtype=np.float64),
        mu_hat=np.mean(mu_l_np, axis=0),
        wall_time=wall,
    )
