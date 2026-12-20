"""Adaptive-Ladder DEO-NRPT-GHMC PrO-EFP (`PT-EFP`) and Plain `EFP-GHMC` for Roll-Call Ideal Points.

Directly ports the universal `PT-EFP` algorithm from `reports/pro_efp_algorithm_specification.md`
(and commits `e6591b1` / `b29f3b9`) to the 106th U.S. Congress probit IRT model without requiring
roll-call-specific coordinate-block Grid-IMH moves:
  1. Whitened prior parameterization: theta = prior_std * zeta, zeta ~ N(0, I_d) (identity for bpv=1.0).
  2. Blended diagonal Fisher/Gauss-Newton preconditioner:
        d_blend = 0.5 * d_FI(theta_ref) + 0.5 * E_{prior}[d_FI(theta)]
     with temperature-scaled diagonal mass M(tau) = diag(1 + tau * d_blend) and optional
     Phase-B per-rung empirical variance refinement (frozen strictly at t_adapt).
  3. Exact-prior-split diagonal `inf-GHMC` kernel with full momentum refresh (gamma_mom = 0.0),
     multiplicative step-size jitter (+/- 15%, strictly exact detailed balance), and Horowitz (1991)
     float64 Metropolis-Hastings correction.
  4. Non-reversible Deterministic Even-Odd Parallel Tempering (`DEO-NRPT`) with exact i.i.d. prior
     regeneration at tau_0 = 0.0, Syed et al. (2022) communication-barrier ladder adaptation over
     [t_ramp, t_adapt), and `n_inner` local transitions per swap.
  5. Robbins-Monro dual update z_{t+1} = (1 - gamma_t) z_t + gamma_t mu_hat_t with
     gamma_t = min(1, c * (t + b)^{-beta}), bounded tilt floor z_floor, and Polyak-Ruppert
     averaging strictly over the frozen final third [2T/3, T).
  6. `N = 1` XLA `optimization_barrier` fix (from commit `e6591b1`): prevents XLA's InstructionFusion
     from fusing `w @ b` / `w.T @ x` matvecs into the preceding `(I, J)` ndtr/exp kLoop when B = 1
     (measured 1.70x speedup on 106th Senate at B = 1, bit-for-bit identical math).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
import time
from typing import Any, Dict, List, Literal, NamedTuple, Optional, Tuple

import pro_efp.config  # noqa: F401
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
from scipy.stats import norm

from pro_efp.rollcall.data import RollcallDataset
from pro_efp.rollcall.qz_samplers import _adapt_ladder_syed, pack_theta, unpack_theta_jnp
from pro_efp.rollcall.trace_util import build_rollcall_online_trace


INV_SQRT_2PI = 1.0 / math.sqrt(2.0 * math.pi)


# ---------------------------------------------------------------------------
# Preconditioner & Exact Bregman Divergence Utilities
# ---------------------------------------------------------------------------


def bregman_d_l(z_a: np.ndarray, z_b: np.ndarray, z_floor: float = 1e-12) -> float:
    """Normalized Bregman / Itakura-Saito PrO divergence D_L(z_a || z_b) = mean(z_a/z_b - 1 - log(z_a/z_b))."""
    za = np.maximum(np.asarray(z_a, dtype=np.float64), z_floor)
    zb = np.maximum(np.asarray(z_b, dtype=np.float64), z_floor)
    dl = np.log(za) - np.log(zb)
    return float(np.mean(np.expm1(dl) - dl))


def build_rollcall_diag_precond(
    ds: RollcallDataset,
    ref_draws: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = None,
    item_prec: float = 1.0,
    n_prior_mc: int = 32,
    seed: int = 0,
) -> np.ndarray:
    """Blended Fisher/Gauss-Newton diagonal curvature d_blend in whitened prior coordinates.

    For theta = prior_std * zeta with zeta ~ N(0, I_d):
        H_FI(zeta)_kk = prior_var_k * H_FI(theta)_kk.
    Blends 0.5 * H_FI(theta_ref) + 0.5 * E_{prior}[H_FI(theta)] so no coordinate has a
    zero-curvature blind spot (analog of Spec Sec. 2.1 blended Gauss-Newton preconditioner).
    """
    I, J = ds.I, ds.J
    dim = I + 2 * J
    prior_var = np.empty(dim, dtype=np.float64)
    prior_var[:I] = 1.0
    prior_var[I:] = 1.0 / float(item_prec)
    prior_std = np.sqrt(prior_var)

    def _fi_diag_theta(x: np.ndarray, b: np.ndarray, a: np.ndarray) -> np.ndarray:
        m = x[:, None] * b[None, :] - a[None, :]
        phi = norm.pdf(m)
        Phi = np.clip(norm.cdf(m), 1e-12, 1.0 - 1e-12)
        w = np.where(ds.train_mask, (phi * phi) / (Phi * (1.0 - Phi)), 0.0)
        return np.concatenate([w @ (b * b), w.T @ (x * x), np.sum(w, axis=0)], axis=0)

    rng = np.random.default_rng(int(seed))
    d_pri = np.zeros(dim, dtype=np.float64)
    for _ in range(int(n_prior_mc)):
        xp = rng.normal(size=I) * prior_std[:I]
        bp = rng.normal(size=J) * prior_std[I : I + J]
        ap = rng.normal(size=J) * prior_std[I + J :]
        d_pri += _fi_diag_theta(xp, bp, ap) / float(n_prior_mc)

    if ref_draws is not None:
        xr, br, ar = ref_draws
        xm = np.mean(np.asarray(xr, dtype=np.float64), axis=0)
        bm = np.mean(np.asarray(br, dtype=np.float64), axis=0)
        am = np.mean(np.asarray(ar, dtype=np.float64), axis=0)
        d_ref = _fi_diag_theta(xm, bm, am)
        d_theta = 0.5 * d_ref + 0.5 * d_pri
    else:
        d_theta = d_pri

    return np.maximum(prior_var * d_theta, 0.0)


# ---------------------------------------------------------------------------
# Core Exact-Prior-Split Diagonal inf-GHMC Primitives (Strict IEEE float64)
# ---------------------------------------------------------------------------


def _eval_tilt_and_grad_zeta(
    zeta: jnp.ndarray,
    I: int,
    J: int,
    s_mat: jnp.ndarray,
    inv_z_mat: jnp.ndarray,
    prior_std: jnp.ndarray,
    use_barrier: bool = False,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Exact PrO tilt psi(zeta), grad_zeta psi(zeta), and p_mat on training matrix."""
    th = prior_std * zeta
    x, beta, alpha = unpack_theta_jnp(th, I, J)
    m = x[:, None] * beta[None, :] - alpha[None, :]
    u = s_mat * m
    p_mat = jax.scipy.special.ndtr(u)
    psi = jnp.sum(p_mat * inv_z_mat)
    phi = INV_SQRT_2PI * jnp.exp(-0.5 * m * m)
    w = (s_mat * inv_z_mat) * phi
    if use_barrier:
        # Commit e6591b1 XLA fix: stop InstructionFusion from fusing matvec into (I,J) kLoop at B=1
        w = jax.lax.optimization_barrier(w)
    g_th = jnp.concatenate([w @ beta, w.T @ x, -jnp.sum(w, axis=0)], axis=0)
    g_zeta = prior_std * g_th
    if use_barrier:
        g_zeta = jax.lax.optimization_barrier(g_zeta)
    return psi, g_zeta, p_mat


def _eval_psi_and_p_zeta(
    zeta: jnp.ndarray,
    I: int,
    J: int,
    s_mat: jnp.ndarray,
    inv_z_mat: jnp.ndarray,
    prior_std: jnp.ndarray,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    th = prior_std * zeta
    x, beta, alpha = unpack_theta_jnp(th, I, J)
    u = s_mat * (x[:, None] * beta[None, :] - alpha[None, :])
    p_mat = jax.scipy.special.ndtr(u)
    return jnp.sum(p_mat * inv_z_mat), p_mat


def _eval_p_only_zeta(
    zeta: jnp.ndarray,
    I: int,
    J: int,
    s_mat: jnp.ndarray,
    prior_std: jnp.ndarray,
) -> jnp.ndarray:
    th = prior_std * zeta
    x, beta, alpha = unpack_theta_jnp(th, I, J)
    return jax.scipy.special.ndtr(s_mat * (x[:, None] * beta[None, :] - alpha[None, :]))


def inf_ghmc_step_rollcall(
    zeta: jnp.ndarray,          # (dim,)
    p: jnp.ndarray,             # (dim,)
    I: int,
    J: int,
    s_mat: jnp.ndarray,
    inv_z_mat: jnp.ndarray,
    prior_std: jnp.ndarray,
    tau: jnp.ndarray,           # scalar in [0, 1]
    delta: jnp.ndarray,         # scalar step size
    omega: jnp.ndarray,         # (dim,) positive diagonal M^{-1/2}
    key: jax.Array,
    l_lf: int = 5,
    gamma_mom: float = 0.0,
    step_jitter: float = 0.15,
    use_barrier: bool = False,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Single-particle exact-prior-split diagonal inf-GHMC step targeting
    q(zeta) proportional to exp(tau * psi(zeta) - 0.5 * ||zeta||^2).

    For ANY positive diagonal vector omega_k > 0, the rotation
        zeta'_k = cos(omega_k * dt) * zeta_k + sin(omega_k * dt) * p_k
        p'_k    = -sin(omega_k * dt) * zeta_k + cos(omega_k * dt) * p_k
    is the EXACT symplectic flow of H_0 = 0.5 * (||zeta||^2 + ||p||^2) under diagonal
    mass M_k = 1 / omega_k^2, and p_k <- p_k + dt * omega_k * tau * grad_k psi is the
    exact symplectic potential kick. Step-size jitter U(1-j, 1+j) is a symmetric mixture
    of exact detailed-balance kernels -> strictly exact detailed balance.

    Returns: (zeta_new, p_new, psi_unscaled_new, p_mat_new, accept_prob).
    """
    k_ref, k_jit, k_mh = jr.split(key, 3)
    xi = jr.normal(k_ref, shape=p.shape, dtype=jnp.float64)
    p0 = gamma_mom * p + math.sqrt(max(0.0, 1.0 - gamma_mom * gamma_mom)) * xi

    dt = jnp.asarray(delta, dtype=jnp.float64)
    if step_jitter > 0.0:
        jf = jr.uniform(k_jit, minval=1.0 - float(step_jitter), maxval=1.0 + float(step_jitter), dtype=jnp.float64)
        dt = dt * jf

    ang = dt * omega
    cs = jnp.cos(ang)
    sn = jnp.sin(ang)

    psi0, g0, pmat0 = _eval_tilt_and_grad_zeta(zeta, I, J, s_mat, inv_z_mat, prior_std, use_barrier=use_barrier)
    h0 = 0.5 * jnp.sum(zeta * zeta + p0 * p0) - tau * psi0

    z_cur = zeta
    p_cur = p0 + 0.5 * dt * (omega * (tau * g0))

    def _mid(carry, _):
        zc, pc = carry
        zc, pc = cs * zc + sn * pc, -sn * zc + cs * pc
        _, gc, _ = _eval_tilt_and_grad_zeta(zc, I, J, s_mat, inv_z_mat, prior_std, use_barrier=use_barrier)
        pc = pc + dt * (omega * (tau * gc))
        return (zc, pc), None

    if l_lf > 1:
        (z_cur, p_cur), _ = jax.lax.scan(_mid, (z_cur, p_cur), None, length=l_lf - 1)

    z_prop = cs * z_cur + sn * p_cur
    p_prop = -sn * z_cur + cs * p_cur
    psi_prop, g_prop, pmat_prop = _eval_tilt_and_grad_zeta(
        z_prop, I, J, s_mat, inv_z_mat, prior_std, use_barrier=use_barrier
    )
    p_prop = p_prop + 0.5 * dt * (omega * (tau * g_prop))

    h_prop = 0.5 * jnp.sum(z_prop * z_prop + p_prop * p_prop) - tau * psi_prop
    log_a = h0 - h_prop
    valid = jnp.isfinite(log_a) & jnp.isfinite(psi_prop) & jnp.all(jnp.isfinite(z_prop))
    ap = jnp.where(valid, jnp.minimum(1.0, jnp.exp(jnp.minimum(0.0, log_a))), 0.0)
    acc = jr.uniform(k_mh, dtype=jnp.float64) < ap

    zeta_new = jnp.where(acc, z_prop, zeta)
    p_new = jnp.where(acc, p_prop, -p0)
    psi_new = jnp.where(acc, psi_prop, psi0)
    pmat_new = jnp.where(acc, pmat_prop, pmat0)
    return zeta_new, p_new, psi_new, pmat_new, ap


# ---------------------------------------------------------------------------
# Hoffman-Gelman Dual Averaging Helper (matches tomography/kernels.py)
# ---------------------------------------------------------------------------


class _DualAvg(NamedTuple):
    log_eps: jnp.ndarray
    log_eps_bar: jnp.ndarray
    H_bar: jnp.ndarray
    mu: jnp.ndarray
    t: jnp.ndarray


def _init_da(eps0: float) -> _DualAvg:
    le = jnp.float64(math.log(max(eps0, 1e-6)))
    return _DualAvg(
        log_eps=le,
        log_eps_bar=le,
        H_bar=jnp.float64(0.0),
        mu=le + jnp.float64(math.log(10.0)),
        t=jnp.int64(0),
    )


def _update_da(st: _DualAvg, acc: jnp.ndarray, target_accept: float = 0.65) -> _DualAvg:
    t_new = st.t + jnp.int64(1)
    tf = t_new.astype(jnp.float64)
    w = 1.0 / (tf + 10.0)
    H_new = (1.0 - w) * st.H_bar + w * (float(target_accept) - acc)
    le_new = jnp.clip(st.mu - (jnp.sqrt(tf) / 0.05) * H_new, math.log(1e-4), math.log(2.5))
    wt = jnp.power(tf, -0.75)
    leb_new = wt * le_new + (1.0 - wt) * st.log_eps_bar
    return _DualAvg(log_eps=le_new, log_eps_bar=leb_new, H_bar=H_new, mu=st.mu, t=t_new)


# ---------------------------------------------------------------------------
# Solver 1: Adaptive-Ladder DEO-NRPT-GHMC PrO-EFP (`PT-EFP`)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RollcallPTEFPConfig:
    n_cold: int = 1                     # number of parallel ladders (1 for N=1, 8 or 64 for ensemble)
    n_rungs: int = 96                   # temperature rungs (96 matches Senate Lambda ~ 45 from tau_0=0)
    tau_min: float = 0.0                # 0.0 => exact i.i.d. prior regeneration every sweep
    n_iters: int = 20_000               # outer DEO sweeps T
    l_lf: int = 5                       # exact-prior-split leapfrog steps
    n_inner: int = 2                    # local inf-GHMC transitions per swap
    gamma_mom: float = 0.0              # 0.0 => full momentum refresh (mandatory for ballistic DEO!)
    step_jitter: float = 0.15           # +/- 15% per-trajectory step jitter
    target_accept: float = 0.65         # Spec Sec. 3 target acceptance
    adapt_ladder: bool = True           # Syed et al. (2022) communication-barrier ladder adaptation
    n_ladder_rounds: int = 5
    adapt_sigma: bool = True            # adapt per-rung diagonal omega_r during Phase B (frozen at t_adapt!)
    lam_scale: float = 1.0              # lam / n
    lam_ramp_start: float = 0.20        # Spec Sec. 3: ramp 0.2 -> 1.0 over first 10%
    lam_ramp_frac: float = 0.10
    adapt_frac: float = 0.40            # Phase B ends at 0.40 T, strictly frozen thereafter
    t_ramp_steps: Optional[int] = None  # optional explicit ramp steps (overrides lam_ramp_frac)
    t_adapt_steps: Optional[int] = None # optional explicit adapt end steps (overrides adapt_frac)
    short_window: int = 500             # trailing short-window ensemble steps
    checkpoint_steps: Tuple[int, ...] = ()  # optional checkpoints (e.g. (30_000, 60_000, 120_000))
    n_save_tail_draws: int = 0          # if >0, save thinned cold-rung draws over [2T/3, T)
    z_floor: float = 1e-3
    z0_floor: float = 0.05
    gain_c: float = 2.0                 # gamma_t = min(1, gain_c / (t + gain_b)^gain_beta)
    gain_beta: float = 1.0
    gain_b: float = 500.0
    item_prec: float = 1.0
    init_mode: Literal["prior", "bayes"] = "prior"
    ladder_block: int = 4               # scan ladders in blocks of `ladder_block` to bound GPU VRAM
    chunk_size: int = 100
    log_every: int = 2_000
    seed: int = 0


def run_rollcall_pt_efp_ghmc(
    ds: RollcallDataset,
    d_precond: np.ndarray,
    bayes_init_draws: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = None,
    config: RollcallPTEFPConfig = RollcallPTEFPConfig(),
    record_online_trace: bool = False,
) -> Dict[str, Any]:
    """Run Adaptive-Ladder DEO-NRPT-GHMC PrO-EFP (`PT-EFP`) on 106th Congress roll-call data."""
    t0 = time.perf_counter()
    I, J = ds.I, ds.J
    dim = I + 2 * J
    L_lad = int(config.n_cold)
    R = int(config.n_rungs)
    assert R >= 4 and R % 2 == 0
    T = int(config.n_iters)
    chunk_size = int(config.chunk_size)
    assert T % chunk_size == 0
    n_in = max(1, int(config.n_inner))
    l_lf = int(config.l_lf)
    exact_prior_r0 = abs(float(config.tau_min)) < 1e-12

    lad_blk = math.gcd(L_lad, max(1, min(L_lad, int(config.ladder_block))))
    n_lad_blks = L_lad // lad_blk
    log_N = math.log(float(L_lad))

    s_mat = jnp.asarray(ds.s_train_mat, dtype=jnp.float64)
    train_mask = jnp.asarray(ds.train_mask)
    te_i = jnp.asarray(ds.test_i, dtype=jnp.int32)
    te_j = jnp.asarray(ds.test_j, dtype=jnp.int32)
    te_y_mask = jnp.asarray(ds.test_y == 1)

    prior_var_np = np.empty(dim, dtype=np.float64)
    prior_var_np[:I] = 1.0
    prior_var_np[I:] = 1.0 / float(config.item_prec)
    prior_std_np = np.sqrt(prior_var_np)
    prior_std = jnp.asarray(prior_std_np, dtype=jnp.float64)
    d_j = jnp.asarray(np.maximum(np.asarray(d_precond, dtype=np.float64), 0.0), dtype=jnp.float64)

    if config.t_ramp_steps is not None:
        t_ramp = max(chunk_size, (int(config.t_ramp_steps) // chunk_size) * chunk_size)
    else:
        t_ramp = max(chunk_size, int(round(float(config.lam_ramp_frac) * T) // chunk_size) * chunk_size)
    if config.t_adapt_steps is not None:
        t_adapt = max(t_ramp + chunk_size, (int(config.t_adapt_steps) // chunk_size) * chunk_size)
    else:
        t_adapt = max(t_ramp + chunk_size, int(round(float(config.adapt_frac) * T) // chunk_size) * chunk_size)
    t_adapt = min(t_adapt, max(t_ramp + chunk_size, ((2 * T) // 3 // chunk_size) * chunk_size))
    tail_start = (2 * T) // 3
    short_start = max(0, T - int(config.short_window))
    ckpt_steps = tuple(sorted(set(int(c) for c in config.checkpoint_steps if 0 < int(c) <= T and int(c) % chunk_size == 0)))
    has_ckpts = len(ckpt_steps) > 0
    save_tail_n = max(0, int(config.n_save_tail_draws))

    key = jr.key(620_000 + int(config.seed) * 37 + L_lad * 11 + R * 3)
    key, k_z0, k_init, k_p = jr.split(key, 4)

    # Initial dual z_0 from 64 prior draws (or 50/50 blend with Bayes draws if init_mode == "bayes")
    z0_prior_states = jr.normal(k_z0, shape=(64, dim), dtype=jnp.float64)
    p0_prior_mean = jax.jit(
        lambda zs: jnp.mean(jax.vmap(lambda z: _eval_p_only_zeta(z, I, J, s_mat, prior_std))(zs), axis=0)
    )(z0_prior_states)

    zeta0 = jr.normal(k_init, shape=(L_lad, R, dim), dtype=jnp.float64)
    if config.init_mode == "bayes":
        if bayes_init_draws is None:
            raise ValueError("bayes_init_draws must be provided when init_mode='bayes'")
        xb, bb, ab = bayes_init_draws
        n_pool = int(xb.shape[0])
        th_pool = pack_theta(xb, bb, ab) / prior_std_np[None, :]
        idx_l = np.arange(L_lad) % n_pool
        if exact_prior_r0:
            zeta0 = zeta0.at[:, R - 1, :].set(jnp.asarray(th_pool[idx_l], dtype=jnp.float64))
        else:
            idx_lr = (np.arange(L_lad * R) % n_pool).reshape((L_lad, R))
            zeta0 = jnp.asarray(th_pool[idx_lr], dtype=jnp.float64)
        p0_bayes_mean = jax.jit(
            lambda zs: jnp.mean(jax.vmap(lambda z: _eval_p_only_zeta(z, I, J, s_mat, prior_std))(zs), axis=0)
        )(jnp.asarray(th_pool[: min(64, n_pool)], dtype=jnp.float64))
        z0_raw = 0.5 * p0_bayes_mean + 0.5 * p0_prior_mean
    else:
        z0_raw = p0_prior_mean
    z0_mat = jnp.where(train_mask, jnp.maximum(z0_raw, float(config.z0_floor)), 1.0)
    p0 = jr.normal(k_p, shape=(L_lad, R, dim), dtype=jnp.float64)

    u_grid = np.linspace(0.0, 1.0, R)
    taus_np = float(config.tau_min) + (1.0 - float(config.tau_min)) * (u_grid ** (2.5 if exact_prior_r0 else 1.0))
    taus_np[0], taus_np[-1] = float(config.tau_min), 1.0
    omega_mat = 1.0 / jnp.sqrt(1.0 + jnp.asarray(taus_np, dtype=jnp.float64)[:, None] * d_j[None, :])
    log_eps = jnp.full((R,), math.log(0.45), dtype=jnp.float64)
    flag0 = jnp.broadcast_to(jnp.where(jnp.arange(R) >= R // 2, jnp.int32(1), jnp.int32(0))[None, :], (L_lad, R))

    pair_idx = jnp.arange(R - 1, dtype=jnp.int32)
    base_idx = jnp.broadcast_to(jnp.arange(R, dtype=jnp.int32)[None, :], (L_lad, R))
    lad_rows = jnp.arange(L_lad, dtype=jnp.int32)[:, None]

    z_floor = float(config.z_floor)
    lam_target = float(config.lam_scale)
    lam_start = float(config.lam_ramp_start)
    gain_c = float(config.gain_c)
    gain_beta = float(config.gain_beta)
    gain_b = float(config.gain_b)
    target_acc = float(config.target_accept)
    gamma_mom = float(config.gamma_mom)
    step_jitter = float(config.step_jitter)

    def _move_one_rung(z_1, p_1, inv_z_mat, tau_r, delta_r, omega_r, key_r):
        def _in_body(ic, _):
            za, pa, ka, a_acc = ic
            ka, ks = jr.split(ka)
            zb, pb, psi_b, _, ap_b = inf_ghmc_step_rollcall(
                za, pa, I, J, s_mat, inv_z_mat, prior_std, tau_r, delta_r, omega_r, ks,
                l_lf=l_lf, gamma_mom=gamma_mom, step_jitter=step_jitter, use_barrier=False,
            )
            return (zb, pb, ka, a_acc + ap_b), psi_b

        (zn, pn, _, a_tot), psis = jax.lax.scan(
            _in_body, (z_1, p_1, key_r, jnp.float64(0.0)), None, length=n_in
        )
        is_z = tau_r == 0.0
        zn_out = jnp.where(is_z, z_1, zn)
        pn_out = jnp.where(is_z, p_1, pn)
        psi_r0, _ = _eval_psi_and_p_zeta(z_1, I, J, s_mat, inv_z_mat, prior_std)
        psi_out = jnp.where(is_z, psi_r0, psis[-1])
        acc_out = jnp.where(is_z, jnp.float64(1.0), a_tot / float(n_in))
        return zn_out, pn_out, psi_out, acc_out

    def _move_one_ladder(z_r, p_r, inv_z_mat, taus_j, eps_r, om_mat, key_l):
        ks = jr.split(key_l, R)
        return jax.vmap(_move_one_rung, in_axes=(0, 0, None, 0, 0, 0, 0))(
            z_r, p_r, inv_z_mat, taus_j, eps_r, om_mat, ks
        )

    def _move_all_ladders(zeta_lr, p_lr, inv_z_mat, taus_j, eps_r, om_mat, key_all):
        ks_l = jr.split(key_all, L_lad)
        if n_lad_blks == 1:
            return jax.vmap(_move_one_ladder, in_axes=(0, 0, None, None, None, None, 0))(
                zeta_lr, p_lr, inv_z_mat, taus_j, eps_r, om_mat, ks_l
            )
        zb = zeta_lr.reshape((n_lad_blks, lad_blk, R, dim))
        pb = p_lr.reshape((n_lad_blks, lad_blk, R, dim))
        kb = ks_l.reshape((n_lad_blks, lad_blk) + ks_l.shape[1:])

        def _blk(_, inp):
            zi, pi, ki = inp
            zn, pn, psin, accn = jax.vmap(_move_one_ladder, in_axes=(0, 0, None, None, None, None, 0))(
                zi, pi, inv_z_mat, taus_j, eps_r, om_mat, ki
            )
            return None, (zn, pn, psin, accn)

        _, (zn_b, pn_b, psi_b, acc_b) = jax.lax.scan(_blk, None, (zb, pb, kb))
        return (
            zn_b.reshape((L_lad, R, dim)),
            pn_b.reshape((L_lad, R, dim)),
            psi_b.reshape((L_lad, R)),
            acc_b.reshape((L_lad, R)),
        )

    class _PTCarry(NamedTuple):
        zeta: jnp.ndarray              # (L_lad, R, dim)
        p: jnp.ndarray                 # (L_lad, R, dim)
        z_mat: jnp.ndarray             # (I, J)
        log_eps: jnp.ndarray           # (R,)
        flag: jnp.ndarray              # (L_lad, R)
        rt_tail: jnp.ndarray           # int64 (counted strictly in frozen tail)
        z_tail_sum: jnp.ndarray        # (I, J)
        pi_test_tail_sum: jnp.ndarray  # (n_test,)
        lse_yea_tail: jnp.ndarray      # (n_test,)
        lse_nay_tail: jnp.ndarray      # (n_test,)
        pi_test_short_sum: jnp.ndarray # (n_test,)
        lse_yea_short: jnp.ndarray     # (n_test,)
        lse_nay_short: jnp.ndarray     # (n_test,)
        tail_count: jnp.ndarray        # int64
        short_count: jnp.ndarray       # int64
        step_t: jnp.ndarray            # int64

    need_chunk_preds = bool(record_online_trace or has_ckpts)

    @jax.jit
    def run_chunk(carry0: _PTCarry, taus_j: jnp.ndarray, om_mat: jnp.ndarray, rng_key: jax.Array):
        def body(carry_in, local_idx: jnp.ndarray):
            if need_chunk_preds:
                st, lpt_acc, pi_acc, lpy_acc, lpn_acc, z_ch_sum = carry_in
            else:
                st = carry_in
            t = st.step_t
            t_f = t.astype(jnp.float64)
            k_step = jr.fold_in(rng_key, local_idx)
            k_r0, k_m, k_sw = jr.split(k_step, 3)

            frac = jnp.minimum(1.0, (t_f + 1.0) / float(max(t_ramp, 1)))
            lam_t = lam_start + (lam_target - lam_start) * frac
            z_safe = jnp.maximum(st.z_mat, z_floor if z_floor > 0.0 else 1e-300)
            inv_z_mat = jnp.where(train_mask, lam_t / z_safe, 0.0)

            zeta_in = st.zeta
            if exact_prior_r0:
                zeta_in = zeta_in.at[:, 0, :].set(jr.normal(k_r0, shape=(L_lad, dim), dtype=jnp.float64))

            eps_r = jnp.exp(st.log_eps)
            zeta_m, p_m, psi_lr, acc_lr = _move_all_ladders(zeta_in, st.p, inv_z_mat, taus_j, eps_r, om_mat, k_m)
            acc_r = jnp.mean(acc_lr, axis=0)  # (R,)

            # DEO Non-Reversible Adjacent Swap
            d_tau = taus_j[1:] - taus_j[:-1]
            log_sw = d_tau[None, :] * (psi_lr[:, :-1] - psi_lr[:, 1:])
            sw_prob = jnp.where(jnp.isfinite(log_sw), jnp.exp(jnp.minimum(0.0, log_sw)), 0.0)
            parity = (t % 2).astype(jnp.int32)
            active = (pair_idx % 2) == parity
            do_swap = (jr.uniform(k_sw, shape=(L_lad, R - 1), dtype=jnp.float64) < sw_prob) & active[None, :]
            left_sw = jnp.pad(do_swap, ((0, 0), (0, 1)), constant_values=False)
            right_sw = jnp.pad(do_swap, ((0, 0), (1, 0)), constant_values=False)
            perm = jnp.where(left_sw, base_idx + 1, jnp.where(right_sw, base_idx - 1, base_idx))

            zeta_n = zeta_m[lad_rows, perm]
            p_n = p_m[lad_rows, perm]
            flag_n = st.flag[lad_rows, perm]

            t_next = t + jnp.int64(1)
            in_tail = t_next > tail_start
            in_short = t_next > short_start
            rt_inc = jnp.sum(jnp.where(flag_n[:, R - 1] == 0, jnp.int64(1), jnp.int64(0)))
            rt_tail_n = st.rt_tail + jnp.where(in_tail, rt_inc, jnp.int64(0))
            flag_n = flag_n.at[:, 0].set(jnp.int32(0)).at[:, R - 1].set(jnp.int32(1))

            # Cold-rung Robbins-Monro dual update
            z_cold = zeta_n[:, R - 1, :]  # (L_lad, dim)
            p_cold = jax.vmap(lambda z: _eval_p_only_zeta(z, I, J, s_mat, prior_std))(z_cold)
            mu_hat = jnp.mean(p_cold, axis=0)
            gamma_t = jnp.minimum(1.0, gain_c / jnp.power(t_f + gain_b, gain_beta))
            z_next = jnp.where(train_mask, (1.0 - gamma_t) * st.z_mat + gamma_t * mu_hat, 1.0)

            # Per-rung step-size adaptation strictly for t < t_adapt (decay counter starts at t_ramp)
            eta = 0.08 / jnp.sqrt(1.0 + jnp.maximum(0.0, t_f - float(t_ramp)) / 25.0)
            le_cand = jnp.clip(st.log_eps + eta * (acc_r - target_acc), math.log(1e-4), math.log(2.5))
            le_n = jnp.where(t < t_adapt, le_cand, st.log_eps)

            # Online cold-rung test predictions over frozen tail [2T/3, T) and short window
            th_cold = z_cold * prior_std[None, :]
            xc, bc, ac = unpack_theta_jnp(th_cold, I, J)
            m_te = xc[:, te_i] * bc[:, te_j] - ac[:, te_j]
            pi_te = jnp.mean(jax.scipy.special.ndtr(m_te), axis=0)
            lse_y = jax.scipy.special.logsumexp(jax.scipy.special.log_ndtr(m_te), axis=0) - log_N
            lse_n = jax.scipy.special.logsumexp(jax.scipy.special.log_ndtr(-m_te), axis=0) - log_N

            st_n = _PTCarry(
                zeta=zeta_n,
                p=p_n,
                z_mat=z_next,
                log_eps=le_n,
                flag=flag_n,
                rt_tail=rt_tail_n,
                z_tail_sum=st.z_tail_sum + jnp.where(in_tail, z_next, 0.0),
                pi_test_tail_sum=st.pi_test_tail_sum + jnp.where(in_tail, pi_te, 0.0),
                lse_yea_tail=jnp.where(in_tail, jnp.logaddexp(st.lse_yea_tail, lse_y), st.lse_yea_tail),
                lse_nay_tail=jnp.where(in_tail, jnp.logaddexp(st.lse_nay_tail, lse_n), st.lse_nay_tail),
                pi_test_short_sum=st.pi_test_short_sum + jnp.where(in_short, pi_te, 0.0),
                lse_yea_short=jnp.where(in_short, jnp.logaddexp(st.lse_yea_short, lse_y), st.lse_yea_short),
                lse_nay_short=jnp.where(in_short, jnp.logaddexp(st.lse_nay_short, lse_n), st.lse_nay_short),
                tail_count=st.tail_count + jnp.where(in_tail, jnp.int64(1), jnp.int64(0)),
                short_count=st.short_count + jnp.where(in_short, jnp.int64(1), jnp.int64(0)),
                step_t=t_next,
            )
            sw_mean_pair = jnp.mean(sw_prob, axis=0)
            s1_r = jnp.mean(zeta_n, axis=0)         # (R, dim)
            s2_r = jnp.mean(zeta_n * zeta_n, axis=0)
            aux = (acc_r[R - 1], sw_mean_pair, active.astype(jnp.float64), s1_r, s2_r, th_cold[0].astype(jnp.float32)) if save_tail_n > 0 else (acc_r[R - 1], sw_mean_pair, active.astype(jnp.float64), s1_r, s2_r)
            if need_chunk_preds:
                lpt_acc_n = jnp.logaddexp(lpt_acc, jnp.where(te_y_mask, lse_y, lse_n))
                pi_acc_n = pi_acc + pi_te
                lpy_acc_n = jnp.logaddexp(lpy_acc, lse_y)
                lpn_acc_n = jnp.logaddexp(lpn_acc, lse_n)
                z_ch_n = z_ch_sum + (z_next if has_ckpts else 0.0)
                return (st_n, lpt_acc_n, pi_acc_n, lpy_acc_n, lpn_acc_n, z_ch_n), aux
            return st_n, aux

        if need_chunk_preds:
            lpt_init_acc = jnp.full((ds.n_test,), -jnp.inf, dtype=jnp.float64)
            pi_init_acc = jnp.zeros((ds.n_test,), dtype=jnp.float64)
            lpy_init_acc = jnp.full((ds.n_test,), -jnp.inf, dtype=jnp.float64)
            lpn_init_acc = jnp.full((ds.n_test,), -jnp.inf, dtype=jnp.float64)
            z_ch_init = jnp.zeros((I, J), dtype=jnp.float64) if has_ckpts else jnp.float64(0.0)
            (st_f, lpt_acc_f, pi_acc_f, lpy_acc_f, lpn_acc_f, z_ch_f), outs = jax.lax.scan(
                body,
                (carry0, lpt_init_acc, pi_init_acc, lpy_init_acc, lpn_init_acc, z_ch_init),
                jnp.arange(chunk_size, dtype=jnp.int64),
            )
            acc_c_h, sw_h, act_h, s1_h, s2_h = outs[0], outs[1], outs[2], outs[3], outs[4]
            sw_num = jnp.sum(sw_h * act_h, axis=0)
            sw_den = jnp.sum(act_h, axis=0)
            log_cs = math.log(float(chunk_size))
            lpt_ch = lpt_acc_f - log_cs
            pi_ch = pi_acc_f / float(chunk_size)
            lpy_ch = lpy_acc_f - log_cs
            lpn_ch = lpn_acc_f - log_cs
            z_ch_mean = z_ch_f / float(chunk_size)
            th_ch = outs[5] if save_tail_n > 0 else jnp.zeros((1,), dtype=jnp.float32)
            return st_f, jnp.mean(acc_c_h), sw_num, sw_den, jnp.mean(s1_h, axis=0), jnp.mean(s2_h, axis=0), lpt_ch, pi_ch, lpy_ch, lpn_ch, z_ch_mean, th_ch
        st_f, outs = jax.lax.scan(body, carry0, jnp.arange(chunk_size, dtype=jnp.int64))
        acc_c_h, sw_h, act_h, s1_h, s2_h = outs[0], outs[1], outs[2], outs[3], outs[4]
        sw_num = jnp.sum(sw_h * act_h, axis=0)
        sw_den = jnp.sum(act_h, axis=0)
        if save_tail_n > 0:
            return st_f, jnp.mean(acc_c_h), sw_num, sw_den, jnp.mean(s1_h, axis=0), jnp.mean(s2_h, axis=0), outs[5]
        return st_f, jnp.mean(acc_c_h), sw_num, sw_den, jnp.mean(s1_h, axis=0), jnp.mean(s2_h, axis=0)

    state = _PTCarry(
        zeta=zeta0,
        p=p0,
        z_mat=z0_mat,
        log_eps=log_eps,
        flag=flag0,
        rt_tail=jnp.int64(0),
        z_tail_sum=jnp.zeros((I, J), dtype=jnp.float64),
        pi_test_tail_sum=jnp.zeros((ds.n_test,), dtype=jnp.float64),
        lse_yea_tail=jnp.full((ds.n_test,), -jnp.inf, dtype=jnp.float64),
        lse_nay_tail=jnp.full((ds.n_test,), -jnp.inf, dtype=jnp.float64),
        pi_test_short_sum=jnp.zeros((ds.n_test,), dtype=jnp.float64),
        lse_yea_short=jnp.full((ds.n_test,), -jnp.inf, dtype=jnp.float64),
        lse_nay_short=jnp.full((ds.n_test,), -jnp.inf, dtype=jnp.float64),
        tail_count=jnp.int64(0),
        short_count=jnp.int64(0),
        step_t=jnp.int64(0),
    )

    # Precompute Syed ladder round boundaries inside [t_ramp, t_adapt)
    n_lad_rds = max(1, int(config.n_ladder_rounds))
    adapt_steps = t_adapt - t_ramp
    rd_len = max(chunk_size, (adapt_steps // n_lad_rds // chunk_size) * chunk_size)
    ladder_update_steps = set()
    if config.adapt_ladder and adapt_steps > 0:
        for rd in range(1, n_lad_rds):
            st_pt = t_ramp + rd * rd_len
            if st_pt < t_adapt:
                ladder_update_steps.add(st_pt)

    taus_j = jnp.asarray(taus_np, dtype=jnp.float64)
    n_chunks = T // chunk_size

    # Round accumulators for ladder + per-rung variance adaptation
    rd_sw_num = np.zeros(R - 1, dtype=np.float64)
    rd_sw_den = np.zeros(R - 1, dtype=np.float64)
    rd_s1 = np.zeros((R, dim), dtype=np.float64)
    rd_s2 = np.zeros((R, dim), dtype=np.float64)
    rd_cnt = 0
    rd_idx = 0

    tail_sw_num = np.zeros(R - 1, dtype=np.float64)
    tail_sw_den = np.zeros(R - 1, dtype=np.float64)
    tail_accs = []
    acc_win = []
    history = []
    lpt_blocks: List[np.ndarray] = []
    pi_blocks: List[np.ndarray] = []
    wall_blocks: List[float] = []
    tail_draws_buf: List[np.ndarray] = []
    tail_draw_stride = max(1, (T - tail_start) // max(1, save_tail_n)) if save_tail_n > 0 else 0
    gpu_wall_cum = 0.0
    lpt_init_np = None
    pi_init_np = None

    # CPU-side per-checkpoint [2c/3, c) accumulators + short-window ring buffer (zero GPU overhead)
    ckpt_accs: Dict[int, Dict[str, Any]] = {}
    checkpoints_out: Dict[int, Dict[str, Any]] = {}
    for c_st in ckpt_steps:
        ckpt_accs[c_st] = {
            "start": (2 * c_st) // 3,
            "z_sum": np.zeros((I, J), dtype=np.float64),
            "pi_sum": np.zeros((ds.n_test,), dtype=np.float64),
            "lpy": np.full((ds.n_test,), -np.inf, dtype=np.float64),
            "lpn": np.full((ds.n_test,), -np.inf, dtype=np.float64),
            "cnt": 0,
        }
    short_buf_len = max(1, int(config.short_window) // chunk_size)
    short_ring: deque = deque(maxlen=short_buf_len)

    if need_chunk_preds:
        th0_cold = zeta0[:, R - 1, :] * prior_std[None, :]
        xi0, bi0, ai0 = unpack_theta_jnp(th0_cold, I, J)
        m_te0 = xi0[:, te_i] * bi0[:, te_j] - ai0[:, te_j]
        pi_init_np = np.asarray(jnp.mean(jax.scipy.special.ndtr(m_te0), axis=0), dtype=np.float64)
        lpy0 = jax.scipy.special.logsumexp(jax.scipy.special.log_ndtr(m_te0), axis=0) - log_N
        lpn0 = jax.scipy.special.logsumexp(jax.scipy.special.log_ndtr(-m_te0), axis=0) - log_N
        lpt_init_np = np.asarray(jnp.where(te_y_mask, lpy0, lpn0), dtype=np.float64)
        compiled_chunk = run_chunk.lower(state, taus_j, omega_mat, key).compile()
    else:
        compiled_chunk = run_chunk

    for ch_i in range(n_chunks):
        key, k_ch = jr.split(key)
        t_c0 = time.perf_counter()
        if need_chunk_preds:
            state, acc_c_j, sw_num_j, sw_den_j, s1_j, s2_j, lpt_ch_j, pi_ch_j, lpy_ch_j, lpn_ch_j, z_ch_j, th_ch_j = compiled_chunk(state, taus_j, omega_mat, k_ch)
            jax.block_until_ready(lpt_ch_j)
            gpu_wall_cum += time.perf_counter() - t_c0
            lpt_ch_np = np.asarray(lpt_ch_j, dtype=np.float64)
            pi_ch_np = np.asarray(pi_ch_j, dtype=np.float64)
            if record_online_trace:
                lpt_blocks.append(lpt_ch_np)
                pi_blocks.append(pi_ch_np)
                wall_blocks.append(float(gpu_wall_cum))
            if has_ckpts:
                lpy_ch_np = np.asarray(lpy_ch_j, dtype=np.float64)
                lpn_ch_np = np.asarray(lpn_ch_j, dtype=np.float64)
                z_ch_np = np.asarray(z_ch_j, dtype=np.float64)
                short_ring.append((pi_ch_np, lpy_ch_np, lpn_ch_np))
        else:
            if save_tail_n > 0:
                state, acc_c_j, sw_num_j, sw_den_j, s1_j, s2_j, th_ch_j = compiled_chunk(state, taus_j, omega_mat, k_ch)
            else:
                state, acc_c_j, sw_num_j, sw_den_j, s1_j, s2_j = compiled_chunk(state, taus_j, omega_mat, k_ch)
                th_ch_j = None
            jax.block_until_ready(acc_c_j)
        cur_step = int(state.step_t)
        if save_tail_n > 0 and th_ch_j is not None and cur_step > tail_start:
            g_steps = ch_i * chunk_size + np.arange(1, chunk_size + 1)
            rel = g_steps - tail_start - 1
            keep_m = (g_steps > tail_start) & ((rel % tail_draw_stride) == 0)
            if np.any(keep_m):
                tail_draws_buf.append(np.asarray(th_ch_j, dtype=np.float32)[keep_m])
        if has_ckpts:
            for c_st, ca in ckpt_accs.items():
                if ca["start"] < cur_step <= c_st:
                    ca["z_sum"] += z_ch_np
                    ca["pi_sum"] += pi_ch_np
                    ca["lpy"] = np.logaddexp(ca["lpy"], lpy_ch_np)
                    ca["lpn"] = np.logaddexp(ca["lpn"], lpn_ch_np)
                    ca["cnt"] += 1
                if cur_step == c_st and ca["cnt"] > 0:
                    cnt_c = float(ca["cnt"])
                    log_cnt_c = math.log(cnt_c)
                    zb_c = (ca["z_sum"] / cnt_c)[ds.train_i, ds.train_j]
                    zf_c = np.asarray(state.z_mat, dtype=np.float64)[ds.train_i, ds.train_j]
                    b_pi_c = ca["pi_sum"] / cnt_c
                    b_lpy_c = ca["lpy"] - log_cnt_c
                    b_lpn_c = ca["lpn"] - log_cnt_c
                    b_lpt_c = np.where(ds.test_y == 1, b_lpy_c, b_lpn_c)
                    # Short-window ensemble at checkpoint
                    sh_n = float(len(short_ring))
                    sh_pi_c = np.mean([r[0] for r in short_ring], axis=0)
                    sh_lpy_c = np.logaddexp.reduce([r[1] for r in short_ring]) - math.log(sh_n)
                    sh_lpn_c = np.logaddexp.reduce([r[2] for r in short_ring]) - math.log(sh_n)
                    sh_lpt_c = np.where(ds.test_y == 1, sh_lpy_c, sh_lpn_c)
                    # Snapshot at checkpoint
                    fb_c = np.asarray(state.zeta[:, R - 1, :] * prior_std[None, :], dtype=np.float64)
                    fx_c, fbt_c, fa_c = fb_c[:, :I], fb_c[:, I : I + J], fb_c[:, I + J :]
                    m_sc = fx_c[:, ds.test_i] * fbt_c[:, ds.test_j] - fa_c[:, ds.test_j]
                    sn_pi_c = np.asarray(jnp.mean(jax.scipy.special.ndtr(jnp.asarray(m_sc)), axis=0), dtype=np.float64)
                    sn_lpy_c = np.asarray(jax.scipy.special.logsumexp(jax.scipy.special.log_ndtr(jnp.asarray(m_sc)), axis=0) - log_N, dtype=np.float64)
                    sn_lpn_c = np.asarray(jax.scipy.special.logsumexp(jax.scipy.special.log_ndtr(-jnp.asarray(m_sc)), axis=0) - log_N, dtype=np.float64)
                    sn_lpt_c = np.where(ds.test_y == 1, sn_lpy_c, sn_lpn_c)
                    checkpoints_out[c_st] = {
                        "step": c_st,
                        "gpu_wall_seconds": float(gpu_wall_cum),
                        "wall_seconds": float(time.perf_counter() - t0),
                        "z_bar_obs": zb_c,
                        "log_z_bar_obs": np.log(np.maximum(zb_c, 1e-300)),
                        "z_final_obs": zf_c,
                        "log_z_final_obs": np.log(np.maximum(zf_c, 1e-300)),
                        "drift_DL": float(bregman_d_l(zf_c, zb_c)),
                        "bank_pi_hat_test": b_pi_c,
                        "bank_log_pi_yea_test": b_lpy_c,
                        "bank_log_pi_nay_test": b_lpn_c,
                        "bank_log_p_true_test": b_lpt_c,
                        "short_pi_hat_test": sh_pi_c,
                        "short_log_pi_yea_test": sh_lpy_c,
                        "short_log_pi_nay_test": sh_lpn_c,
                        "short_log_p_true_test": sh_lpt_c,
                        "snap_pi_hat_test": sn_pi_c,
                        "snap_log_pi_yea_test": sn_lpy_c,
                        "snap_log_pi_nay_test": sn_lpn_c,
                        "snap_log_p_true_test": sn_lpt_c,
                        "final_bank": fb_c,
                    }
        acc_c_f = float(acc_c_j)
        sw_num_np = np.asarray(sw_num_j, dtype=np.float64)
        sw_den_np = np.asarray(sw_den_j, dtype=np.float64)
        acc_win.append(acc_c_f)

        # Accumulate ladder & variance stats during Phase B [t_ramp, t_adapt)
        if cur_step > t_ramp and cur_step <= t_adapt:
            rd_sw_num += sw_num_np
            rd_sw_den += sw_den_np
            rd_s1 += np.asarray(s1_j, dtype=np.float64)
            rd_s2 += np.asarray(s2_j, dtype=np.float64)
            rd_cnt += 1

        if cur_step in ladder_update_steps and rd_cnt > 0:
            sw_rd = rd_sw_num / np.maximum(rd_sw_den, 1.0)
            taus_np = _adapt_ladder_syed(taus_np, sw_rd)
            taus_j = jnp.asarray(taus_np, dtype=jnp.float64)
            rd_idx += 1
            if config.adapt_sigma and rd_idx <= (n_lad_rds - 2):
                m1 = rd_s1 / float(rd_cnt)
                m2 = rd_s2 / float(rd_cnt)
                var_r = np.maximum(m2 - m1 * m1, 1e-3)
                # Smoothly blend with prior var = 1.0; keep rung 0 exact prior omega = 1.0
                om_np = np.sqrt(np.clip(0.85 * var_r + 0.15, 1e-3, 4.0))
                if exact_prior_r0:
                    om_np[0, :] = 1.0
                omega_mat = jnp.asarray(om_np, dtype=jnp.float64)
            elif not config.adapt_sigma:
                omega_mat = 1.0 / jnp.sqrt(1.0 + taus_j[:, None] * d_j[None, :])
            rd_sw_num.fill(0.0)
            rd_sw_den.fill(0.0)
            rd_s1.fill(0.0)
            rd_s2.fill(0.0)
            rd_cnt = 0

        if cur_step > tail_start:
            tail_sw_num += sw_num_np
            tail_sw_den += sw_den_np
            tail_accs.append(acc_c_f)

        if cur_step % config.log_every == 0 or cur_step == T:
            el = time.perf_counter() - t0
            z_np = np.asarray(state.z_mat, dtype=np.float64)[ds.train_i, ds.train_j]
            sw_cur = sw_num_np / np.maximum(sw_den_np, 1.0)
            rec = {
                "step": cur_step,
                "eps_cold": float(jnp.exp(state.log_eps[-1])),
                "acc_cold": float(np.mean(acc_win)),
                "sw_min": float(np.min(sw_cur)),
                "sw_mean": float(np.mean(sw_cur)),
                "lambda_bar": float(np.sum(1.0 - sw_cur)),
                "z_min": float(np.min(z_np)),
                "n_floored": int(np.sum(z_np < z_floor)) if z_floor > 0 else 0,
                "rt_tail": int(state.rt_tail),
                "wall_s": float(el),
            }
            history.append(rec)
            print(
                f"[PT-EFP-GHMC N={L_lad} R={R} T={T//1000}k ni={n_in} L={l_lf}] step={cur_step:6d}/{T} | "
                f"eps_c={rec['eps_cold']:.4f} acc_c={rec['acc_cold']:.3f} sw=[{rec['sw_min']:.2f},{rec['sw_mean']:.2f}] "
                f"Lam={rec['lambda_bar']:.1f} RTs_tail={rec['rt_tail']} z_min={rec['z_min']:.2e} | t={el:.1f}s",
                flush=True,
            )
            acc_win.clear()

    wall = time.perf_counter() - t0
    tail_cnt = int(state.tail_count)
    log_tail = math.log(float(tail_cnt))
    z_bar_mat = np.asarray(state.z_tail_sum, dtype=np.float64) / float(tail_cnt)
    z_bar_obs = z_bar_mat[ds.train_i, ds.train_j]
    z_final_obs = np.asarray(state.z_mat, dtype=np.float64)[ds.train_i, ds.train_j]
    drift_dl = bregman_d_l(z_final_obs, z_bar_obs)

    tail_sw = tail_sw_num / np.maximum(tail_sw_den, 1.0)
    bank_pi = np.asarray(state.pi_test_tail_sum, dtype=np.float64) / float(tail_cnt)
    bank_lpy = np.asarray(state.lse_yea_tail, dtype=np.float64) - log_tail
    bank_lpn = np.asarray(state.lse_nay_tail, dtype=np.float64) - log_tail
    bank_lpt = np.where(ds.test_y == 1, bank_lpy, bank_lpn)

    short_cnt = int(state.short_count)
    log_short = math.log(float(max(short_cnt, 1)))
    short_pi = np.asarray(state.pi_test_short_sum, dtype=np.float64) / float(max(short_cnt, 1))
    short_lpy = np.asarray(state.lse_yea_short, dtype=np.float64) - log_short
    short_lpn = np.asarray(state.lse_nay_short, dtype=np.float64) - log_short
    short_lpt = np.where(ds.test_y == 1, short_lpy, short_lpn)

    final_bank_np = np.asarray(state.zeta[:, R - 1, :] * prior_std[None, :], dtype=np.float64)
    fx, fb, fa = final_bank_np[:, :I], final_bank_np[:, I : I + J], final_bank_np[:, I + J :]
    m_snap = fx[:, ds.test_i] * fb[:, ds.test_j] - fa[:, ds.test_j]
    snap_pi = np.asarray(jnp.mean(jax.scipy.special.ndtr(jnp.asarray(m_snap)), axis=0), dtype=np.float64)
    snap_lpy = np.asarray(jax.scipy.special.logsumexp(jax.scipy.special.log_ndtr(jnp.asarray(m_snap)), axis=0) - log_N, dtype=np.float64)
    snap_lpn = np.asarray(jax.scipy.special.logsumexp(jax.scipy.special.log_ndtr(-jnp.asarray(m_snap)), axis=0) - log_N, dtype=np.float64)
    snap_lpt = np.where(ds.test_y == 1, snap_lpy, snap_lpn)

    out_dict: Dict[str, Any] = {
        "variant": "pt_efp_ghmc",
        "N": L_lad,
        "R": R,
        "tau_min": float(config.tau_min),
        "T": T,
        "L": l_lf,
        "n_inner": n_in,
        "gamma_mom": gamma_mom,
        "step_jitter": step_jitter,
        "adapt_ladder": bool(config.adapt_ladder),
        "adapt_sigma": bool(config.adapt_sigma),
        "init_mode": config.init_mode,
        "z_floor": z_floor,
        "gain_c": gain_c,
        "gain_beta": gain_beta,
        "gain_b": gain_b,
        "t_ramp": int(t_ramp),
        "t_adapt": int(t_adapt),
        "step_size_cold_frozen": float(jnp.exp(state.log_eps[-1])),
        "step_size_hot_frozen": float(jnp.exp(state.log_eps[1])),
        "acc_cold_tail": float(np.mean(tail_accs)) if tail_accs else 0.0,
        "min_swap_tail": float(np.min(tail_sw)),
        "mean_swap_tail": float(np.mean(tail_sw)),
        "lambda_barrier_tail": float(np.sum(1.0 - tail_sw)),
        "round_trips_tail": int(state.rt_tail),
        "taus_frozen": taus_np.tolist(),
        "omega_cold_x_med": float(np.median(np.asarray(omega_mat[-1, :I]))),
        "z_bar_min": float(np.min(z_bar_obs)),
        "n_z_bar_floored": int(np.sum(z_bar_obs < z_floor)) if z_floor > 0 else 0,
        "drift_DL": float(drift_dl),
        "grad_evals": int(L_lad * (R - (1 if exact_prior_r0 else 0)) * T * n_in * (l_lf + 1)),
        "wall_seconds": float(wall),
        "gpu_wall_seconds": float(gpu_wall_cum) if need_chunk_preds else float(wall),
        "history": history,
        "online_trace": (
            build_rollcall_online_trace(
                lpt_blocks, wall_blocks, chunk_size=chunk_size,
                window_mode="last_third", log_p_true_init=lpt_init_np,
                pi_blocks=pi_blocks, pi_init=pi_init_np, y_test=ds.test_y,
            )
            if record_online_trace else None
        ),
        "z_bar_obs": z_bar_obs,
        "log_z_bar_obs": np.log(np.maximum(z_bar_obs, 1e-300)),
        "z_final_obs": z_final_obs,
        "log_z_final_obs": np.log(np.maximum(z_final_obs, 1e-300)),
        "bank_pi_hat_test": bank_pi,
        "bank_log_pi_yea_test": bank_lpy,
        "bank_log_pi_nay_test": bank_lpn,
        "bank_log_p_true_test": bank_lpt,
        "short_pi_hat_test": short_pi,
        "short_log_pi_yea_test": short_lpy,
        "short_log_pi_nay_test": short_lpn,
        "short_log_p_true_test": short_lpt,
        "snap_pi_hat_test": snap_pi,
        "snap_log_pi_yea_test": snap_lpy,
        "snap_log_pi_nay_test": snap_lpn,
        "snap_log_p_true_test": snap_lpt,
        "final_bank": final_bank_np,
    }
    if has_ckpts:
        out_dict["checkpoints"] = checkpoints_out
    if save_tail_n > 0 and tail_draws_buf:
        th_tail = np.concatenate(tail_draws_buf, axis=0)[:save_tail_n]
        out_dict["tail_x_draws"] = th_tail[:, :I]
        out_dict["tail_beta_draws"] = th_tail[:, I : I + J]
        out_dict["tail_alpha_draws"] = th_tail[:, I + J :]
    return out_dict


# ---------------------------------------------------------------------------
# Solver 2: Plain `EFP-GHMC` (R = 1, Exact-Prior-Split inf-GHMC + N=1 Barrier)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RollcallEFPGHMCConfig:
    n_particles: int = 1
    n_iters: int = 100_000
    l_lf: int = 5
    n_inner: int = 1
    gamma_mom: float = 0.0
    step_jitter: float = 0.15
    target_accept: float = 0.65
    adapt_sigma: bool = True
    post_ramp_adapt: bool = True
    lam_scale: float = 1.0
    lam_ramp_start: float = 0.20
    lam_ramp_frac: float = 0.10
    adapt_frac: float = 0.40
    z_floor: float = 1e-3
    z0_floor: float = 0.05
    gain_c: float = 2.0
    gain_beta: float = 1.0
    gain_b: float = 500.0
    item_prec: float = 1.0
    init_mode: Literal["prior", "bayes"] = "prior"
    use_n1_barrier: bool = True
    chunk_size: int = 200
    log_every: int = 10_000
    seed: int = 0


def run_rollcall_efp_ghmc(
    ds: RollcallDataset,
    d_precond: np.ndarray,
    bayes_init_draws: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = None,
    config: RollcallEFPGHMCConfig = RollcallEFPGHMCConfig(),
) -> Dict[str, Any]:
    """Plain single-temperature exact-prior-split `inf-GHMC` PrO-EFP (`R = 1`) with commit `e6591b1` N=1 XLA barrier."""
    t0 = time.perf_counter()
    I, J = ds.I, ds.J
    dim = I + 2 * J
    N = int(config.n_particles)
    T = int(config.n_iters)
    chunk_size = int(config.chunk_size)
    assert T % chunk_size == 0
    l_lf = int(config.l_lf)
    n_in = max(1, int(config.n_inner))
    log_N = math.log(float(N))
    use_barrier = bool(config.use_n1_barrier and (N == 1))

    s_mat = jnp.asarray(ds.s_train_mat, dtype=jnp.float64)
    train_mask = jnp.asarray(ds.train_mask)
    te_i = jnp.asarray(ds.test_i, dtype=jnp.int32)
    te_j = jnp.asarray(ds.test_j, dtype=jnp.int32)
    te_y_mask = jnp.asarray(ds.test_y == 1)

    prior_var_np = np.empty(dim, dtype=np.float64)
    prior_var_np[:I] = 1.0
    prior_var_np[I:] = 1.0 / float(config.item_prec)
    prior_std_np = np.sqrt(prior_var_np)
    prior_std = jnp.asarray(prior_std_np, dtype=jnp.float64)
    omega0 = jnp.asarray(1.0 / np.sqrt(1.0 + np.maximum(d_precond, 0.0)), dtype=jnp.float64)

    t_ramp = max(chunk_size, int(round(float(config.lam_ramp_frac) * T) // chunk_size) * chunk_size)
    t_adapt = max(t_ramp + chunk_size, int(round(float(config.adapt_frac) * T) // chunk_size) * chunk_size)
    t_adapt = min(t_adapt, ((2 * T) // 3 // chunk_size) * chunk_size)
    m_upd_1 = t_ramp + int(0.40 * (t_adapt - t_ramp))
    m_upd_2 = t_ramp + int(0.70 * (t_adapt - t_ramp))
    tail_start = (2 * T) // 3

    key = jr.key(640_000 + int(config.seed) * 31 + N * 13)
    key, k_z0, k_init, k_p = jr.split(key, 4)
    p0_prior_mean = jax.jit(
        lambda zs: jnp.mean(jax.vmap(lambda z: _eval_p_only_zeta(z, I, J, s_mat, prior_std))(zs), axis=0)
    )(jr.normal(k_z0, shape=(64, dim), dtype=jnp.float64))

    if config.init_mode == "bayes":
        if bayes_init_draws is None:
            raise ValueError("bayes_init_draws required for init_mode='bayes'")
        xb, bb, ab = bayes_init_draws
        th_pool = pack_theta(xb, bb, ab) / prior_std_np[None, :]
        zeta0 = jnp.asarray(th_pool[np.arange(N) % len(th_pool)], dtype=jnp.float64)
        p0_bayes_mean = jax.jit(
            lambda zs: jnp.mean(jax.vmap(lambda z: _eval_p_only_zeta(z, I, J, s_mat, prior_std))(zs), axis=0)
        )(jnp.asarray(th_pool[: min(64, len(th_pool))], dtype=jnp.float64))
        z0_raw = 0.5 * p0_bayes_mean + 0.5 * p0_prior_mean
    else:
        zeta0 = jr.normal(k_init, shape=(N, dim), dtype=jnp.float64)
        z0_raw = p0_prior_mean
    z0_mat = jnp.where(train_mask, jnp.maximum(z0_raw, float(config.z0_floor)), 1.0)
    p0 = jr.normal(k_p, shape=(N, dim), dtype=jnp.float64)
    da0 = _init_da(0.45)

    tau1 = jnp.float64(1.0)
    z_floor = float(config.z_floor)
    lam_target = float(config.lam_scale)
    lam_start = float(config.lam_ramp_start)
    gain_c = float(config.gain_c)
    gain_beta = float(config.gain_beta)
    gain_b = float(config.gain_b)
    target_acc = float(config.target_accept)
    gamma_mom = float(config.gamma_mom)
    step_jitter = float(config.step_jitter)

    class _EFPCarry(NamedTuple):
        zeta: jnp.ndarray
        p: jnp.ndarray
        z_mat: jnp.ndarray
        omega: jnp.ndarray
        da: _DualAvg
        w_cnt: jnp.ndarray
        w_mean: jnp.ndarray
        w_m2: jnp.ndarray
        z_tail_sum: jnp.ndarray
        pi_test_tail_sum: jnp.ndarray
        lse_yea_tail: jnp.ndarray
        lse_nay_tail: jnp.ndarray
        tail_count: jnp.ndarray
        step_t: jnp.ndarray

    def _move_one(z_1, p_1, inv_z_mat, delta, omega, k1):
        def _in_b(ic, _):
            za, pa, ka, mu_acc, a_acc = ic
            ka, ks = jr.split(ka)
            zb, pb, _, pm_b, ap_b = inf_ghmc_step_rollcall(
                za, pa, I, J, s_mat, inv_z_mat, prior_std, tau1, delta, omega, ks,
                l_lf=l_lf, gamma_mom=gamma_mom, step_jitter=step_jitter, use_barrier=use_barrier,
            )
            return (zb, pb, ka, mu_acc + pm_b, a_acc + ap_b), None

        (zn, pn, _, mu_tot, a_tot), _ = jax.lax.scan(
            _in_b, (z_1, p_1, k1, jnp.zeros((I, J), dtype=jnp.float64), jnp.float64(0.0)), None, length=n_in
        )
        return zn, pn, mu_tot / float(n_in), a_tot / float(n_in)

    @jax.jit
    def run_chunk(carry0: _EFPCarry, rng_key: jax.Array):
        def body(st: _EFPCarry, local_idx: jnp.ndarray):
            t = st.step_t
            t_f = t.astype(jnp.float64)
            da = st.da
            if config.post_ramp_adapt:
                da_rst = _DualAvg(
                    log_eps=da.log_eps,
                    log_eps_bar=da.log_eps,
                    H_bar=jnp.float64(0.0),
                    mu=da.log_eps + jnp.float64(math.log(10.0)),
                    t=jnp.int64(0),
                )
                da = jax.tree_util.tree_map(lambda a, b: jnp.where(t == t_ramp, a, b), da_rst, da)

            eps = jnp.where(t < t_adapt, jnp.exp(da.log_eps), jnp.exp(da.log_eps_bar))
            frac = jnp.minimum(1.0, (t_f + 1.0) / float(max(t_ramp, 1)))
            lam_t = lam_start + (lam_target - lam_start) * frac
            z_safe = jnp.maximum(st.z_mat, z_floor if z_floor > 0.0 else 1e-300)
            inv_z_mat = jnp.where(train_mask, lam_t / z_safe, 0.0)

            ks = jr.split(jr.fold_in(rng_key, local_idx), N)
            if N == 1:
                z1, p1, mu_hat, mean_acc = _move_one(st.zeta[0], st.p[0], inv_z_mat, eps, st.omega, ks[0])
                zeta_n = z1[None, :]
                p_n = p1[None, :]
            else:
                zeta_n, p_n, mus, accs = jax.vmap(_move_one, in_axes=(0, 0, None, None, None, 0))(
                    st.zeta, st.p, inv_z_mat, eps, st.omega, ks
                )
                mu_hat = jnp.mean(mus, axis=0)
                mean_acc = jnp.mean(accs)

            gamma_t = jnp.minimum(1.0, gain_c / jnp.power(t_f + gain_b, gain_beta))
            z_next = jnp.where(train_mask, (1.0 - gamma_t) * st.z_mat + gamma_t * mu_hat, 1.0)

            # Optional Welford omega adaptation during [t_ramp, m_upd_2]
            in_adapt = (t >= t_ramp) & (t < t_adapt)
            reset_w = (t == t_ramp) | (t == m_upd_1)
            w_cnt_c = jnp.where(reset_w, jnp.float64(0.0), st.w_cnt)
            w_mean_c = jnp.where(reset_w, jnp.zeros((dim,), dtype=jnp.float64), st.w_mean)
            w_m2_c = jnp.where(reset_w, jnp.zeros((dim,), dtype=jnp.float64), st.w_m2)

            b_mean = jnp.mean(zeta_n, axis=0)
            b_m2 = jnp.sum((zeta_n - b_mean[None, :]) ** 2, axis=0)
            n_f = float(N)
            new_cnt = w_cnt_c + n_f
            dm = b_mean - w_mean_c
            new_mean = w_mean_c + dm * (n_f / new_cnt)
            new_m2 = w_m2_c + b_m2 + (dm * dm) * (w_cnt_c * n_f / new_cnt)

            w_cnt_n = jnp.where(in_adapt, new_cnt, st.w_cnt)
            w_mean_n = jnp.where(in_adapt, new_mean, st.w_mean)
            w_m2_n = jnp.where(in_adapt, new_m2, st.w_m2)

            do_om_upd = bool(config.adapt_sigma) & ((t == m_upd_1) | (t == m_upd_2))
            emp_var = w_m2_n / jnp.maximum(w_cnt_n - 1.0, 1.0)
            om_cand = jnp.sqrt(jnp.clip(0.85 * emp_var + 0.15, 1e-3, 4.0))
            omega_n = jnp.where(do_om_upd, om_cand, st.omega)

            da_cand = _update_da(da, mean_acc, target_accept=target_acc)
            # Reset DualAvg cleanly right after an omega jump so step size re-centers quickly
            da_om_rst = _DualAvg(
                log_eps=da.log_eps,
                log_eps_bar=da.log_eps,
                H_bar=jnp.float64(0.0),
                mu=da.log_eps + jnp.float64(math.log(10.0)),
                t=jnp.int64(0),
            )
            da_next = jax.tree_util.tree_map(
                lambda a, b: jnp.where(t < t_adapt, a, b),
                jax.tree_util.tree_map(lambda a, b: jnp.where(do_om_upd, a, b), da_om_rst, da_cand),
                da,
            )

            t_next = t + jnp.int64(1)
            in_tail = t_next > tail_start
            th_n = zeta_n * prior_std[None, :]
            xn, bn, an = unpack_theta_jnp(th_n, I, J)
            m_te = xn[:, te_i] * bn[:, te_j] - an[:, te_j]
            pi_te = jnp.mean(jax.scipy.special.ndtr(m_te), axis=0)
            lse_y = jax.scipy.special.logsumexp(jax.scipy.special.log_ndtr(m_te), axis=0) - log_N
            lse_n = jax.scipy.special.logsumexp(jax.scipy.special.log_ndtr(-m_te), axis=0) - log_N

            st_n = _EFPCarry(
                zeta=zeta_n,
                p=p_n,
                z_mat=z_next,
                omega=omega_n,
                da=da_next,
                w_cnt=w_cnt_n,
                w_mean=w_mean_n,
                w_m2=w_m2_n,
                z_tail_sum=st.z_tail_sum + jnp.where(in_tail, z_next, 0.0),
                pi_test_tail_sum=st.pi_test_tail_sum + jnp.where(in_tail, pi_te, 0.0),
                lse_yea_tail=jnp.where(in_tail, jnp.logaddexp(st.lse_yea_tail, lse_y), st.lse_yea_tail),
                lse_nay_tail=jnp.where(in_tail, jnp.logaddexp(st.lse_nay_tail, lse_n), st.lse_nay_tail),
                tail_count=st.tail_count + jnp.where(in_tail, jnp.int64(1), jnp.int64(0)),
                step_t=t_next,
            )
            return st_n, mean_acc

        st_f, accs = jax.lax.scan(body, carry0, jnp.arange(chunk_size, dtype=jnp.int64))
        return st_f, jnp.mean(accs)

    state = _EFPCarry(
        zeta=zeta0,
        p=p0,
        z_mat=z0_mat,
        omega=omega0,
        da=da0,
        w_cnt=jnp.float64(0.0),
        w_mean=jnp.zeros((dim,), dtype=jnp.float64),
        w_m2=jnp.zeros((dim,), dtype=jnp.float64),
        z_tail_sum=jnp.zeros((I, J), dtype=jnp.float64),
        pi_test_tail_sum=jnp.zeros((ds.n_test,), dtype=jnp.float64),
        lse_yea_tail=jnp.full((ds.n_test,), -jnp.inf, dtype=jnp.float64),
        lse_nay_tail=jnp.full((ds.n_test,), -jnp.inf, dtype=jnp.float64),
        tail_count=jnp.int64(0),
        step_t=jnp.int64(0),
    )

    n_chunks = T // chunk_size
    acc_win, tail_accs, history = [], [], []
    for _ in range(n_chunks):
        key, k_ch = jr.split(key)
        state, acc_j = run_chunk(state, k_ch)
        jax.block_until_ready(acc_j)
        cur_step = int(state.step_t)
        af = float(acc_j)
        acc_win.append(af)
        if cur_step > tail_start:
            tail_accs.append(af)
        if cur_step % config.log_every == 0 or cur_step == T:
            el = time.perf_counter() - t0
            z_np = np.asarray(state.z_mat, dtype=np.float64)[ds.train_i, ds.train_j]
            eps_c = float(jnp.exp(state.da.log_eps_bar if cur_step >= t_adapt else state.da.log_eps))
            rec = {
                "step": cur_step,
                "eps": eps_c,
                "acc": float(np.mean(acc_win)),
                "omega_x_med": float(np.median(np.asarray(state.omega[:I]))),
                "z_min": float(np.min(z_np)),
                "wall_s": float(el),
            }
            history.append(rec)
            print(
                f"[EFP-GHMC N={N} T={T//1000}k L={l_lf} bar={use_barrier}] step={cur_step:6d}/{T} | "
                f"eps={rec['eps']:.4f} acc={rec['acc']:.3f} om_x={rec['omega_x_med']:.3f} "
                f"z_min={rec['z_min']:.2e} | t={el:.1f}s",
                flush=True,
            )
            acc_win.clear()

    wall = time.perf_counter() - t0
    tail_cnt = int(state.tail_count)
    log_tail = math.log(float(tail_cnt))
    z_bar_mat = np.asarray(state.z_tail_sum, dtype=np.float64) / float(tail_cnt)
    z_bar_obs = z_bar_mat[ds.train_i, ds.train_j]
    z_final_obs = np.asarray(state.z_mat, dtype=np.float64)[ds.train_i, ds.train_j]

    bank_pi = np.asarray(state.pi_test_tail_sum, dtype=np.float64) / float(tail_cnt)
    bank_lpy = np.asarray(state.lse_yea_tail, dtype=np.float64) - log_tail
    bank_lpn = np.asarray(state.lse_nay_tail, dtype=np.float64) - log_tail
    bank_lpt = np.where(ds.test_y == 1, bank_lpy, bank_lpn)

    final_bank_np = np.asarray(state.zeta * prior_std[None, :], dtype=np.float64)
    fx, fb, fa = final_bank_np[:, :I], final_bank_np[:, I : I + J], final_bank_np[:, I + J :]
    m_snap = fx[:, ds.test_i] * fb[:, ds.test_j] - fa[:, ds.test_j]
    snap_pi = np.asarray(jnp.mean(jax.scipy.special.ndtr(jnp.asarray(m_snap)), axis=0), dtype=np.float64)
    snap_lpy = np.asarray(jax.scipy.special.logsumexp(jax.scipy.special.log_ndtr(jnp.asarray(m_snap)), axis=0) - log_N, dtype=np.float64)
    snap_lpn = np.asarray(jax.scipy.special.logsumexp(jax.scipy.special.log_ndtr(-jnp.asarray(m_snap)), axis=0) - log_N, dtype=np.float64)
    snap_lpt = np.where(ds.test_y == 1, snap_lpy, snap_lpn)

    return {
        "variant": "efp_ghmc",
        "N": N,
        "R": 1,
        "T": T,
        "L": l_lf,
        "n_inner": n_in,
        "gamma_mom": gamma_mom,
        "step_jitter": step_jitter,
        "adapt_sigma": bool(config.adapt_sigma),
        "use_n1_barrier": use_barrier,
        "init_mode": config.init_mode,
        "z_floor": z_floor,
        "gain_c": gain_c,
        "gain_beta": gain_beta,
        "gain_b": gain_b,
        "step_size_frozen": float(jnp.exp(state.da.log_eps_bar)),
        "acc_tail": float(np.mean(tail_accs)) if tail_accs else 0.0,
        "omega_x_med": float(np.median(np.asarray(state.omega[:I]))),
        "z_bar_min": float(np.min(z_bar_obs)),
        "n_z_bar_floored": int(np.sum(z_bar_obs < z_floor)) if z_floor > 0 else 0,
        "drift_DL": float(bregman_d_l(z_final_obs, z_bar_obs)),
        "grad_evals": int(N * T * n_in * (l_lf + 1)),
        "wall_seconds": float(wall),
        "history": history,
        "z_bar_obs": z_bar_obs,
        "log_z_bar_obs": np.log(np.maximum(z_bar_obs, 1e-300)),
        "z_final_obs": z_final_obs,
        "log_z_final_obs": np.log(np.maximum(z_final_obs, 1e-300)),
        "bank_pi_hat_test": bank_pi,
        "bank_log_pi_yea_test": bank_lpy,
        "bank_log_pi_nay_test": bank_lpn,
        "bank_log_p_true_test": bank_lpt,
        "snap_pi_hat_test": snap_pi,
        "snap_log_pi_yea_test": snap_lpy,
        "snap_log_pi_nay_test": snap_lpn,
        "snap_log_p_true_test": snap_lpt,
        "final_bank": final_bank_np,
    }
