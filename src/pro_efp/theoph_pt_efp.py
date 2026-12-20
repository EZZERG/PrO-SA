"""Adaptive-Ladder DEO-NRPT-GHMC PrO-EFP (`EFP-NRPT-GHMC` / `PT-EFP`) and matched
untempered `EFP-inf-GHMC` (`R = 1`) for the Theophylline PK & ODE log-score experiment.

Directly ports the universal `PT-EFP` algorithm from:
  - `reports/pro_efp_algorithm_specification.md` (Sec. 2–5)
  - `reports/rollcall_tuning_and_weight_schedule.md` (Sec. 1–3)
  - `src/pro_efp/rollcall/pt_efp.py` (commit `b76ea5d`)

without any problem-specific NLS defensive jump proposal `g(theta)`:
  1. Whitened prior parameterization:
        theta = mu_0 + sigma_0 * zeta,   zeta ~ N(0, I_3).
  2. Blended Gauss-Newton diagonal preconditioner in whitened coordinates:
        d_blend = 0.5 * diag(c * H_GN(0)) + 0.5 * diag(c * H_GN(zeta_MAP)),  c = lam / n,
     initializing per-rung omega_r = 1 / sqrt(1 + tau_r * d_blend), with Phase-B online
     empirical variance refinement `adapt_sigma = True` (strictly frozen at `t_adapt`).
  3. Exact-prior-split diagonal `inf-GHMC` kernel with full momentum refresh (`gamma_mom = 0.0`),
     multiplicative step-size jitter (`+/- 15%`, strictly exact detailed balance), `l_lf = 5`,
     and strict IEEE `float64` Horowitz (1991) Metropolis-Hastings accept/reject.
  4. Non-reversible Deterministic Even-Odd Parallel Tempering (`DEO-NRPT`) with exact i.i.d.
     prior regeneration at `tau_0 = 0.0`, Syed et al. (2022) monotone communication-barrier
     ladder adaptation over 5 rounds in `[t_ramp, t_adapt)`, and `n_inner` local steps per swap.
  5. Dimensionless normalized likelihood features `phi_tilde = exp(-0.5 (y - C)^2 / sigma^2) in (0, 1]`,
     floor `z_floor = 1e-4` (strictly inactive at convergence), lambda-ramp `0.2 -> 1.0` over `0.10 T`,
     Robbins-Monro dual update `z_{t+1} = (1 - gamma_t) z_t + gamma_t mu_hat_t` with
     `gamma_t = min(1, c * (t + b)^{-beta})`, and Polyak-Ruppert tail averaging over `[2T/3, T)`.
  6. Optional `N = 1` XLA `optimization_barrier` toggle (commit `e6591b1`) for direct speed auditing.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import time
from typing import Any, Dict, NamedTuple, Sequence, Tuple

import pro_efp.config  # noqa: F401
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
from scipy.optimize import minimize

from pro_efp.models import TheophModel


# ---------------------------------------------------------------------------
# Blended Gauss-Newton Preconditioner in Whitened Prior Coordinates
# ---------------------------------------------------------------------------


def build_theoph_diag_precond(model: TheophModel) -> Dict[str, Any]:
    """Compute blended Gauss-Newton diagonal curvature `d_blend` in whitened coordinates.

    For theta = mu_0 + sigma_0 * zeta (zeta ~ N(0, I_3)):
        H_GN(zeta) = (1 / sigma_obs^2) J_zeta(zeta)^T J_zeta(zeta),
        d_blend = 0.5 * diag(c * H_GN(0)) + 0.5 * diag(c * H_GN(zeta_MAP)),
    where c = lam / n and zeta_MAP minimizes 0.5 ||zeta||^2 - (lam / n) sum_i log phi_i(theta).
    """
    mu0 = model.mu_0
    sig0 = model.sigma_0
    sig0_np = np.asarray(sig0, dtype=np.float64)
    c_lam = float(model.lam) / float(model.n)

    @jax.jit
    def _neg_log_temp_and_grad(zeta_j: jnp.ndarray) -> Tuple[jnp.ndarray, jnp.ndarray]:
        th = mu0 + sig0 * zeta_j
        lp, glp = model.log_phi_and_grad(th)
        val = 0.5 * jnp.sum(zeta_j * zeta_j) - c_lam * jnp.sum(lp)
        grad = zeta_j - c_lam * (sig0 * jnp.sum(glp, axis=0))
        return val, grad

    @jax.jit
    def _gn_diag_zeta(zeta_j: jnp.ndarray) -> jnp.ndarray:
        th = mu0 + sig0 * zeta_j
        _, grad_c = model.predict_conc_and_grad(th)
        # Handle windowed mode via block_weights if ever used
        if model.mode == "pointwise":
            J_z = grad_c * sig0[None, :]  # (n, 3)
            return jnp.sum(J_z * J_z, axis=0) / model.sigma_obs_sq
        # Windowed: block-averaged Jacobian
        J_pt = grad_c * sig0[None, :]
        J_blk = model.block_weights @ J_pt
        return jnp.sum(J_blk * J_blk, axis=0) / model.sigma_obs_sq

    def _obj(z_np: np.ndarray) -> Tuple[float, np.ndarray]:
        v, g = _neg_log_temp_and_grad(jnp.asarray(z_np, dtype=jnp.float64))
        return float(v), np.asarray(g, dtype=np.float64)

    res_map = minimize(_obj, np.zeros(3, dtype=np.float64), jac=True, method="BFGS")
    zeta_map = np.asarray(res_map.x, dtype=np.float64)

    d_zero = c_lam * np.asarray(_gn_diag_zeta(jnp.zeros(3, dtype=jnp.float64)), dtype=np.float64)
    d_map = c_lam * np.asarray(_gn_diag_zeta(jnp.asarray(zeta_map, dtype=jnp.float64)), dtype=np.float64)
    d_blend = np.maximum(0.5 * d_zero + 0.5 * d_map, 0.0)
    return {
        "d_blend": d_blend,
        "d_zero": d_zero,
        "d_map": d_map,
        "zeta_map": zeta_map,
        "theta_map": np.asarray(mu0, dtype=np.float64) + sig0_np * zeta_map,
    }


# ---------------------------------------------------------------------------
# Core Exact-Prior-Split Diagonal inf-GHMC Primitives (Strict IEEE float64)
# ---------------------------------------------------------------------------


def eval_tilt_and_grad_zeta_theoph(
    zeta: jnp.ndarray,
    inv_z: jnp.ndarray,
    model: TheophModel,
    use_barrier: bool = False,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Evaluate dimensionless PrO tilt potential psi(zeta), grad_zeta psi(zeta), and phi_tilde(zeta).

    Parameters
    ----------
    zeta : (3,) whitened parameter, theta = mu_0 + sigma_0 * zeta.
    inv_z : (n,) positive tilt weights (lam_t / n) / max(z_tilde, z_floor).
    model : TheophModel instance.
    use_barrier : if True, insert `jax.lax.optimization_barrier` around matvec (commit `e6591b1`).

    Returns
    -------
    psi : scalar unscaled potential sum_i inv_z_i * phi_tilde_i(zeta)
    g_zeta : (3,) exact gradient nabla_zeta psi(zeta)
    phi_tilde : (n,) dimensionless likelihood features in (0, 1]
    """
    th = model.mu_0 + model.sigma_0 * zeta
    log_phi, grad_log_phi = model.log_phi_and_grad(th)
    log_phi_tilde = log_phi - model._log_norm_phi
    phi_tilde = jnp.exp(log_phi_tilde)
    w = inv_z * phi_tilde  # (n,)
    psi = jnp.sum(w)

    if use_barrier:
        w = jax.lax.optimization_barrier(w)
    # Guard 0 * inf = NaN when phi_tilde underflows to 0 far in the tails, while preserving
    # non-finite psi/grad detection if log_phi itself overflowed to NaN/Inf.
    finite_all = jnp.all(jnp.isfinite(log_phi_tilde)) & jnp.all(jnp.isfinite(grad_log_phi))
    safe_grad = jnp.where(jnp.isfinite(grad_log_phi), grad_log_phi, 0.0)
    g_th = w @ safe_grad  # (3,)
    g_zeta = jnp.where(finite_all, model.sigma_0 * g_th, jnp.nan)
    psi_out = jnp.where(finite_all, psi, jnp.nan)
    if use_barrier:
        g_zeta = jax.lax.optimization_barrier(g_zeta)
    return psi_out, g_zeta, phi_tilde


def eval_phi_tilde_only_zeta_theoph(
    zeta: jnp.ndarray,
    model: TheophModel,
) -> jnp.ndarray:
    """Evaluate dimensionless normalized likelihood features phi_tilde(zeta) in (0, 1]."""
    th = model.mu_0 + model.sigma_0 * zeta
    log_phi = model.log_phi(th)
    return jnp.exp(log_phi - model._log_norm_phi)


def inf_ghmc_step_theoph(
    zeta: jnp.ndarray,         # (3,)
    p: jnp.ndarray,            # (3,)
    inv_z: jnp.ndarray,        # (n,)
    tau: jnp.ndarray,          # scalar in [0, 1]
    delta: jnp.ndarray,        # scalar step size
    omega: jnp.ndarray,        # (3,) positive diagonal M^{-1/2}
    key: jax.Array,
    model: TheophModel,
    l_lf: int = 5,
    gamma_mom: float = 0.0,
    step_jitter: float = 0.15,
    use_barrier: bool = False,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Single-particle exact-prior-split diagonal `inf-GHMC` transition targeting
    q_{tau, z}(zeta) propto exp(tau * psi_z(zeta) - 0.5 * ||zeta||^2).

    Exact symplectic velocity-Verlet splitting with exact H_0 rotation
        zeta'_k = cos(omega_k * dt) * zeta_k + sin(omega_k * dt) * p_k
        p'_k    = -sin(omega_k * dt) * zeta_k + cos(omega_k * dt) * p_k
    and symmetric step-size jitter U(1 - j, 1 + j), preserving strict detailed balance
    for any positive diagonal omega_k > 0.

    Returns: (zeta_new, p_new, psi_unscaled_new, phi_tilde_new, accept_prob).
    """
    k_ref, k_jit, k_mh = jr.split(key, 3)
    xi = jr.normal(k_ref, shape=p.shape, dtype=jnp.float64)
    p0 = gamma_mom * p + math.sqrt(max(0.0, 1.0 - gamma_mom * gamma_mom)) * xi

    dt = jnp.asarray(delta, dtype=jnp.float64)
    if step_jitter > 0.0:
        jf = jr.uniform(
            k_jit,
            minval=1.0 - float(step_jitter),
            maxval=1.0 + float(step_jitter),
            dtype=jnp.float64,
        )
        dt = dt * jf

    ang = dt * omega
    cs = jnp.cos(ang)
    sn = jnp.sin(ang)

    psi0, g0, phi0 = eval_tilt_and_grad_zeta_theoph(zeta, inv_z, model, use_barrier=use_barrier)
    h0 = 0.5 * jnp.sum(zeta * zeta + p0 * p0) - tau * psi0

    z_cur = zeta
    p_cur = p0 + 0.5 * dt * (omega * (tau * g0))

    def _mid(carry, _):
        zc, pc = carry
        zc, pc = cs * zc + sn * pc, -sn * zc + cs * pc
        _, gc, _ = eval_tilt_and_grad_zeta_theoph(zc, inv_z, model, use_barrier=use_barrier)
        pc = pc + dt * (omega * (tau * gc))
        return (zc, pc), None

    if l_lf > 1:
        (z_cur, p_cur), _ = jax.lax.scan(_mid, (z_cur, p_cur), None, length=l_lf - 1)

    z_prop = cs * z_cur + sn * p_cur
    p_prop = -sn * z_cur + cs * p_cur
    psi_prop, g_prop, phi_prop = eval_tilt_and_grad_zeta_theoph(
        z_prop, inv_z, model, use_barrier=use_barrier
    )
    p_prop = p_prop + 0.5 * dt * (omega * (tau * g_prop))

    h_prop = 0.5 * jnp.sum(z_prop * z_prop + p_prop * p_prop) - tau * psi_prop
    log_a = h0 - h_prop
    valid = (
        jnp.isfinite(log_a)
        & jnp.isfinite(psi_prop)
        & jnp.all(jnp.isfinite(z_prop))
        & jnp.all(jnp.isfinite(phi_prop))
    )
    ap = jnp.where(valid, jnp.minimum(1.0, jnp.exp(jnp.minimum(0.0, log_a))), 0.0)
    acc = jr.uniform(k_mh, dtype=jnp.float64) < ap

    zeta_new = jnp.where(acc, z_prop, zeta)
    p_new = jnp.where(acc, p_prop, -p0)
    psi_new = jnp.where(acc, psi_prop, psi0)
    phi_new = jnp.where(acc, phi_prop, phi0)
    return zeta_new, p_new, psi_new, phi_new, ap


# ---------------------------------------------------------------------------
# Pure-JAX Syed et al. (2022) Communication-Barrier Ladder Adaptation & DualAvg
# ---------------------------------------------------------------------------


def adapt_ladder_syed_jnp(taus: jnp.ndarray, mean_swap_acc: jnp.ndarray) -> jnp.ndarray:
    """Pure-JAX Syed et al. (2022) monotone communication-barrier quantile ladder update."""
    R = taus.shape[0]
    rej = jnp.clip(1.0 - mean_swap_acc, 1e-4, 0.999)
    cum = jnp.concatenate([jnp.zeros((1,), dtype=jnp.float64), jnp.cumsum(rej)])
    total_lam = cum[-1]
    targets = jnp.linspace(0.0, total_lam, R, dtype=jnp.float64)
    new_taus = jnp.interp(targets, cum, taus)
    new_taus = new_taus.at[0].set(taus[0]).at[-1].set(1.0)

    def _enforce_mono(i, arr):
        return arr.at[i].set(jnp.maximum(arr[i], arr[i - 1] + 1e-6))

    new_taus = jax.lax.fori_loop(1, R - 1, _enforce_mono, new_taus)
    return jnp.where(total_lam <= 1e-8, taus, new_taus)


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
# Solver 1: Adaptive-Ladder DEO-NRPT-GHMC PrO-EFP (`EFP-NRPT-GHMC`)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TheophPTEFPConfig:
    n_cold: int = 1                     # parallel DEO-NRPT ladders N
    n_rungs: int = 6                    # temperature rungs R (tau_0=0.0 exact prior -> tau_{R-1}=1.0)
    tau_min: float = 0.0
    n_iters: int = 20_000               # outer DEO sweeps T
    l_lf: int = 5                       # exact-prior-split leapfrog steps
    n_inner: int = 1                    # local inf-GHMC transitions per swap
    gamma_mom: float = 0.0              # full momentum refresh (mandatory for ballistic DEO)
    step_jitter: float = 0.15           # +/- 15% uniform step-size jitter
    target_accept: float = 0.65         # Spec Sec. 3 target acceptance
    adapt_ladder: bool = True           # Syed et al. (2022) ladder adaptation
    n_ladder_rounds: int = 5
    adapt_sigma: bool = True            # Phase-B per-rung empirical omega_r refinement (frozen at t_adapt)
    lam_ramp_start: float = 0.20        # Spec Sec. 3: ramp 0.2 -> 1.0 over first 10%
    lam_ramp_frac: float = 0.10
    adapt_frac: float = 0.40            # Phase B ends at 0.40 T, strictly frozen thereafter
    z_floor: float = 1e-4               # Spec Sec. 3 dimensionless floor (inactive at convergence)
    gain_c: float = 2.0                 # gamma_t = min(1, c * (t + b)^{-beta})
    gain_beta: float = 1.0
    gain_b: float = 500.0
    n_z0_prior_draws: int = 64          # Spec Sec. 3: 64 prior draws for z_0
    use_n1_barrier: bool = False        # commit e6591b1 XLA barrier toggle


def make_theoph_pt_efp_single_fn(
    model: TheophModel,
    d_blend: np.ndarray,
    config: TheophPTEFPConfig,
    checkpoints: Sequence[int] = (1250, 2500, 5000, 10000, 20000),
    return_online_mu: bool = False,
    return_ensemble_windows: bool = False,
    short_window: int = 500,
    max_tail_steps: int = 8192,
):
    """Build a pure-JAX single-seed `EFP-NRPT-GHMC` runner suitable for `jax.vmap` over seeds."""
    L_lad = int(config.n_cold)
    R = int(config.n_rungs)
    assert R >= 4 and R % 2 == 0, "n_rungs must be an even integer >= 4"
    T = int(config.n_iters)
    n_in = max(1, int(config.n_inner))
    l_lf = int(config.l_lf)
    exact_prior_r0 = abs(float(config.tau_min)) < 1e-12
    use_barrier = bool(config.use_n1_barrier)
    n_obs = int(model.n)
    lam_target = float(model.lam)
    lam_start = float(config.lam_ramp_start) * lam_target
    z_floor = float(config.z_floor)
    gain_c = float(config.gain_c)
    gain_beta = float(config.gain_beta)
    gain_b = float(config.gain_b)
    target_acc = float(config.target_accept)
    gamma_mom = float(config.gamma_mom)
    step_jitter = float(config.step_jitter)
    n_z0 = int(config.n_z0_prior_draws)

    t_ramp = max(1, int(round(float(config.lam_ramp_frac) * T)))
    t_adapt = max(t_ramp + 5, int(round(float(config.adapt_frac) * T)))
    t_adapt = min(t_adapt, (2 * T) // 3)
    tail_start = (2 * T) // 3

    n_lad_rds = max(1, int(config.n_ladder_rounds))
    adapt_steps = t_adapt - t_ramp
    rd_len = max(1, adapt_steps // n_lad_rds)
    update_steps_np = np.array(
        [t_ramp + rd * rd_len for rd in range(1, n_lad_rds) if (t_ramp + rd * rd_len) < t_adapt],
        dtype=np.int64,
    )
    update_steps_j = jnp.asarray(update_steps_np, dtype=jnp.int64)
    max_sigma_rd = max(1, n_lad_rds - 2)

    u_grid = np.linspace(0.0, 1.0, R, dtype=np.float64)
    taus_init_np = float(config.tau_min) + (1.0 - float(config.tau_min)) * (
        u_grid ** (2.5 if exact_prior_r0 else 1.0)
    )
    taus_init_np[0], taus_init_np[-1] = float(config.tau_min), 1.0
    taus_init = jnp.asarray(taus_init_np, dtype=jnp.float64)

    d_j = jnp.maximum(jnp.asarray(d_blend, dtype=jnp.float64), 0.0)
    omega_init = 1.0 / jnp.sqrt(1.0 + taus_init[:, None] * d_j[None, :])

    pair_idx = jnp.arange(R - 1, dtype=jnp.int32)
    base_idx = jnp.broadcast_to(jnp.arange(R, dtype=jnp.int32)[None, :], (L_lad, R))
    lad_rows = jnp.arange(L_lad, dtype=jnp.int32)[:, None]
    ckpt_idx = jnp.asarray([int(c) - 1 for c in checkpoints if int(c) <= T], dtype=jnp.int64)
    # Per-checkpoint Polyak-Ruppert [2c/3, c) windows (and official final [2T/3, T))
    ckpts_valid = [int(c) for c in checkpoints if int(c) <= T]

    def _move_active_rung(z_1, p_1, inv_z, tau_r, delta_r, omega_r, key_r):
        if n_in == 1:
            return inf_ghmc_step_theoph(
                z_1, p_1, inv_z, tau_r, delta_r, omega_r, key_r, model,
                l_lf=l_lf, gamma_mom=gamma_mom, step_jitter=step_jitter, use_barrier=use_barrier,
            )

        def _in_body(ic, _):
            za, pa, ka, a_acc = ic
            ka, ks = jr.split(ka)
            zb, pb, psi_b, phi_b, ap_b = inf_ghmc_step_theoph(
                za, pa, inv_z, tau_r, delta_r, omega_r, ks, model,
                l_lf=l_lf, gamma_mom=gamma_mom, step_jitter=step_jitter, use_barrier=use_barrier,
            )
            return (zb, pb, ka, a_acc + ap_b), (psi_b, phi_b)

        (zn, pn, _, a_tot), (psis, phis) = jax.lax.scan(
            _in_body, (z_1, p_1, key_r, jnp.float64(0.0)), None, length=n_in
        )
        return zn, pn, psis[-1], phis[-1], a_tot / float(n_in)

    def _move_all(zeta_lr, p_lr, inv_z, taus_j, eps_r, om_mat, key_all):
        # Active rungs 1..R-1 via inf-GHMC; rung 0 only evaluates forward likelihood (no gradient!)
        if exact_prior_r0:
            phi_r0 = jax.vmap(lambda z1: eval_phi_tilde_only_zeta_theoph(z1, model))(zeta_lr[:, 0, :])
            psi_r0 = jnp.sum(inv_z[None, :] * phi_r0, axis=-1)  # (L_lad,)

            def _move_active_ladder(z_act, p_act, key_l):
                ks = jr.split(key_l, R - 1)
                return jax.vmap(_move_active_rung, in_axes=(0, 0, None, 0, 0, 0, 0))(
                    z_act, p_act, inv_z, taus_j[1:], eps_r[1:], om_mat[1:], ks
                )

            ks_l = jr.split(key_all, L_lad)
            if L_lad == 1:
                za1, pa1, psia1, phia1, acca1 = _move_active_ladder(
                    zeta_lr[0, 1:, :], p_lr[0, 1:, :], ks_l[0]
                )
                z_act_n = za1[None, :, :]
                p_act_n = pa1[None, :, :]
                psi_act_n = psia1[None, :]
                phi_act_n = phia1[None, :, :]
                acc_act_n = acca1[None, :]
            else:
                z_act_n, p_act_n, psi_act_n, phi_act_n, acc_act_n = jax.vmap(
                    _move_active_ladder, in_axes=(0, 0, 0)
                )(zeta_lr[:, 1:, :], p_lr[:, 1:, :], ks_l)

            zeta_n = jnp.concatenate([zeta_lr[:, :1, :], z_act_n], axis=1)
            p_n = jnp.concatenate([p_lr[:, :1, :], p_act_n], axis=1)
            psi_n = jnp.concatenate([psi_r0[:, None], psi_act_n], axis=1)
            phi_n = jnp.concatenate([phi_r0[:, None, :], phi_act_n], axis=1)
            acc_n = jnp.concatenate([jnp.ones((L_lad, 1), dtype=jnp.float64), acc_act_n], axis=1)
            return zeta_n, p_n, psi_n, phi_n, acc_n

        def _move_full_ladder(z_r, p_r, key_l):
            ks = jr.split(key_l, R)
            return jax.vmap(_move_active_rung, in_axes=(0, 0, None, 0, 0, 0, 0))(
                z_r, p_r, inv_z, taus_j, eps_r, om_mat, ks
            )

        ks_l = jr.split(key_all, L_lad)
        return jax.vmap(_move_full_ladder, in_axes=(0, 0, 0))(zeta_lr, p_lr, ks_l)

    class _Carry(NamedTuple):
        zeta: jnp.ndarray          # (L_lad, R, 3)
        p: jnp.ndarray             # (L_lad, R, 3)
        z_tilde: jnp.ndarray       # (n,)
        taus: jnp.ndarray          # (R,)
        omega: jnp.ndarray         # (R, 3)
        log_eps: jnp.ndarray       # (R,)
        flag: jnp.ndarray          # (L_lad, R) int32
        rt_tail: jnp.ndarray       # int64
        rd_sw_num: jnp.ndarray     # (R-1,)
        rd_sw_den: jnp.ndarray     # (R-1,)
        rd_s1: jnp.ndarray         # (R, 3)
        rd_s2: jnp.ndarray         # (R, 3)
        rd_cnt: jnp.ndarray        # float64
        rd_idx: jnp.ndarray        # int64
        tail_sw_num: jnp.ndarray   # (R-1,)
        tail_sw_den: jnp.ndarray   # (R-1,)
        tail_acc_sum: jnp.ndarray  # float64
        tail_cnt: jnp.ndarray      # int64
        curr_streak: jnp.ndarray   # (L_lad,) int64
        max_streak: jnp.ndarray    # int64
        gt100_steps: jnp.ndarray   # int64
        failed: jnp.ndarray        # bool
        diverged: jnp.ndarray      # bool
        first_fail_t: jnp.ndarray  # int64

    def run_single(root_key: jax.Array) -> Dict[str, Any]:
        k_z0, k_init, k_p, k_loop = jr.split(root_key, 4)

        # Spec Sec. 3: initialize z_0 from 64 i.i.d. prior draws (zero NLS/data tuning)
        z0_prior_states = jr.normal(k_z0, shape=(n_z0, 3), dtype=jnp.float64)
        phi0_prior = jax.vmap(lambda z1: eval_phi_tilde_only_zeta_theoph(z1, model))(z0_prior_states)
        z0_tilde = jnp.maximum(jnp.mean(phi0_prior, axis=0), z_floor)

        zeta0 = jr.normal(k_init, shape=(L_lad, R, 3), dtype=jnp.float64)
        p0 = jr.normal(k_p, shape=(L_lad, R, 3), dtype=jnp.float64)
        log_eps0 = jnp.full((R,), math.log(0.45), dtype=jnp.float64)
        flag0 = jnp.broadcast_to(
            jnp.where(jnp.arange(R) >= R // 2, jnp.int32(1), jnp.int32(0))[None, :],
            (L_lad, R),
        )

        init_carry = _Carry(
            zeta=zeta0,
            p=p0,
            z_tilde=z0_tilde,
            taus=taus_init,
            omega=omega_init,
            log_eps=log_eps0,
            flag=flag0,
            rt_tail=jnp.int64(0),
            rd_sw_num=jnp.zeros((R - 1,), dtype=jnp.float64),
            rd_sw_den=jnp.zeros((R - 1,), dtype=jnp.float64),
            rd_s1=jnp.zeros((R, 3), dtype=jnp.float64),
            rd_s2=jnp.zeros((R, 3), dtype=jnp.float64),
            rd_cnt=jnp.float64(0.0),
            rd_idx=jnp.int64(0),
            tail_sw_num=jnp.zeros((R - 1,), dtype=jnp.float64),
            tail_sw_den=jnp.zeros((R - 1,), dtype=jnp.float64),
            tail_acc_sum=jnp.float64(0.0),
            tail_cnt=jnp.int64(0),
            curr_streak=jnp.zeros((L_lad,), dtype=jnp.int64),
            max_streak=jnp.int64(0),
            gt100_steps=jnp.int64(0),
            failed=jnp.bool_(False),
            diverged=jnp.bool_(False),
            first_fail_t=jnp.int64(0),
        )

        def body(st: _Carry, t: jnp.ndarray):
            t_f = t.astype(jnp.float64)
            k_step = jr.fold_in(k_loop, t)
            k_r0, k_m, k_sw = jr.split(k_step, 3)

            frac = jnp.minimum(1.0, (t_f + 1.0) / float(t_ramp))
            lam_t = lam_start + (lam_target - lam_start) * frac
            z_safe = jnp.maximum(st.z_tilde, z_floor)
            inv_z = (lam_t / float(n_obs)) / z_safe

            zeta_in = st.zeta
            if exact_prior_r0:
                zeta_in = zeta_in.at[:, 0, :].set(jr.normal(k_r0, shape=(L_lad, 3), dtype=jnp.float64))

            eps_r = jnp.exp(st.log_eps)
            zeta_m, p_m, psi_lr, phi_lr, acc_lr = _move_all(
                zeta_in, st.p, inv_z, st.taus, eps_r, st.omega, k_m
            )
            acc_r = jnp.mean(acc_lr, axis=0)  # (R,)

            # DEO Non-Reversible Adjacent Swap
            d_tau = st.taus[1:] - st.taus[:-1]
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
            phi_n = phi_lr[lad_rows, perm]
            psi_n = psi_lr[lad_rows, perm]
            flag_n = st.flag[lad_rows, perm]

            t_next = t + jnp.int64(1)
            in_tail = t_next > tail_start
            rt_inc = jnp.sum(jnp.where(flag_n[:, R - 1] == 0, jnp.int64(1), jnp.int64(0)))
            rt_tail_n = st.rt_tail + jnp.where(in_tail, rt_inc, jnp.int64(0))
            flag_n = flag_n.at[:, 0].set(jnp.int32(0)).at[:, R - 1].set(jnp.int32(1))

            # Cold-rung Robbins-Monro dual update (reuses post-swap phi_tilde without extra eval!)
            mu_hat = jnp.mean(phi_n[:, R - 1, :], axis=0)  # (n,)
            gamma_t = jnp.minimum(1.0, gain_c / jnp.power(t_f + gain_b, gain_beta))
            z_cand = (1.0 - gamma_t) * st.z_tilde + gamma_t * mu_hat

            # Divergence check matching methods.py (||zeta_cold||_inf > 10^3 or non-finite)
            zeta_cold_n = zeta_n[:, R - 1, :]
            nonfin = ~(jnp.all(jnp.isfinite(zeta_cold_n)) & jnp.all(jnp.isfinite(z_cand)))
            max_norm = jnp.max(jnp.abs(zeta_cold_n))
            div_now = nonfin | (max_norm > 1e3)
            newly_failed = (~st.failed) & (nonfin | div_now)
            failed_n = st.failed | nonfin | div_now
            diverged_n = st.diverged | div_now
            first_fail_n = jnp.where(newly_failed, t_next, st.first_fail_t)

            z_next = jnp.where(failed_n, st.z_tilde, z_cand)
            zeta_out = jnp.where(failed_n, st.zeta, zeta_n)
            p_out = jnp.where(failed_n, st.p, p_n)

            # Per-rung step-size adaptation strictly for t < t_adapt (decay starts at t_ramp)
            eta = 0.08 / jnp.sqrt(1.0 + jnp.maximum(0.0, t_f - float(t_ramp)) / 25.0)
            le_cand = jnp.clip(st.log_eps + eta * (acc_r - target_acc), math.log(1e-4), math.log(2.5))
            le_n = jnp.where(t < t_adapt, le_cand, st.log_eps)

            # Phase-B ladder and empirical variance accumulation [t_ramp, t_adapt)
            sw_mean_pair = jnp.mean(sw_prob, axis=0)
            act_f = active.astype(jnp.float64)
            in_phase_b = (t_next > t_ramp) & (t_next <= t_adapt)
            rd_sw_num_a = st.rd_sw_num + jnp.where(in_phase_b, sw_mean_pair * act_f, 0.0)
            rd_sw_den_a = st.rd_sw_den + jnp.where(in_phase_b, act_f, 0.0)
            rd_s1_a = st.rd_s1 + jnp.where(in_phase_b, jnp.mean(zeta_out, axis=0), 0.0)
            rd_s2_a = st.rd_s2 + jnp.where(in_phase_b, jnp.mean(zeta_out * zeta_out, axis=0), 0.0)
            rd_cnt_a = st.rd_cnt + jnp.where(in_phase_b, jnp.float64(1.0), jnp.float64(0.0))

            is_upd_step = (
                jnp.any(t_next == update_steps_j)
                & jnp.bool_(config.adapt_ladder)
                & (rd_cnt_a > 0.0)
            )
            sw_rd = rd_sw_num_a / jnp.maximum(rd_sw_den_a, 1.0)
            taus_cand = adapt_ladder_syed_jnp(st.taus, sw_rd)
            taus_n = jnp.where(is_upd_step, taus_cand, st.taus)
            rd_idx_n = st.rd_idx + jnp.where(is_upd_step, jnp.int64(1), jnp.int64(0))

            m1 = rd_s1_a / jnp.maximum(rd_cnt_a, 1.0)
            m2 = rd_s2_a / jnp.maximum(rd_cnt_a, 1.0)
            var_r = jnp.maximum(m2 - m1 * m1, 1e-3)
            om_emp = jnp.sqrt(jnp.clip(0.85 * var_r + 0.15, 1e-3, 4.0))
            if exact_prior_r0:
                om_emp = om_emp.at[0, :].set(1.0)
            om_gn = 1.0 / jnp.sqrt(1.0 + taus_n[:, None] * d_j[None, :])
            do_sig = is_upd_step & jnp.bool_(config.adapt_sigma) & (rd_idx_n <= max_sigma_rd)
            do_gn = is_upd_step & (~jnp.bool_(config.adapt_sigma))
            omega_n = jnp.where(do_sig, om_emp, jnp.where(do_gn, om_gn, st.omega))

            rd_sw_num_n = jnp.where(is_upd_step, jnp.zeros_like(rd_sw_num_a), rd_sw_num_a)
            rd_sw_den_n = jnp.where(is_upd_step, jnp.zeros_like(rd_sw_den_a), rd_sw_den_a)
            rd_s1_n = jnp.where(is_upd_step, jnp.zeros_like(rd_s1_a), rd_s1_a)
            rd_s2_n = jnp.where(is_upd_step, jnp.zeros_like(rd_s2_a), rd_s2_a)
            rd_cnt_n = jnp.where(is_upd_step, jnp.float64(0.0), rd_cnt_a)

            # Tail diagnostics
            tail_sw_num_n = st.tail_sw_num + jnp.where(in_tail, sw_mean_pair * act_f, 0.0)
            tail_sw_den_n = st.tail_sw_den + jnp.where(in_tail, act_f, 0.0)
            tail_acc_sum_n = st.tail_acc_sum + jnp.where(in_tail, acc_r[R - 1], 0.0)
            tail_cnt_n = st.tail_cnt + jnp.where(in_tail, jnp.int64(1), jnp.int64(0))

            # Cold-rung stall tracking (matching methods.py)
            unchanged_cold = jnp.all(zeta_out[:, R - 1, :] == st.zeta[:, R - 1, :], axis=-1)
            curr_streak_n = jnp.where(unchanged_cold, st.curr_streak + 1, jnp.int64(0))
            max_streak_n = jnp.maximum(st.max_streak, jnp.max(curr_streak_n))
            added_gt100 = jnp.sum(
                jnp.where(
                    curr_streak_n == 101,
                    jnp.int64(101),
                    jnp.where(curr_streak_n > 101, jnp.int64(1), jnp.int64(0)),
                )
            )
            gt100_n = st.gt100_steps + added_gt100

            st_n = _Carry(
                zeta=zeta_out,
                p=p_out,
                z_tilde=z_next,
                taus=taus_n,
                omega=omega_n,
                log_eps=le_n,
                flag=flag_n,
                rt_tail=rt_tail_n,
                rd_sw_num=rd_sw_num_n,
                rd_sw_den=rd_sw_den_n,
                rd_s1=rd_s1_n,
                rd_s2=rd_s2_n,
                rd_cnt=rd_cnt_n,
                rd_idx=rd_idx_n,
                tail_sw_num=tail_sw_num_n,
                tail_sw_den=tail_sw_den_n,
                tail_acc_sum=tail_acc_sum_n,
                tail_cnt=tail_cnt_n,
                curr_streak=curr_streak_n,
                max_streak=max_streak_n,
                gt100_steps=gt100_n,
                failed=failed_n,
                diverged=diverged_n,
                first_fail_t=first_fail_n,
            )
            # Record lightweight history: z_tilde (n,), cold theta (L_lad, 3), cold psi (L_lad,)
            theta_cold = model.mu_0[None, :] + zeta_out[:, R - 1, :] * model.sigma_0[None, :]
            if return_online_mu:
                return st_n, (z_next, mu_hat, theta_cold, psi_n[:, R - 1], max_streak_n, gt100_n)
            return st_n, (z_next, theta_cold, psi_n[:, R - 1], max_streak_n, gt100_n)

        if return_online_mu:
            st_f, (z_hist, mu_hist, th_cold_hist, psi_cold_hist, max_streak_hist, gt100_hist) = jax.lax.scan(
                body, init_carry, jnp.arange(T, dtype=jnp.int64)
            )
        else:
            st_f, (z_hist, th_cold_hist, psi_cold_hist, max_streak_hist, gt100_hist) = jax.lax.scan(
                body, init_carry, jnp.arange(T, dtype=jnp.int64)
            )
            mu_hist = None

        # Compute Polyak-Ruppert tail average over [2T/3, T) AND raw z at checkpoints
        z_bar_final = jnp.mean(z_hist[tail_start:], axis=0)
        log_z_bar_final = jnp.log(jnp.maximum(z_bar_final, 1e-300)) + model._log_norm_phi
        log_z_final = jnp.log(jnp.maximum(z_hist[-1], 1e-300)) + model._log_norm_phi
        log_z_raw_ckpts = jnp.log(jnp.maximum(z_hist[ckpt_idx], 1e-300)) + model._log_norm_phi

        # Also compute running final-third PR average [2c/3, c) for each checkpoint c
        pr_list = []
        for c in ckpts_valid:
            c0 = (2 * c) // 3
            zb_c = jnp.mean(z_hist[c0:c], axis=0)
            pr_list.append(jnp.log(jnp.maximum(zb_c, 1e-300)) + model._log_norm_phi)
        log_z_pr_ckpts = jnp.stack(pr_list, axis=0) if pr_list else log_z_raw_ckpts

        # Cold-rung lag-1 potential autocorrelation in frozen tail
        psi_tail = psi_cold_hist[tail_start:]  # (T_tail, L_lad)
        psi_c = psi_tail - jnp.mean(psi_tail, axis=0, keepdims=True)
        num_ac = jnp.mean(psi_c[:-1] * psi_c[1:], axis=0)
        den_ac = jnp.maximum(jnp.mean(psi_c * psi_c, axis=0), 1e-12)
        psi_ac1_cold = jnp.mean(num_ac / den_ac)

        tail_sw = st_f.tail_sw_num / jnp.maximum(st_f.tail_sw_den, 1.0)
        n_active_rungs = (R - 1) if exact_prior_r0 else R
        grad_evals_per_iter_part = float(n_active_rungs * n_in * (l_lf + 1))
        fwd_evals_per_iter_part = float(1 if exact_prior_r0 else 0)
        # Total likelihood/gradient evaluations per outer sweep per ladder:
        # active rungs do (l_lf + 1) grad+val evals each; rung 0 does 1 forward-only eval.
        total_evals_per_iter_part = grad_evals_per_iter_part + fwd_evals_per_iter_part

        out = {
            "log_z_bar_final": log_z_bar_final,                 # (n,)
            "log_z_final": log_z_final,                         # (n,)
            "log_z_raw_ckpts": log_z_raw_ckpts,                 # (C, n)
            "log_z_pr_ckpts": log_z_pr_ckpts,                   # (C, n)
            "theta_cold_ckpts": th_cold_hist[ckpt_idx],         # (C, L_lad, 3)
            "max_streak_ckpts": max_streak_hist[ckpt_idx],      # (C,)
            "gt100_ckpts": gt100_hist[ckpt_idx],                # (C,)
            "z_bar_min": jnp.min(z_bar_final),
            "n_z_bar_floored": jnp.sum(z_bar_final < z_floor),
            "taus_frozen": st_f.taus,                           # (R,)
            "omega_frozen": st_f.omega,                         # (R, 3)
            "eps_frozen": jnp.exp(st_f.log_eps),                # (R,)
            "acc_cold_tail": st_f.tail_acc_sum / jnp.maximum(st_f.tail_cnt.astype(jnp.float64), 1.0),
            "tail_sw": tail_sw,                                 # (R-1,)
            "min_swap_tail": jnp.min(tail_sw),
            "mean_swap_tail": jnp.mean(tail_sw),
            "lambda_barrier_tail": jnp.sum(1.0 - tail_sw),
            "round_trips_tail": st_f.rt_tail,
            "psi_ac1_cold_tail": psi_ac1_cold,
            "failed": st_f.failed,
            "diverged": st_f.diverged,
            "time_to_first_failure": st_f.first_fail_t,
            "init_evals": jnp.int64(n_z0),
            "grad_evals_per_iter_part": jnp.float64(grad_evals_per_iter_part),
            "total_evals_per_iter_part": jnp.float64(total_evals_per_iter_part),
        }
        if return_online_mu and mu_hist is not None:
            log_mu_inst = jnp.log(jnp.maximum(mu_hist[ckpt_idx], 1e-300)) + model._log_norm_phi
            mu_pr_list, mu_A_list, mu_B_list, z_lag_list = [], [], [], []
            for c in ckpts_valid:
                c0 = (2 * c) // 3
                cm = max(c0 + 1, (c0 + c) // 2)
                c_prev0 = max(0, c // 2)
                c_prev1 = max(c_prev0 + 1, c0)
                mu_pr_list.append(jnp.log(jnp.maximum(jnp.mean(mu_hist[c0:c], axis=0), 1e-300)) + model._log_norm_phi)
                mu_A_list.append(jnp.log(jnp.maximum(jnp.mean(mu_hist[c0:cm], axis=0), 1e-300)) + model._log_norm_phi)
                mu_B_list.append(jnp.log(jnp.maximum(jnp.mean(mu_hist[cm:c], axis=0), 1e-300)) + model._log_norm_phi)
                z_lag_list.append(jnp.log(jnp.maximum(jnp.mean(z_hist[c_prev0:c_prev1], axis=0), 1e-300)) + model._log_norm_phi)
            out["log_mu_inst_ckpts"] = log_mu_inst
            out["log_mu_pr_ckpts"] = jnp.stack(mu_pr_list, axis=0)
            out["log_mu_pr_A_ckpts"] = jnp.stack(mu_A_list, axis=0)
            out["log_mu_pr_B_ckpts"] = jnp.stack(mu_B_list, axis=0)
            out["log_z_lag_ckpts"] = jnp.stack(z_lag_list, axis=0)
        if return_ensemble_windows:
            sw_len = min(int(short_window), T)
            tail_len = T - tail_start
            tail_stride = max(1, tail_len // max(1, int(max_tail_steps)))
            out["theta_cold_last"] = th_cold_hist[-1]                        # (L_lad, 3)
            out["theta_cold_short"] = th_cold_hist[T - sw_len :]             # (sw_len, L_lad, 3)
            out["theta_cold_tail"] = th_cold_hist[tail_start::tail_stride]   # (<=max_tail_steps, L_lad, 3)
        return out

    return run_single


# ---------------------------------------------------------------------------
# Solver 2: Matched Untempered `EFP-inf-GHMC` (R = 1, same exact-prior-split recipe)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TheophEFPGHMCConfig:
    n_particles: int = 1
    n_iters: int = 20_000
    l_lf: int = 5
    n_inner: int = 1
    gamma_mom: float = 0.0
    step_jitter: float = 0.15
    target_accept: float = 0.65
    adapt_sigma: bool = True
    post_ramp_adapt: bool = True
    lam_ramp_start: float = 0.20
    lam_ramp_frac: float = 0.10
    adapt_frac: float = 0.40
    z_floor: float = 1e-4
    gain_c: float = 2.0
    gain_beta: float = 1.0
    gain_b: float = 500.0
    n_z0_prior_draws: int = 64
    use_n1_barrier: bool = False


def make_theoph_efp_inf_ghmc_single_fn(
    model: TheophModel,
    d_blend: np.ndarray,
    config: TheophEFPGHMCConfig,
    checkpoints: Sequence[int] = (1250, 2500, 5000, 10000, 20000),
):
    """Build a pure-JAX single-seed untempered exact-prior-split `EFP-inf-GHMC` (`R = 1`) runner.

    Matches `TheophPTEFPConfig` in every respect (whitened prior, blended GN init + Phase-B
    empirical omega refinement, exact-prior-split `inf-GHMC`, full momentum refresh, jitter,
    `z_floor`, lambda-ramp, Robbins-Monro gain, Polyak-Ruppert averaging, NO bespoke jump proposal)
    EXCEPT without parallel tempering (`R = 1`).
    """
    N = int(config.n_particles)
    T = int(config.n_iters)
    n_in = max(1, int(config.n_inner))
    l_lf = int(config.l_lf)
    use_barrier = bool(config.use_n1_barrier)
    n_obs = int(model.n)
    lam_target = float(model.lam)
    lam_start = float(config.lam_ramp_start) * lam_target
    z_floor = float(config.z_floor)
    gain_c = float(config.gain_c)
    gain_beta = float(config.gain_beta)
    gain_b = float(config.gain_b)
    target_acc = float(config.target_accept)
    gamma_mom = float(config.gamma_mom)
    step_jitter = float(config.step_jitter)
    n_z0 = int(config.n_z0_prior_draws)

    t_ramp = max(1, int(round(float(config.lam_ramp_frac) * T)))
    t_adapt = max(t_ramp + 5, int(round(float(config.adapt_frac) * T)))
    t_adapt = min(t_adapt, (2 * T) // 3)
    m_upd_1 = t_ramp + int(0.40 * (t_adapt - t_ramp))
    m_upd_2 = t_ramp + int(0.70 * (t_adapt - t_ramp))
    tail_start = (2 * T) // 3

    omega0 = 1.0 / jnp.sqrt(1.0 + jnp.maximum(jnp.asarray(d_blend, dtype=jnp.float64), 0.0))
    tau1 = jnp.float64(1.0)
    ckpt_idx = jnp.asarray([int(c) - 1 for c in checkpoints if int(c) <= T], dtype=jnp.int64)
    ckpts_valid = [int(c) for c in checkpoints if int(c) <= T]

    def _move_one(z_1, p_1, inv_z, delta, omega, k1):
        if n_in == 1:
            return inf_ghmc_step_theoph(
                z_1, p_1, inv_z, tau1, delta, omega, k1, model,
                l_lf=l_lf, gamma_mom=gamma_mom, step_jitter=step_jitter, use_barrier=use_barrier,
            )

        def _in_b(ic, _):
            za, pa, ka, mu_acc, a_acc = ic
            ka, ks = jr.split(ka)
            zb, pb, psi_b, phi_b, ap_b = inf_ghmc_step_theoph(
                za, pa, inv_z, tau1, delta, omega, ks, model,
                l_lf=l_lf, gamma_mom=gamma_mom, step_jitter=step_jitter, use_barrier=use_barrier,
            )
            return (zb, pb, ka, mu_acc + phi_b, a_acc + ap_b), psi_b

        (zn, pn, _, mu_tot, a_tot), psis = jax.lax.scan(
            _in_b,
            (z_1, p_1, k1, jnp.zeros((n_obs,), dtype=jnp.float64), jnp.float64(0.0)),
            None,
            length=n_in,
        )
        return zn, pn, psis[-1], mu_tot / float(n_in), a_tot / float(n_in)

    class _Carry(NamedTuple):
        zeta: jnp.ndarray          # (N, 3)
        p: jnp.ndarray             # (N, 3)
        z_tilde: jnp.ndarray       # (n,)
        omega: jnp.ndarray         # (3,)
        da: _DualAvg
        w_cnt: jnp.ndarray
        w_mean: jnp.ndarray        # (3,)
        w_m2: jnp.ndarray          # (3,)
        tail_acc_sum: jnp.ndarray
        tail_cnt: jnp.ndarray
        curr_streak: jnp.ndarray   # (N,)
        max_streak: jnp.ndarray
        gt100_steps: jnp.ndarray
        failed: jnp.ndarray
        diverged: jnp.ndarray
        first_fail_t: jnp.ndarray

    def run_single(root_key: jax.Array) -> Dict[str, Any]:
        k_z0, k_init, k_p, k_loop = jr.split(root_key, 4)

        z0_prior_states = jr.normal(k_z0, shape=(n_z0, 3), dtype=jnp.float64)
        phi0_prior = jax.vmap(lambda z1: eval_phi_tilde_only_zeta_theoph(z1, model))(z0_prior_states)
        z0_tilde = jnp.maximum(jnp.mean(phi0_prior, axis=0), z_floor)

        zeta0 = jr.normal(k_init, shape=(N, 3), dtype=jnp.float64)
        p0 = jr.normal(k_p, shape=(N, 3), dtype=jnp.float64)
        da0 = _init_da(0.45)

        init_carry = _Carry(
            zeta=zeta0,
            p=p0,
            z_tilde=z0_tilde,
            omega=omega0,
            da=da0,
            w_cnt=jnp.float64(0.0),
            w_mean=jnp.zeros((3,), dtype=jnp.float64),
            w_m2=jnp.zeros((3,), dtype=jnp.float64),
            tail_acc_sum=jnp.float64(0.0),
            tail_cnt=jnp.int64(0),
            curr_streak=jnp.zeros((N,), dtype=jnp.int64),
            max_streak=jnp.int64(0),
            gt100_steps=jnp.int64(0),
            failed=jnp.bool_(False),
            diverged=jnp.bool_(False),
            first_fail_t=jnp.int64(0),
        )

        def body(st: _Carry, t: jnp.ndarray):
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
            frac = jnp.minimum(1.0, (t_f + 1.0) / float(t_ramp))
            lam_t = lam_start + (lam_target - lam_start) * frac
            z_safe = jnp.maximum(st.z_tilde, z_floor)
            inv_z = (lam_t / float(n_obs)) / z_safe

            ks = jr.split(jr.fold_in(k_loop, t), N)
            if N == 1:
                z1, p1, psi1, mu_hat, mean_acc = _move_one(st.zeta[0], st.p[0], inv_z, eps, st.omega, ks[0])
                zeta_n = z1[None, :]
                p_n = p1[None, :]
                psi_n = psi1[None]
            else:
                zeta_n, p_n, psi_n, mus, accs = jax.vmap(_move_one, in_axes=(0, 0, None, None, None, 0))(
                    st.zeta, st.p, inv_z, eps, st.omega, ks
                )
                mu_hat = jnp.mean(mus, axis=0)
                mean_acc = jnp.mean(accs)

            gamma_t = jnp.minimum(1.0, gain_c / jnp.power(t_f + gain_b, gain_beta))
            z_cand = (1.0 - gamma_t) * st.z_tilde + gamma_t * mu_hat

            t_next = t + jnp.int64(1)
            nonfin = ~(jnp.all(jnp.isfinite(zeta_n)) & jnp.all(jnp.isfinite(z_cand)))
            max_norm = jnp.max(jnp.abs(zeta_n))
            div_now = nonfin | (max_norm > 1e3)
            newly_failed = (~st.failed) & (nonfin | div_now)
            failed_n = st.failed | nonfin | div_now
            diverged_n = st.diverged | div_now
            first_fail_n = jnp.where(newly_failed, t_next, st.first_fail_t)

            z_next = jnp.where(failed_n, st.z_tilde, z_cand)
            zeta_out = jnp.where(failed_n, st.zeta, zeta_n)
            p_out = jnp.where(failed_n, st.p, p_n)

            # Welford omega adaptation during [t_ramp, m_upd_2] (strictly frozen before t_adapt)
            in_adapt = (t >= t_ramp) & (t < t_adapt)
            reset_w = (t == t_ramp) | (t == m_upd_1)
            w_cnt_c = jnp.where(reset_w, jnp.float64(0.0), st.w_cnt)
            w_mean_c = jnp.where(reset_w, jnp.zeros((3,), dtype=jnp.float64), st.w_mean)
            w_m2_c = jnp.where(reset_w, jnp.zeros((3,), dtype=jnp.float64), st.w_m2)

            b_mean = jnp.mean(zeta_out, axis=0)
            b_m2 = jnp.sum((zeta_out - b_mean[None, :]) ** 2, axis=0)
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

            in_tail = t_next > tail_start
            tail_acc_sum_n = st.tail_acc_sum + jnp.where(in_tail, mean_acc, 0.0)
            tail_cnt_n = st.tail_cnt + jnp.where(in_tail, jnp.int64(1), jnp.int64(0))

            unchanged = jnp.all(zeta_out == st.zeta, axis=-1)
            curr_streak_n = jnp.where(unchanged, st.curr_streak + 1, jnp.int64(0))
            max_streak_n = jnp.maximum(st.max_streak, jnp.max(curr_streak_n))
            added_gt100 = jnp.sum(
                jnp.where(
                    curr_streak_n == 101,
                    jnp.int64(101),
                    jnp.where(curr_streak_n > 101, jnp.int64(1), jnp.int64(0)),
                )
            )
            gt100_n = st.gt100_steps + added_gt100

            st_n = _Carry(
                zeta=zeta_out,
                p=p_out,
                z_tilde=z_next,
                omega=omega_n,
                da=da_next,
                w_cnt=w_cnt_n,
                w_mean=w_mean_n,
                w_m2=w_m2_n,
                tail_acc_sum=tail_acc_sum_n,
                tail_cnt=tail_cnt_n,
                curr_streak=curr_streak_n,
                max_streak=max_streak_n,
                gt100_steps=gt100_n,
                failed=failed_n,
                diverged=diverged_n,
                first_fail_t=first_fail_n,
            )
            theta_out = model.mu_0[None, :] + zeta_out * model.sigma_0[None, :]
            return st_n, (z_next, theta_out, psi_n, max_streak_n, gt100_n)

        st_f, (z_hist, th_hist, psi_hist, max_streak_hist, gt100_hist) = jax.lax.scan(
            body, init_carry, jnp.arange(T, dtype=jnp.int64)
        )

        z_bar_final = jnp.mean(z_hist[tail_start:], axis=0)
        log_z_bar_final = jnp.log(jnp.maximum(z_bar_final, 1e-300)) + model._log_norm_phi
        log_z_raw_ckpts = jnp.log(jnp.maximum(z_hist[ckpt_idx], 1e-300)) + model._log_norm_phi

        pr_list = []
        for c in ckpts_valid:
            c0 = (2 * c) // 3
            zb_c = jnp.mean(z_hist[c0:c], axis=0)
            pr_list.append(jnp.log(jnp.maximum(zb_c, 1e-300)) + model._log_norm_phi)
        log_z_pr_ckpts = jnp.stack(pr_list, axis=0) if pr_list else log_z_raw_ckpts

        psi_tail = psi_hist[tail_start:]
        psi_c = psi_tail - jnp.mean(psi_tail, axis=0, keepdims=True)
        num_ac = jnp.mean(psi_c[:-1] * psi_c[1:], axis=0)
        den_ac = jnp.maximum(jnp.mean(psi_c * psi_c, axis=0), 1e-12)
        psi_ac1 = jnp.mean(num_ac / den_ac)

        grad_evals_per_iter_part = float(n_in * (l_lf + 1))

        return {
            "log_z_bar_final": log_z_bar_final,
            "log_z_raw_ckpts": log_z_raw_ckpts,
            "log_z_pr_ckpts": log_z_pr_ckpts,
            "theta_cold_ckpts": th_hist[ckpt_idx],
            "max_streak_ckpts": max_streak_hist[ckpt_idx],
            "gt100_ckpts": gt100_hist[ckpt_idx],
            "z_bar_min": jnp.min(z_bar_final),
            "n_z_bar_floored": jnp.sum(z_bar_final < z_floor),
            "omega_frozen": st_f.omega,
            "eps_frozen": jnp.exp(st_f.da.log_eps_bar),
            "acc_cold_tail": st_f.tail_acc_sum / jnp.maximum(st_f.tail_cnt.astype(jnp.float64), 1.0),
            "psi_ac1_cold_tail": psi_ac1,
            "failed": st_f.failed,
            "diverged": st_f.diverged,
            "time_to_first_failure": st_f.first_fail_t,
            "init_evals": jnp.int64(n_z0),
            "grad_evals_per_iter_part": jnp.float64(grad_evals_per_iter_part),
            "total_evals_per_iter_part": jnp.float64(grad_evals_per_iter_part),
        }

    return run_single


def make_theoph_seed_keys_pt(cell_seed: int, run_seeds: Sequence[int]) -> jnp.ndarray:
    """Deterministic PRNG keys for Theophylline PT-EFP / inf-GHMC evaluation seeds."""
    return jnp.stack(
        [jr.PRNGKey(200_000 * int(cell_seed) + int(s)) for s in run_seeds],
        axis=0,
    )


# ---------------------------------------------------------------------------
# Score-Generalized Adaptive-Ladder DEO-NRPT-GHMC (CRPS & MMD on Theophylline)
# ---------------------------------------------------------------------------


def build_theoph_score_diag_precond(score: Any) -> Dict[str, Any]:
    """Compute blended diagonal curvature `d_blend` in whitened coordinates for CRPS/MMD scores.

    Minimizes the N=1 tempered score objective 0.5 ||zeta||^2 + lam * L(phi(c(theta(zeta))))
    and evaluates positive-clamped diagonal Hessians at zeta = 0 and zeta = zeta_MAP.
    """
    model = score.model
    mu0 = model.mu_0
    sig0 = model.sigma_0
    sig0_np = np.asarray(sig0, dtype=np.float64)
    lam_f = float(score.lam)

    def _loss_only(zeta_j: jnp.ndarray) -> jnp.ndarray:
        th = mu0 + sig0 * zeta_j
        c = score.predict_conc(th)
        return lam_f * score.loss(score.phi_from_conc(c))

    @jax.jit
    def _obj_and_grad(zeta_j: jnp.ndarray) -> Tuple[jnp.ndarray, jnp.ndarray]:
        def _f(z):
            return 0.5 * jnp.sum(z * z) + _loss_only(z)
        return jax.value_and_grad(_f)(zeta_j)

    @jax.jit
    def _hess_diag(zeta_j: jnp.ndarray) -> jnp.ndarray:
        H = jax.hessian(_loss_only)(zeta_j)
        return jnp.maximum(jnp.diag(H), 0.0)

    def _obj_np(z_np: np.ndarray) -> Tuple[float, np.ndarray]:
        v, g = _obj_and_grad(jnp.asarray(z_np, dtype=jnp.float64))
        return float(v), np.asarray(g, dtype=np.float64)

    res_map = minimize(_obj_np, np.zeros(3, dtype=np.float64), jac=True, method="BFGS")
    zeta_map = np.asarray(res_map.x, dtype=np.float64)

    d_zero = np.asarray(_hess_diag(jnp.zeros(3, dtype=jnp.float64)), dtype=np.float64)
    d_map = np.asarray(_hess_diag(jnp.asarray(zeta_map, dtype=jnp.float64)), dtype=np.float64)
    d_blend = np.maximum(0.5 * d_zero + 0.5 * d_map, 0.0)
    return {
        "d_blend": d_blend,
        "d_zero": d_zero,
        "d_map": d_map,
        "zeta_map": zeta_map,
        "theta_map": np.asarray(mu0, dtype=np.float64) + sig0_np * zeta_map,
    }


def eval_tilt_and_grad_zeta_theoph_score(
    zeta: jnp.ndarray,
    eta: jnp.ndarray,
    score: Any,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Evaluate score tilt potential psi(zeta) = <eta, phi(c)>, grad_zeta psi, and conc c."""
    model = score.model
    th = model.mu_0 + model.sigma_0 * zeta
    c, grad_c = score.predict_conc_and_grad(th)
    psi, dc = score.tilt_potential_and_dc_from_conc_eta(c, eta)
    finite_all = (
        jnp.isfinite(psi)
        & jnp.all(jnp.isfinite(c))
        & jnp.all(jnp.isfinite(dc))
        & jnp.all(jnp.isfinite(grad_c))
    )
    safe_dc = jnp.where(jnp.isfinite(dc), dc, 0.0)
    safe_gc = jnp.where(jnp.isfinite(grad_c), grad_c, 0.0)
    g_th = jnp.einsum("i,id->d", safe_dc, safe_gc)
    g_zeta = jnp.where(finite_all, model.sigma_0 * g_th, jnp.nan)
    psi_out = jnp.where(finite_all, psi, jnp.nan)
    return psi_out, g_zeta, c


def eval_grad_only_zeta_theoph_score(
    zeta: jnp.ndarray,
    eta: jnp.ndarray,
    score: Any,
) -> jnp.ndarray:
    """Evaluate grad_zeta psi(zeta) without scalar potential (skips ndtr on mid-leapfrog steps)."""
    model = score.model
    th = model.mu_0 + model.sigma_0 * zeta
    c, grad_c = score.predict_conc_and_grad(th)
    dc = score.tilt_dc_only_from_conc_eta(c, eta)
    finite_all = (
        jnp.all(jnp.isfinite(c))
        & jnp.all(jnp.isfinite(dc))
        & jnp.all(jnp.isfinite(grad_c))
    )
    safe_dc = jnp.where(jnp.isfinite(dc), dc, 0.0)
    safe_gc = jnp.where(jnp.isfinite(grad_c), grad_c, 0.0)
    g_th = jnp.einsum("i,id->d", safe_dc, safe_gc)
    return jnp.where(finite_all, model.sigma_0 * g_th, jnp.nan)


def inf_ghmc_step_theoph_score(
    zeta: jnp.ndarray,
    p: jnp.ndarray,
    eta: jnp.ndarray,
    tau: jnp.ndarray,
    delta: jnp.ndarray,
    omega: jnp.ndarray,
    key: jax.Array,
    score: Any,
    l_lf: int = 5,
    gamma_mom: float = 0.0,
    step_jitter: float = 0.15,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Exact-prior-split diagonal `inf-GHMC` transition for linear-space score tilts (CRPS/MMD)."""
    k_ref, k_jit, k_mh = jr.split(key, 3)
    xi = jr.normal(k_ref, shape=p.shape, dtype=jnp.float64)
    p0 = gamma_mom * p + math.sqrt(max(0.0, 1.0 - gamma_mom * gamma_mom)) * xi

    dt = jnp.asarray(delta, dtype=jnp.float64)
    if step_jitter > 0.0:
        jf = jr.uniform(
            k_jit,
            minval=1.0 - float(step_jitter),
            maxval=1.0 + float(step_jitter),
            dtype=jnp.float64,
        )
        dt = dt * jf

    ang = dt * omega
    cs = jnp.cos(ang)
    sn = jnp.sin(ang)

    psi0, g0, c0 = eval_tilt_and_grad_zeta_theoph_score(zeta, eta, score)
    h0 = 0.5 * jnp.sum(zeta * zeta + p0 * p0) - tau * psi0

    z_cur = zeta
    p_cur = p0 + 0.5 * dt * (omega * (tau * g0))

    def _mid(carry, _):
        zc, pc = carry
        zc, pc = cs * zc + sn * pc, -sn * zc + cs * pc
        gc = eval_grad_only_zeta_theoph_score(zc, eta, score)
        pc = pc + dt * (omega * (tau * gc))
        return (zc, pc), None

    if l_lf > 1:
        (z_cur, p_cur), _ = jax.lax.scan(_mid, (z_cur, p_cur), None, length=l_lf - 1)

    z_prop = cs * z_cur + sn * p_cur
    p_prop = -sn * z_cur + cs * p_cur
    psi_prop, g_prop, c_prop = eval_tilt_and_grad_zeta_theoph_score(z_prop, eta, score)
    p_prop = p_prop + 0.5 * dt * (omega * (tau * g_prop))

    h_prop = 0.5 * jnp.sum(z_prop * z_prop + p_prop * p_prop) - tau * psi_prop
    log_a = h0 - h_prop
    valid = (
        jnp.isfinite(log_a)
        & jnp.isfinite(psi_prop)
        & jnp.all(jnp.isfinite(z_prop))
        & jnp.all(jnp.isfinite(c_prop))
    )
    ap = jnp.where(valid, jnp.minimum(1.0, jnp.exp(jnp.minimum(0.0, log_a))), 0.0)
    acc = jr.uniform(k_mh, dtype=jnp.float64) < ap

    zeta_new = jnp.where(acc, z_prop, zeta)
    p_new = jnp.where(acc, p_prop, -p0)
    psi_new = jnp.where(acc, psi_prop, psi0)
    c_new = jnp.where(acc, c_prop, c0)
    return zeta_new, p_new, psi_new, c_new, ap


def make_theoph_score_pt_efp_single_fn(
    score: Any,
    d_blend: np.ndarray,
    config: TheophPTEFPConfig,
    return_ensemble_windows: bool = False,
    short_window: int = 500,
    max_tail_steps: int = 4096,
):
    """Build a pure-JAX single-seed `NRPT-GHMC` runner for CRPS / MMD scores (O(1) z memory).

    Accumulates Polyak-Ruppert `z_bar` over `[2T/3, T)` directly in the scan carry to avoid
    allocating `(T, n, m)` history buffers, while matching `make_theoph_pt_efp_single_fn`
    in blind prior regeneration (`tau_0=0`), Syed ladder adaptation, Phase-B `omega` refinement,
    and harmonic gain schedule `gamma_t = min(1, gain_c / (t + gain_b)^gain_beta)`.
    """
    model = score.model
    L_lad = int(config.n_cold)
    R = int(config.n_rungs)
    assert R >= 4 and R % 2 == 0, "n_rungs must be an even integer >= 4"
    T = int(config.n_iters)
    n_in = max(1, int(config.n_inner))
    l_lf = int(config.l_lf)
    exact_prior_r0 = abs(float(config.tau_min)) < 1e-12
    lam_ramp_start = float(config.lam_ramp_start)
    gain_c = float(config.gain_c)
    gain_beta = float(config.gain_beta)
    gain_b = float(config.gain_b)
    target_acc = float(config.target_accept)
    gamma_mom = float(config.gamma_mom)
    step_jitter = float(config.step_jitter)
    n_z0 = int(config.n_z0_prior_draws)

    t_ramp = max(1, int(round(float(config.lam_ramp_frac) * T)))
    t_adapt = max(t_ramp + 5, int(round(float(config.adapt_frac) * T)))
    t_adapt = min(t_adapt, (2 * T) // 3)
    tail_start = (2 * T) // 3

    n_lad_rds = max(1, int(config.n_ladder_rounds))
    adapt_steps = t_adapt - t_ramp
    rd_len = max(1, adapt_steps // n_lad_rds)
    update_steps_np = np.array(
        [t_ramp + rd * rd_len for rd in range(1, n_lad_rds) if (t_ramp + rd * rd_len) < t_adapt],
        dtype=np.int64,
    )
    update_steps_j = jnp.asarray(update_steps_np, dtype=jnp.int64)
    max_sigma_rd = max(1, n_lad_rds - 2)

    u_grid = np.linspace(0.0, 1.0, R, dtype=np.float64)
    taus_init_np = float(config.tau_min) + (1.0 - float(config.tau_min)) * (
        u_grid ** (2.5 if exact_prior_r0 else 1.0)
    )
    taus_init_np[0], taus_init_np[-1] = float(config.tau_min), 1.0
    taus_init = jnp.asarray(taus_init_np, dtype=jnp.float64)

    d_j = jnp.maximum(jnp.asarray(d_blend, dtype=jnp.float64), 0.0)
    omega_init = 1.0 / jnp.sqrt(1.0 + taus_init[:, None] * d_j[None, :])

    pair_idx = jnp.arange(R - 1, dtype=jnp.int32)
    base_idx = jnp.broadcast_to(jnp.arange(R, dtype=jnp.int32)[None, :], (L_lad, R))
    lad_rows = jnp.arange(L_lad, dtype=jnp.int32)[:, None]

    def _move_active_rung(z_1, p_1, eta, tau_r, delta_r, omega_r, key_r):
        if n_in == 1:
            return inf_ghmc_step_theoph_score(
                z_1, p_1, eta, tau_r, delta_r, omega_r, key_r, score,
                l_lf=l_lf, gamma_mom=gamma_mom, step_jitter=step_jitter,
            )

        def _in_body(ic, _):
            za, pa, ka, a_acc = ic
            ka, ks = jr.split(ka)
            zb, pb, psi_b, c_b, ap_b = inf_ghmc_step_theoph_score(
                za, pa, eta, tau_r, delta_r, omega_r, ks, score,
                l_lf=l_lf, gamma_mom=gamma_mom, step_jitter=step_jitter,
            )
            return (zb, pb, ka, a_acc + ap_b), (psi_b, c_b)

        (zn, pn, _, a_tot), (psis, cs) = jax.lax.scan(
            _in_body, (z_1, p_1, key_r, jnp.float64(0.0)), None, length=n_in
        )
        return zn, pn, psis[-1], cs[-1], a_tot / float(n_in)

    def _move_all(zeta_lr, p_lr, eta, taus_j, eps_r, om_mat, key_all):
        if exact_prior_r0:
            def _eval_r0(z1):
                c1 = score.predict_conc(model.mu_0 + model.sigma_0 * z1)
                psi1 = score.tilt_potential_from_conc_eta(c1, eta)
                return psi1, c1

            psi_r0, c_r0 = jax.vmap(_eval_r0)(zeta_lr[:, 0, :])

            def _move_active_ladder(z_act, p_act, key_l):
                ks = jr.split(key_l, R - 1)
                return jax.vmap(_move_active_rung, in_axes=(0, 0, None, 0, 0, 0, 0))(
                    z_act, p_act, eta, taus_j[1:], eps_r[1:], om_mat[1:], ks
                )

            ks_l = jr.split(key_all, L_lad)
            if L_lad == 1:
                za1, pa1, psia1, ca1, acca1 = _move_active_ladder(
                    zeta_lr[0, 1:, :], p_lr[0, 1:, :], ks_l[0]
                )
                z_act_n = za1[None, :, :]
                p_act_n = pa1[None, :, :]
                psi_act_n = psia1[None, :]
                c_act_n = ca1[None, :, :]
                acc_act_n = acca1[None, :]
            else:
                z_act_n, p_act_n, psi_act_n, c_act_n, acc_act_n = jax.vmap(
                    _move_active_ladder, in_axes=(0, 0, 0)
                )(zeta_lr[:, 1:, :], p_lr[:, 1:, :], ks_l)

            zeta_n = jnp.concatenate([zeta_lr[:, :1, :], z_act_n], axis=1)
            p_n = jnp.concatenate([p_lr[:, :1, :], p_act_n], axis=1)
            psi_n = jnp.concatenate([psi_r0[:, None], psi_act_n], axis=1)
            c_n = jnp.concatenate([c_r0[:, None, :], c_act_n], axis=1)
            acc_n = jnp.concatenate([jnp.ones((L_lad, 1), dtype=jnp.float64), acc_act_n], axis=1)
            return zeta_n, p_n, psi_n, c_n, acc_n

        def _move_full_ladder(z_r, p_r, key_l):
            ks = jr.split(key_l, R)
            return jax.vmap(_move_active_rung, in_axes=(0, 0, None, 0, 0, 0, 0))(
                z_r, p_r, eta, taus_j, eps_r, om_mat, ks
            )

        ks_l = jr.split(key_all, L_lad)
        return jax.vmap(_move_full_ladder, in_axes=(0, 0, 0))(zeta_lr, p_lr, ks_l)

    class _ScoreCarry(NamedTuple):
        zeta: jnp.ndarray           # (L_lad, R, 3)
        p: jnp.ndarray              # (L_lad, R, 3)
        z_cur: jnp.ndarray          # score.z_shape
        z_tail_sum: jnp.ndarray     # score.z_shape
        z_tail_cnt: jnp.ndarray     # int64
        taus: jnp.ndarray           # (R,)
        omega: jnp.ndarray          # (R, 3)
        log_eps: jnp.ndarray        # (R,)
        flag: jnp.ndarray           # (L_lad, R)
        rt_tail: jnp.ndarray        # int64
        rd_sw_num: jnp.ndarray      # (R-1,)
        rd_sw_den: jnp.ndarray      # (R-1,)
        rd_s1: jnp.ndarray          # (R, 3)
        rd_s2: jnp.ndarray          # (R, 3)
        rd_cnt: jnp.ndarray         # float64
        rd_idx: jnp.ndarray         # int64
        tail_sw_num: jnp.ndarray    # (R-1,)
        tail_sw_den: jnp.ndarray    # (R-1,)
        tail_acc_sum: jnp.ndarray   # float64
        tail_cnt: jnp.ndarray       # int64
        failed: jnp.ndarray         # bool
        diverged: jnp.ndarray       # bool
        first_fail_t: jnp.ndarray   # int64

    def run_single(root_key: jax.Array) -> Dict[str, Any]:
        k_z0, k_init, k_p, k_loop = jr.split(root_key, 4)

        z0_states = jr.normal(k_z0, shape=(n_z0, 3), dtype=jnp.float64)
        c0_bank = jax.vmap(lambda z1: score.predict_conc(model.mu_0 + model.sigma_0 * z1))(z0_states)
        z0_init = score.bank_mu_hat_from_conc(c0_bank)

        zeta0 = jr.normal(k_init, shape=(L_lad, R, 3), dtype=jnp.float64)
        p0 = jr.normal(k_p, shape=(L_lad, R, 3), dtype=jnp.float64)
        flag0 = jnp.broadcast_to(
            jnp.where(jnp.arange(R) >= R // 2, jnp.int32(1), jnp.int32(0))[None, :],
            (L_lad, R),
        )
        log_eps0 = jnp.full((R,), math.log(0.45), dtype=jnp.float64)

        init_carry = _ScoreCarry(
            zeta=zeta0,
            p=p0,
            z_cur=z0_init,
            z_tail_sum=jnp.zeros_like(z0_init),
            z_tail_cnt=jnp.int64(0),
            taus=taus_init,
            omega=omega_init,
            log_eps=log_eps0,
            flag=flag0,
            rt_tail=jnp.int64(0),
            rd_sw_num=jnp.zeros((R - 1,), dtype=jnp.float64),
            rd_sw_den=jnp.zeros((R - 1,), dtype=jnp.float64),
            rd_s1=jnp.zeros((R, 3), dtype=jnp.float64),
            rd_s2=jnp.zeros((R, 3), dtype=jnp.float64),
            rd_cnt=jnp.float64(0.0),
            rd_idx=jnp.int64(0),
            tail_sw_num=jnp.zeros((R - 1,), dtype=jnp.float64),
            tail_sw_den=jnp.zeros((R - 1,), dtype=jnp.float64),
            tail_acc_sum=jnp.float64(0.0),
            tail_cnt=jnp.int64(0),
            failed=jnp.bool_(False),
            diverged=jnp.bool_(False),
            first_fail_t=jnp.int64(0),
        )

        def body(st: _ScoreCarry, t: jnp.ndarray):
            t_f = t.astype(jnp.float64)
            k_step = jr.fold_in(k_loop, t)
            k_r0, k_m, k_sw = jr.split(k_step, 3)

            frac = jnp.minimum(1.0, (t_f + 1.0) / float(t_ramp))
            lam_mult = lam_ramp_start + (1.0 - lam_ramp_start) * frac
            eta_t = lam_mult * score.eta_from_z(st.z_cur)

            zeta_in = st.zeta
            if exact_prior_r0:
                zeta_in = zeta_in.at[:, 0, :].set(jr.normal(k_r0, shape=(L_lad, 3), dtype=jnp.float64))

            eps_r = jnp.exp(st.log_eps)
            zeta_m, p_m, psi_lr, c_lr, acc_lr = _move_all(
                zeta_in, st.p, eta_t, st.taus, eps_r, st.omega, k_m
            )
            acc_r = jnp.mean(acc_lr, axis=0)

            d_tau = st.taus[1:] - st.taus[:-1]
            log_sw = d_tau[None, :] * (psi_lr[:, :-1] - psi_lr[:, 1:])
            sw_prob = jnp.where(jnp.isfinite(log_sw), jnp.exp(jnp.minimum(0.0, log_sw)), 0.0)
            parity = (t % 2).astype(jnp.int32)
            active = (pair_idx % 2) == parity
            do_swap = (
                jr.uniform(k_sw, shape=(L_lad, R - 1), dtype=jnp.float64) < sw_prob
            ) & active[None, :]
            left_sw = jnp.pad(do_swap, ((0, 0), (0, 1)), constant_values=False)
            right_sw = jnp.pad(do_swap, ((0, 0), (1, 0)), constant_values=False)
            perm = jnp.where(left_sw, base_idx + 1, jnp.where(right_sw, base_idx - 1, base_idx))

            zeta_n = zeta_m[lad_rows, perm]
            p_n = p_m[lad_rows, perm]
            c_n = c_lr[lad_rows, perm]
            psi_n = psi_lr[lad_rows, perm]
            flag_n = st.flag[lad_rows, perm]

            t_next = t + jnp.int64(1)
            in_tail = t_next > tail_start
            rt_inc = jnp.sum(jnp.where(flag_n[:, R - 1] == 0, jnp.int64(1), jnp.int64(0)))
            rt_tail_n = st.rt_tail + jnp.where(in_tail, rt_inc, jnp.int64(0))
            flag_n = flag_n.at[:, 0].set(jnp.int32(0)).at[:, R - 1].set(jnp.int32(1))

            mu_hat = score.bank_mu_hat_from_conc(c_n[:, R - 1, :])
            gamma_t = jnp.minimum(1.0, gain_c / jnp.power(t_f + gain_b, gain_beta))
            z_cand = (1.0 - gamma_t) * st.z_cur + gamma_t * mu_hat

            zeta_cold_n = zeta_n[:, R - 1, :]
            nonfin = ~(jnp.all(jnp.isfinite(zeta_cold_n)) & jnp.all(jnp.isfinite(z_cand)))
            max_norm = jnp.max(jnp.abs(zeta_cold_n))
            div_now = nonfin | (max_norm > 1e3)
            newly_failed = (~st.failed) & (nonfin | div_now)
            failed_n = st.failed | nonfin | div_now
            diverged_n = st.diverged | div_now
            first_fail_n = jnp.where(newly_failed, t_next, st.first_fail_t)

            z_next = jnp.where(failed_n, st.z_cur, z_cand)
            zeta_out = jnp.where(failed_n, st.zeta, zeta_n)
            p_out = jnp.where(failed_n, st.p, p_n)

            z_tail_sum_n = st.z_tail_sum + jnp.where(in_tail, z_next, 0.0)
            z_tail_cnt_n = st.z_tail_cnt + jnp.where(in_tail, jnp.int64(1), jnp.int64(0))

            eta_da = 0.08 / jnp.sqrt(1.0 + jnp.maximum(0.0, t_f - float(t_ramp)) / 25.0)
            le_cand = jnp.clip(st.log_eps + eta_da * (acc_r - target_acc), math.log(1e-4), math.log(2.5))
            le_n = jnp.where(t < t_adapt, le_cand, st.log_eps)

            sw_mean_pair = jnp.mean(sw_prob, axis=0)
            act_f = active.astype(jnp.float64)
            in_phase_b = (t_next > t_ramp) & (t_next <= t_adapt)
            rd_sw_num_a = st.rd_sw_num + jnp.where(in_phase_b, sw_mean_pair * act_f, 0.0)
            rd_sw_den_a = st.rd_sw_den + jnp.where(in_phase_b, act_f, 0.0)
            rd_s1_a = st.rd_s1 + jnp.where(in_phase_b, jnp.mean(zeta_out, axis=0), 0.0)
            rd_s2_a = st.rd_s2 + jnp.where(in_phase_b, jnp.mean(zeta_out * zeta_out, axis=0), 0.0)
            rd_cnt_a = st.rd_cnt + jnp.where(in_phase_b, jnp.float64(1.0), jnp.float64(0.0))

            is_upd_step = (
                jnp.any(t_next == update_steps_j)
                & jnp.bool_(config.adapt_ladder)
                & (rd_cnt_a > 0.0)
            )
            sw_rd = rd_sw_num_a / jnp.maximum(rd_sw_den_a, 1.0)
            taus_cand = adapt_ladder_syed_jnp(st.taus, sw_rd)
            taus_n = jnp.where(is_upd_step, taus_cand, st.taus)
            rd_idx_n = st.rd_idx + jnp.where(is_upd_step, jnp.int64(1), jnp.int64(0))

            m1 = rd_s1_a / jnp.maximum(rd_cnt_a, 1.0)
            m2 = rd_s2_a / jnp.maximum(rd_cnt_a, 1.0)
            var_r = jnp.maximum(m2 - m1 * m1, 1e-3)
            om_emp = jnp.sqrt(jnp.clip(0.85 * var_r + 0.15, 1e-3, 4.0))
            if exact_prior_r0:
                om_emp = om_emp.at[0, :].set(1.0)
            om_gn = 1.0 / jnp.sqrt(1.0 + taus_n[:, None] * d_j[None, :])
            do_sig = is_upd_step & jnp.bool_(config.adapt_sigma) & (rd_idx_n <= max_sigma_rd)
            do_gn = is_upd_step & (~jnp.bool_(config.adapt_sigma))
            omega_n = jnp.where(do_sig, om_emp, jnp.where(do_gn, om_gn, st.omega))

            rd_sw_num_n = jnp.where(is_upd_step, jnp.zeros_like(rd_sw_num_a), rd_sw_num_a)
            rd_sw_den_n = jnp.where(is_upd_step, jnp.zeros_like(rd_sw_den_a), rd_sw_den_a)
            rd_s1_n = jnp.where(is_upd_step, jnp.zeros_like(rd_s1_a), rd_s1_a)
            rd_s2_n = jnp.where(is_upd_step, jnp.zeros_like(rd_s2_a), rd_s2_a)
            rd_cnt_n = jnp.where(is_upd_step, jnp.float64(0.0), rd_cnt_a)

            tail_sw_num_n = st.tail_sw_num + jnp.where(in_tail, sw_mean_pair * act_f, 0.0)
            tail_sw_den_n = st.tail_sw_den + jnp.where(in_tail, act_f, 0.0)
            tail_acc_sum_n = st.tail_acc_sum + jnp.where(in_tail, acc_r[R - 1], 0.0)
            tail_cnt_n = st.tail_cnt + jnp.where(in_tail, jnp.int64(1), jnp.int64(0))

            st_n = _ScoreCarry(
                zeta=zeta_out,
                p=p_out,
                z_cur=z_next,
                z_tail_sum=z_tail_sum_n,
                z_tail_cnt=z_tail_cnt_n,
                taus=taus_n,
                omega=omega_n,
                log_eps=le_n,
                flag=flag_n,
                rt_tail=rt_tail_n,
                rd_sw_num=rd_sw_num_n,
                rd_sw_den=rd_sw_den_n,
                rd_s1=rd_s1_n,
                rd_s2=rd_s2_n,
                rd_cnt=rd_cnt_n,
                rd_idx=rd_idx_n,
                tail_sw_num=tail_sw_num_n,
                tail_sw_den=tail_sw_den_n,
                tail_acc_sum=tail_acc_sum_n,
                tail_cnt=tail_cnt_n,
                failed=failed_n,
                diverged=diverged_n,
                first_fail_t=first_fail_n,
            )
            theta_cold = model.mu_0[None, :] + zeta_out[:, R - 1, :] * model.sigma_0[None, :]
            if return_ensemble_windows:
                return st_n, (theta_cold, psi_n[:, R - 1])
            return st_n, psi_n[:, R - 1]

        if return_ensemble_windows:
            st_f, (th_cold_hist, psi_cold_hist) = jax.lax.scan(
                body, init_carry, jnp.arange(T, dtype=jnp.int64)
            )
        else:
            st_f, psi_cold_hist = jax.lax.scan(
                body, init_carry, jnp.arange(T, dtype=jnp.int64)
            )
            th_cold_hist = None

        z_bar_final = st_f.z_tail_sum / jnp.maximum(st_f.z_tail_cnt.astype(jnp.float64), 1.0)
        z_final = st_f.z_cur

        psi_tail = psi_cold_hist[tail_start:]
        psi_c = psi_tail - jnp.mean(psi_tail, axis=0, keepdims=True)
        num_ac = jnp.mean(psi_c[:-1] * psi_c[1:], axis=0)
        den_ac = jnp.maximum(jnp.mean(psi_c * psi_c, axis=0), 1e-12)
        psi_ac1_cold = jnp.mean(num_ac / den_ac)

        tail_sw = st_f.tail_sw_num / jnp.maximum(st_f.tail_sw_den, 1.0)
        n_active_rungs = (R - 1) if exact_prior_r0 else R
        grad_evals_per_iter_part = float(n_active_rungs * n_in * (l_lf + 1))
        total_evals_per_iter_part = grad_evals_per_iter_part + float(1 if exact_prior_r0 else 0)

        out = {
            "z_bar_final": z_bar_final,
            "z_final": z_final,
            "taus_frozen": st_f.taus,
            "omega_frozen": st_f.omega,
            "eps_frozen": jnp.exp(st_f.log_eps),
            "acc_cold_tail": st_f.tail_acc_sum / jnp.maximum(st_f.tail_cnt.astype(jnp.float64), 1.0),
            "tail_sw": tail_sw,
            "min_swap_tail": jnp.min(tail_sw),
            "mean_swap_tail": jnp.mean(tail_sw),
            "lambda_barrier_tail": jnp.sum(1.0 - tail_sw),
            "round_trips_tail": st_f.rt_tail,
            "psi_ac1_cold_tail": psi_ac1_cold,
            "failed": st_f.failed,
            "diverged": st_f.diverged,
            "time_to_first_failure": st_f.first_fail_t,
            "init_evals": jnp.int64(n_z0),
            "grad_evals_per_iter_part": jnp.float64(grad_evals_per_iter_part),
            "total_evals_per_iter_part": jnp.float64(total_evals_per_iter_part),
        }
        if return_ensemble_windows and th_cold_hist is not None:
            sw_len = min(int(short_window), T)
            tail_len = T - tail_start
            tail_stride = max(1, tail_len // max(1, int(max_tail_steps)))
            out["theta_cold_last"] = th_cold_hist[-1]
            out["theta_cold_short"] = th_cold_hist[T - sw_len :]
            out["theta_cold_tail"] = th_cold_hist[tail_start::tail_stride]
        return out

    return run_single
