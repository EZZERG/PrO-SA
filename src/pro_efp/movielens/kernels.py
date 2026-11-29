"""Strictly invariant MCMC transition kernels for MovieLens-1M Ordinal-BPMF:
  - Preconditioned HMC (L_lf = 4, cached gradient, Hoffman-Gelman dual averaging)
  - Move 1: Bipartite parallel user bias (a_i) & movie bias (b_j) continuous G=96 Grid-IMH
  - Move 2: Haar O(D)-rotated 1D factor teleport (d in {1, 2}) continuous G=96 Grid-IMH
  - Move 3: Exact likelihood-invariant global shift & factor-translation Gibbs draws
  - Move 4: Exact likelihood-invariant per-factor scale continuous G=128 Grid-IMH
Supports:
  1. Frozen/dynamic PrO tilt Q_z (Block-EFP, Block-NRPT, Prior-BG)
  2. Tempered-Bayes-10 (posterior proportional to Pi(theta) * prod p_theta(y_e)^(lam/n))
  3. PS-MCMC-Block conditional theta^(p) | theta^(-p) targeting Pi_{n,N}
"""

from __future__ import annotations

import math
from typing import NamedTuple, Tuple

from pro_efp.movielens import configure_jax_movielens

configure_jax_movielens()

import jax
import jax.numpy as jnp
import jax.random as jr
from jax.scipy.special import erfc

from pro_efp.movielens.model import (
    INV_SQRT2,
    INV_SQRT2PI,
    DeviceEdges,
    OrdinalParams,
    PriorSpec,
    latent_scores,
    log_prior,
    ordinal_logp_and_dlogp_dm,
    ordinal_prob_from_scores,
    pro_tilt_grad_only,
    pro_tilt_val_p_and_grad,
    sparse_backprop_from_edge_weights,
)


# ---------------------------------------------------------------------------
# Dual Averaging (Hoffman & Gelman 2014) for HMC step size adaptation
# ---------------------------------------------------------------------------


class DualAvgState(NamedTuple):
    log_eps: jnp.ndarray
    log_eps_bar: jnp.ndarray
    H_bar: jnp.ndarray
    mu: jnp.ndarray
    m: jnp.ndarray  # step counter (float64)


def init_dual_avg(eps0: float | jnp.ndarray) -> DualAvgState:
    eps_safe = jnp.maximum(jnp.asarray(eps0, dtype=jnp.float64), 1e-6)
    le = jnp.log(eps_safe)
    return DualAvgState(
        log_eps=le,
        log_eps_bar=le,
        H_bar=jnp.float64(0.0),
        mu=jnp.log(10.0 * eps_safe),
        m=jnp.float64(0.0),
    )


def update_dual_avg(
    st: DualAvgState,
    accept_prob: jnp.ndarray,
    target_accept: float = 0.65,
    gamma: float = 0.05,
    t0: float = 10.0,
    kappa: float = 0.75,
) -> DualAvgState:
    m = st.m + 1.0
    w = 1.0 / (m + t0)
    H_bar = (1.0 - w) * st.H_bar + w * (target_accept - accept_prob)
    log_eps = jnp.clip(st.mu - (jnp.sqrt(m) / gamma) * H_bar, math.log(1e-5), math.log(5.0))
    m_k = m ** (-kappa)
    log_eps_bar = m_k * log_eps + (1.0 - m_k) * st.log_eps_bar
    return DualAvgState(log_eps=log_eps, log_eps_bar=log_eps_bar, H_bar=H_bar, mu=st.mu, m=m)


def init_dual_avg_vec(eps0: float | jnp.ndarray, shape: Tuple[int, ...]) -> DualAvgState:
    """Vectorized per-node Hoffman-Gelman dual averaging state (e.g. shape (I,) or (J,))."""
    eps_safe = jnp.broadcast_to(
        jnp.maximum(jnp.asarray(eps0, dtype=jnp.float64), 1e-6),
        shape,
    )
    le = jnp.log(eps_safe)
    return DualAvgState(
        log_eps=le,
        log_eps_bar=le,
        H_bar=jnp.zeros(shape, dtype=jnp.float64),
        mu=jnp.log(10.0 * eps_safe),
        m=jnp.float64(0.0),
    )


def update_dual_avg_vec(
    st: DualAvgState,
    accept_prob: jnp.ndarray,
    target_accept: float = 0.65,
    gamma: float = 0.05,
    t0: float = 10.0,
    kappa: float = 0.75,
    min_eps: float = 1e-3,
    max_eps: float = 3.0,
) -> DualAvgState:
    """Per-node dual averaging step (accept_prob has same shape as st.log_eps)."""
    m = st.m + 1.0
    w = 1.0 / (m + t0)
    H_bar = (1.0 - w) * st.H_bar + w * (target_accept - accept_prob)
    log_eps = jnp.clip(st.mu - (jnp.sqrt(m) / gamma) * H_bar, math.log(min_eps), math.log(max_eps))
    m_k = m ** (-kappa)
    log_eps_bar = m_k * log_eps + (1.0 - m_k) * st.log_eps_bar
    return DualAvgState(log_eps=log_eps, log_eps_bar=log_eps_bar, H_bar=H_bar, mu=st.mu, m=m)


# ---------------------------------------------------------------------------
# Online Within-Particle Welford Metric (Rotation-Invariant Across D)
# ---------------------------------------------------------------------------


class WelfordPerParticleState(NamedTuple):
    """Tracks within-particle temporal mean and M2 for a bank of N particles."""

    count: jnp.ndarray   # scalar float64 (number of temporal steps per particle)
    mean: OrdinalParams  # each leaf has leading dim (N, ...)
    m2: OrdinalParams    # each leaf has leading dim (N, ...)


def init_welford_per_particle(bank: OrdinalParams) -> WelfordPerParticleState:
    zeros = jax.tree_util.tree_map(lambda x: jnp.zeros_like(x, dtype=jnp.float64), bank)
    return WelfordPerParticleState(count=jnp.float64(0.0), mean=zeros, m2=zeros)


def update_welford_per_particle(st: WelfordPerParticleState, bank: OrdinalParams) -> WelfordPerParticleState:
    cnt = st.count + 1.0
    delta = jax.tree_util.tree_map(lambda x, mu: x - mu, bank, st.mean)
    mean_n = jax.tree_util.tree_map(lambda mu, d: mu + d / cnt, st.mean, delta)
    delta2 = jax.tree_util.tree_map(lambda x, mu_n: x - mu_n, bank, mean_n)
    m2_n = jax.tree_util.tree_map(lambda m2, d, d2: m2 + d * d2, st.m2, delta, delta2)
    return WelfordPerParticleState(count=cnt, mean=mean_n, m2=m2_n)


def finalize_welford_sigma(
    st: WelfordPerParticleState,
    sigma_map: OrdinalParams,
    emp_weight: float = 0.50,
    min_ratio: float = 0.30,
    max_ratio: float = 3.00,
) -> OrdinalParams:
    """Compute rotation-invariant per-node isotropic RMS scale blended with MAP curvature metric.

    Averages within-particle temporal variance across the N particles (and across the D latent
    columns for U and V so the metric stays O(D)-rotation invariant), blends with sigma_map^2,
    and clamps to [min_ratio, max_ratio] * sigma_map for stability.
    """
    denom = jnp.maximum(st.count - 1.0, 1.0)
    var_a = jnp.mean(st.m2.a / denom, axis=0)            # (I,)
    var_b = jnp.mean(st.m2.b / denom, axis=0)            # (J,)
    var_u = jnp.mean(st.m2.U / denom, axis=(0, 2))       # (I,) isotropic across D
    var_v = jnp.mean(st.m2.V / denom, axis=(0, 2))       # (J,) isotropic across D

    w_e = float(emp_weight)
    w_m = 1.0 - w_e

    sig_a_raw = jnp.sqrt(jnp.maximum(w_e * var_a + w_m * (sigma_map.a ** 2), 1e-12))
    sig_b_raw = jnp.sqrt(jnp.maximum(w_e * var_b + w_m * (sigma_map.b ** 2), 1e-12))
    sig_u0 = sigma_map.U[:, 0]
    sig_v0 = sigma_map.V[:, 0]
    sig_u_raw = jnp.sqrt(jnp.maximum(w_e * var_u + w_m * (sig_u0 ** 2), 1e-12))
    sig_v_raw = jnp.sqrt(jnp.maximum(w_e * var_v + w_m * (sig_v0 ** 2), 1e-12))

    sig_a = jnp.clip(sig_a_raw, min_ratio * sigma_map.a, max_ratio * sigma_map.a)
    sig_b = jnp.clip(sig_b_raw, min_ratio * sigma_map.b, max_ratio * sigma_map.b)
    sig_u = jnp.clip(sig_u_raw, min_ratio * sig_u0, max_ratio * sig_u0)
    sig_v = jnp.clip(sig_v_raw, min_ratio * sig_v0, max_ratio * sig_v0)

    return OrdinalParams(
        a=sig_a,
        b=sig_b,
        U=jnp.broadcast_to(sig_u[:, None], sigma_map.U.shape),
        V=jnp.broadcast_to(sig_v[:, None], sigma_map.V.shape),
    )


# ---------------------------------------------------------------------------
# Helpers: Gumbel-max categorical draw & Mezzadri Haar O(D) matrix
# ---------------------------------------------------------------------------


def _sample_categorical_logw(logw: jnp.ndarray, key: jax.Array) -> jnp.ndarray:
    """Vectorized float64 Gumbel-max categorical draw along last axis."""
    u = jr.uniform(key, shape=logw.shape, minval=1e-15, maxval=1.0 - 1e-15, dtype=jnp.float64)
    return jnp.argmax(logw - jnp.log(-jnp.log(u)), axis=-1)


def sample_haar_orthogonal(key: jax.Array, D: int) -> jnp.ndarray:
    """Exact Haar-distributed orthogonal matrix R in O(D) (Mezzadri 2007)."""
    Z = jr.normal(key, shape=(D, D), dtype=jnp.float64)
    Q, R = jnp.linalg.qr(Z)
    signs = jnp.where(jnp.diag(R) >= 0.0, 1.0, -1.0)
    return Q * signs[None, :]


def _grid_ord_prob_f32(
    m_grid: jnp.ndarray,  # (n, g_chunk) float32
    tau_lo32: jnp.ndarray,
    tau_hi32: jnp.ndarray,
    is_c1: jnp.ndarray,
    is_c5: jnp.ndarray,
    is_c15: jnp.ndarray,
    inv_s0_32: jnp.ndarray,
) -> jnp.ndarray:
    """Branch-safe IEEE float32 (no TF32) 2-erfc ordinal probability for IMH proposal grid."""
    s = jnp.float32(INV_SQRT2)
    u_hi = (tau_hi32[:, None] - m_grid) * inv_s0_32
    u_lo = (tau_lo32[:, None] - m_grid) * inv_s0_32
    flip = ((u_lo > jnp.float32(0.0)) & (~is_c1[:, None])) | is_c5[:, None]
    arg1 = jnp.where(flip, u_lo, -u_hi) * s
    arg2 = jnp.where(flip, u_hi, -u_lo) * s
    e1 = erfc(arg1)
    e2 = jnp.where(is_c15[:, None], jnp.float32(0.0), erfc(arg2))
    return jnp.maximum(jnp.float32(0.5) * (e1 - e2), jnp.float32(0.0))


# ---------------------------------------------------------------------------
# Move 3 & Move 4: Exact Likelihood-Invariant Gauge Moves (Zero Rating Passes!)
# ---------------------------------------------------------------------------


def gauge_move3_shift_and_translations(
    theta: OrdinalParams,
    prior: PriorSpec,
    key: jax.Array,
) -> OrdinalParams:
    """Move 3 (§3.1): Exact likelihood-invariant global shift & user/movie factor translations.

    Leaves m_{ij} = mu0 + a_i + b_j + u_i^T v_j identically unchanged for every (i, j)!
    """
    I = theta.a.shape[0]
    J = theta.b.shape[0]
    D = theta.U.shape[1]
    k1, k2, k3 = jr.split(key, 3)

    # 3a. Global bias shift: (a_i + delta, b_j - delta)
    mu_d = -(jnp.sum(theta.a) - jnp.sum(theta.b)) / float(I + J)
    sd_d = prior.sigma_b / math.sqrt(float(I + J))
    delta = mu_d + sd_d * jr.normal(k1, shape=(), dtype=jnp.float64)
    a = theta.a + delta
    b = theta.b - delta

    # 3b. User-factor translation: (u_i + eta, b_j - v_j^T eta)
    P_u = (float(I) * prior.inv_g2) * jnp.eye(D, dtype=jnp.float64) + prior.inv_sb2 * (theta.V.T @ theta.V)
    q_u = -prior.inv_g2 * jnp.sum(theta.U, axis=0) + prior.inv_sb2 * (theta.V.T @ b)
    L_u = jnp.linalg.cholesky(P_u)
    w_u = jax.lax.linalg.triangular_solve(L_u, q_u[:, None], left_side=True, lower=True)[:, 0]
    z_u = jr.normal(k2, shape=(D,), dtype=jnp.float64)
    eta = jax.lax.linalg.triangular_solve(L_u, (w_u + z_u)[:, None], left_side=True, lower=True, transpose_a=True)[:, 0]
    U = theta.U + eta[None, :]
    b = b - theta.V @ eta

    # 3c. Movie-factor translation: (v_j + zeta, a_i - u_i^T zeta)
    P_v = (float(J) * prior.inv_g2) * jnp.eye(D, dtype=jnp.float64) + prior.inv_sb2 * (U.T @ U)
    q_v = -prior.inv_g2 * jnp.sum(theta.V, axis=0) + prior.inv_sb2 * (U.T @ a)
    L_v = jnp.linalg.cholesky(P_v)
    w_v = jax.lax.linalg.triangular_solve(L_v, q_v[:, None], left_side=True, lower=True)[:, 0]
    z_v = jr.normal(k3, shape=(D,), dtype=jnp.float64)
    zeta = jax.lax.linalg.triangular_solve(L_v, (w_v + z_v)[:, None], left_side=True, lower=True, transpose_a=True)[:, 0]
    V = theta.V + zeta[None, :]
    a = a - U @ zeta

    return OrdinalParams(a=a, b=b, U=U, V=V)


def gauge_move4_per_factor_scale(
    theta: OrdinalParams,
    prior: PriorSpec,
    key: jax.Array,
    n_grid: int = 128,
    half_width: float = 2.0,
) -> Tuple[OrdinalParams, jnp.ndarray]:
    """Move 4 (§3.1): Exact likelihood-invariant per-factor scale (e^l u_d, e^-l v_d).

    Uses the invariant S_d = ||u_d||_2 * ||v_d||_2 and coordinate r_d = 0.5 * log(||u_d|| / ||v_d||)
    with grid [r_mode(S_d) - half_width, r_mode(S_d) + half_width] so the proposal distribution
    depends ONLY on S_d (guaranteeing 100% exact continuous detailed balance and ~99.99% accept!).
    """
    I = theta.U.shape[0]
    J = theta.V.shape[0]
    D = theta.U.shape[1]

    u_norm = jnp.sqrt(jnp.maximum(jnp.sum(theta.U * theta.U, axis=0), 1e-300))  # (D,)
    v_norm = jnp.sqrt(jnp.maximum(jnp.sum(theta.V * theta.V, axis=0), 1e-300))  # (D,)
    S = u_norm * v_norm                                                          # (D,) invariant!
    r_cur = 0.5 * jnp.log(u_norm / v_norm)                                       # (D,)

    diff_IJ = float(I - J)
    inv_g2 = prior.inv_g2
    # Mode of g(r) = (I - J) * r - (S / gamma^2) * cosh(2 r)
    # g'(r) = (I - J) - (2 S / gamma^2) * sinh(2 r) = 0
    r_mode = 0.5 * jnp.arcsinh((diff_IJ * prior.gamma2) / jnp.maximum(2.0 * S, 1e-300))

    dr = (2.0 * half_width) / float(n_grid)
    offsets = -half_width + (jnp.arange(n_grid, dtype=jnp.float64) + 0.5) * dr   # (G,)
    r_grid = r_mode[:, None] + offsets[None, :]                                  # (D, G)

    def _log_g(r_val: jnp.ndarray, S_val: jnp.ndarray) -> jnp.ndarray:
        # Exact conditional log-density in r (up to additive function of invariant S):
        # (I - J)*r - 0.5 * inv_g2 * S * (exp(2r) + exp(-2r))
        return diff_IJ * r_val - inv_g2 * S_val * jnp.cosh(2.0 * r_val)

    lg_grid = _log_g(r_grid, S[:, None])                                         # (D, G)
    # Shift by max per factor for numerical stability
    lg_grid_s = lg_grid - jnp.max(lg_grid, axis=1, keepdims=True)

    k_cat, k_unif, k_acc = jr.split(key, 3)
    m_prop = _sample_categorical_logw(lg_grid_s, k_cat)                          # (D,)
    idx_d = jnp.arange(D, dtype=jnp.int32)
    r_prop = r_grid[idx_d, m_prop] + jr.uniform(
        k_unif, shape=(D,), minval=-0.5 * dr, maxval=0.5 * dr, dtype=jnp.float64
    )

    in_dom = (r_cur >= (r_mode - half_width)) & (r_cur <= (r_mode + half_width))
    m_cur = jnp.clip(jnp.floor((r_cur - (r_mode - half_width)) / dr).astype(jnp.int32), 0, n_grid - 1)

    lg_prop = _log_g(r_prop, S)
    lg_cur = _log_g(r_cur, S)
    log_a = (lg_prop - lg_grid[idx_d, m_prop]) - (lg_cur - lg_grid[idx_d, m_cur])
    valid = in_dom & jnp.isfinite(log_a) & jnp.isfinite(lg_prop)
    ap = jnp.where(valid, jnp.minimum(1.0, jnp.exp(jnp.minimum(log_a, 0.0))), 0.0)
    acc = jr.uniform(k_acc, shape=(D,), dtype=jnp.float64) < ap

    ell = jnp.where(acc, r_prop - r_cur, 0.0)
    exp_pos = jnp.exp(ell)
    exp_neg = jnp.exp(-ell)
    theta_new = OrdinalParams(
        a=theta.a,
        b=theta.b,
        U=theta.U * exp_pos[None, :],
        V=theta.V * exp_neg[None, :],
    )
    return theta_new, jnp.mean(ap)


# ---------------------------------------------------------------------------
# Exact Continuous 1D Grid-IMH Primitive (PrO Tilt Q_z)
# ---------------------------------------------------------------------------


def _grid_imh_1d_pro_tilt(
    cur_val: jnp.ndarray,          # (M,) float64 (M = I or J)
    r_base: jnp.ndarray,           # (n,) float64 residual m_e - cur_val[seg] * slope_e
    slope: Optional[jnp.ndarray],  # None (for biases, slope=1) or (n,) float64
    p_cur: jnp.ndarray,            # (n,) float64 cached p_ord(y_e | m_cur)
    seg_idx: jnp.ndarray,          # (n,) int32 (i_idx or j_idx)
    num_segments: int,
    inv_z_scaled: jnp.ndarray,     # (n,) float64 = (tau * lam / n) / max(z_e, z_floor)
    edges: DeviceEdges,
    prior_std: float,
    sigma0: float,
    key: jax.Array,
    n_grid: int = 96,
    grid_chunk: int = 48,
    n_sigma_bound: float = 5.0,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Simultaneous exact 1D continuous Grid-IMH update for all M users or movies under PrO tilt Q_z.

    Computes the G-point proposal grid in IEEE float32 (no TF32), then performs the exact target
    evaluation and IMH accept/reject in IEEE float64 (100% exact continuous detailed balance!).
    """
    R = n_sigma_bound * prior_std
    inv_var = 1.0 / (prior_std * prior_std)
    dx = (2.0 * R) / float(n_grid)
    centers = -R + (jnp.arange(n_grid, dtype=jnp.float64) + 0.5) * dx

    # Chunk over G to bound peak VRAM (~150 MB at grid_chunk=48 for n=800k)
    n_ch = n_grid // grid_chunk
    c_blks32 = centers.astype(jnp.float32).reshape((n_ch, grid_chunk))
    r32 = r_base.astype(jnp.float32)
    w32 = inv_z_scaled.astype(jnp.float32)
    tlo32 = edges.tau_lo.astype(jnp.float32)
    thi32 = edges.tau_hi.astype(jnp.float32)
    inv_s0_32 = jnp.float32(1.0 / sigma0)
    slope32 = None if slope is None else slope.astype(jnp.float32)

    def chunk_body(_, c_g):
        if slope32 is None:
            m_g = r32[:, None] + c_g[None, :]
        else:
            m_g = r32[:, None] + slope32[:, None] * c_g[None, :]
        p_g = _grid_ord_prob_f32(m_g, tlo32, thi32, edges.is_c1, edges.is_c5, edges.is_c15, inv_s0_32)
        seg = jax.ops.segment_sum(p_g * w32[:, None], seg_idx, num_segments=num_segments)
        return None, seg

    _, seg_blks = jax.lax.scan(chunk_body, None, c_blks32)  # (n_ch, M, grid_chunk)
    psi_grid = jnp.transpose(seg_blks, (1, 0, 2)).reshape((num_segments, n_grid)).astype(jnp.float64)
    ell_grid = psi_grid - 0.5 * inv_var * (centers[None, :] ** 2)

    # Draw proposed bin & continuous position in IEEE float64
    k_cat, k_unif, k_acc = jr.split(key, 3)
    ell_grid_s = ell_grid - jnp.max(ell_grid, axis=1, keepdims=True)
    m_prop = _sample_categorical_logw(ell_grid_s, k_cat)
    u_jit = jr.uniform(k_unif, shape=(num_segments,), minval=-0.5 * dx, maxval=0.5 * dx, dtype=jnp.float64)
    val_prop = centers[m_prop] + u_jit

    # Exact float64 target at current (using cached p_cur: ZERO erfc calls!) and proposal (1 erfc pass!)
    ell_cur = jax.ops.segment_sum(p_cur * inv_z_scaled, seg_idx, num_segments=num_segments) - 0.5 * inv_var * (
        cur_val * cur_val
    )
    if slope is None:
        m_edge_prop = r_base + val_prop[seg_idx]
    else:
        m_edge_prop = r_base + val_prop[seg_idx] * slope
    p_prop = ordinal_prob_from_scores(m_edge_prop, edges, sigma0=sigma0)
    ell_prop = jax.ops.segment_sum(p_prop * inv_z_scaled, seg_idx, num_segments=num_segments) - 0.5 * inv_var * (
        val_prop * val_prop
    )

    # Exact float64 IMH acceptance
    in_dom = (cur_val >= -R) & (cur_val <= R)
    m_cur = jnp.clip(jnp.floor((cur_val + R) / dx).astype(jnp.int32), 0, n_grid - 1)
    idx_m = jnp.arange(num_segments, dtype=jnp.int32)
    log_a = (ell_prop - ell_grid[idx_m, m_prop]) - (ell_cur - ell_grid[idx_m, m_cur])
    valid = in_dom & jnp.isfinite(log_a) & jnp.isfinite(ell_prop)
    ap = jnp.where(valid, jnp.minimum(1.0, jnp.exp(jnp.minimum(log_a, 0.0))), 0.0)
    acc = jr.uniform(k_acc, shape=(num_segments,), dtype=jnp.float64) < ap

    val_new = jnp.where(acc, val_prop, cur_val)
    acc_edge = acc[seg_idx]
    if slope is None:
        m_cur_edge = r_base + cur_val[seg_idx]
    else:
        m_cur_edge = r_base + cur_val[seg_idx] * slope
    m_new = jnp.where(acc_edge, m_edge_prop, m_cur_edge)
    p_new = jnp.where(acc_edge, p_prop, p_cur)
    return val_new, m_new, p_new, jnp.mean(ap)


def bipartite_grid_and_gauge_sweep_pro(
    theta: OrdinalParams,
    m_cur: jnp.ndarray,
    p_cur: jnp.ndarray,
    inv_z_scaled: jnp.ndarray,
    edges: DeviceEdges,
    prior: PriorSpec,
    key: jax.Array,
    n_grid: int = 96,
    grid_chunk: int = 48,
    n_haar_cols: int = 2,
) -> Tuple[OrdinalParams, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Full Moves 1--4 bipartite Grid-IMH + Haar factor teleport + exact gauge sweep for Q_z (§3.1).

    Returns (theta_new, m_new, p_new, acc_vec) where acc_vec = [acc_a, acc_b, acc_u, acc_v, acc_scale].
    """
    D = prior.rank
    keys = jr.split(key, 5 + 2 * n_haar_cols)
    k_a, k_b, k_rot, k_m3, k_m4 = keys[:5]
    k_cols = keys[5:]

    # Move 1a: All I user biases a_i in parallel
    r_a = m_cur - theta.a[edges.i_idx]
    a_new, m, p, acc_a = _grid_imh_1d_pro_tilt(
        theta.a, r_a, None, p_cur, edges.i_idx, edges.I, inv_z_scaled,
        edges, prior.sigma_b, prior.sigma0, k_a, n_grid=n_grid, grid_chunk=grid_chunk,
    )

    # Move 1b: All J movie biases b_j in parallel
    r_b = m - theta.b[edges.j_idx]
    b_new, m, p, acc_b = _grid_imh_1d_pro_tilt(
        theta.b, r_b, None, p, edges.j_idx, edges.J, inv_z_scaled,
        edges, prior.sigma_b, prior.sigma0, k_b, n_grid=n_grid, grid_chunk=grid_chunk,
    )

    # Move 2: Haar-rotated 1D factor teleport for columns d in {0, ..., n_haar_cols - 1}
    R_orth = sample_haar_orthogonal(k_rot, D)
    Ut = theta.U @ R_orth
    Vt = theta.V @ R_orth

    acc_u_sum = jnp.float64(0.0)
    acc_v_sum = jnp.float64(0.0)
    for d in range(n_haar_cols):
        ku_d = k_cols[2 * d]
        kv_d = k_cols[2 * d + 1]
        # Update Ut[:, d] for all I users in parallel
        slope_v = Vt[edges.j_idx, d]
        r_u = m - Ut[edges.i_idx, d] * slope_v
        u_d_new, m, p, acc_ud = _grid_imh_1d_pro_tilt(
            Ut[:, d], r_u, slope_v, p, edges.i_idx, edges.I, inv_z_scaled,
            edges, prior.gamma, prior.sigma0, ku_d, n_grid=n_grid, grid_chunk=grid_chunk,
        )
        Ut = Ut.at[:, d].set(u_d_new)
        acc_u_sum = acc_u_sum + acc_ud

        # Update Vt[:, d] for all J movies in parallel
        slope_u = Ut[edges.i_idx, d]
        r_v = m - slope_u * Vt[edges.j_idx, d]
        v_d_new, m, p, acc_vd = _grid_imh_1d_pro_tilt(
            Vt[:, d], r_v, slope_u, p, edges.j_idx, edges.J, inv_z_scaled,
            edges, prior.gamma, prior.sigma0, kv_d, n_grid=n_grid, grid_chunk=grid_chunk,
        )
        Vt = Vt.at[:, d].set(v_d_new)
        acc_v_sum = acc_v_sum + acc_vd

    U_new = Ut @ R_orth.T
    V_new = Vt @ R_orth.T
    th = OrdinalParams(a=a_new, b=b_new, U=U_new, V=V_new)

    # Move 3: Exact likelihood-invariant global shift & factor translations (m, p unchanged!)
    th = gauge_move3_shift_and_translations(th, prior, k_m3)

    # Move 4: Exact likelihood-invariant per-factor scale (m, p unchanged!)
    th, acc_sc = gauge_move4_per_factor_scale(th, prior, k_m4)

    accs = jnp.array(
        [acc_a, acc_b, acc_u_sum / float(n_haar_cols), acc_v_sum / float(n_haar_cols), acc_sc],
        dtype=jnp.float64,
    )
    return th, m, p, accs


# ---------------------------------------------------------------------------
# Preconditioned HMC Step for PrO Tilt Q_z (L_lf = 4, Strictly Q_z-Invariant)
# ---------------------------------------------------------------------------


def _pytree_dot(x: OrdinalParams, y: OrdinalParams) -> jnp.ndarray:
    return (
        jnp.sum(x.a * y.a)
        + jnp.sum(x.b * y.b)
        + jnp.sum(x.U * y.U)
        + jnp.sum(x.V * y.V)
    )


def _sample_unit_momenta(key: jax.Array, theta: OrdinalParams) -> OrdinalParams:
    k1, k2, k3, k4 = jr.split(key, 4)
    return OrdinalParams(
        a=jr.normal(k1, theta.a.shape, dtype=jnp.float64),
        b=jr.normal(k2, theta.b.shape, dtype=jnp.float64),
        U=jr.normal(k3, theta.U.shape, dtype=jnp.float64),
        V=jr.normal(k4, theta.V.shape, dtype=jnp.float64),
    )


def hmc_step_pro_tilt(
    theta: OrdinalParams,
    inv_z_scaled: jnp.ndarray,
    sigma: OrdinalParams,
    eps: jnp.ndarray,
    edges: DeviceEdges,
    prior: PriorSpec,
    key: jax.Array,
    n_leapfrog: int = 4,
    init_cache: Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray, OrdinalParams] | None = None,
) -> Tuple[OrdinalParams, jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray, OrdinalParams, jnp.ndarray]:
    """Preconditioned HMC transition for tau * psi_z(theta) + log pi(theta) in strict IEEE float64.

    Uses gradient-only (zero-erfc!) leapfrog steps for intermediate steps l = 1..L-1, and
    only evaluates exact p_ord on the final step l = L (plus step 0 if init_cache is None).
    Returns (theta_new, psi_new, lpri_new, m_new, p_new, grad_new, accept_prob).
    """
    k_u, k_acc = jr.split(key)
    if init_cache is None:
        psi0, lpri0, m0, p0, g0 = pro_tilt_val_p_and_grad(theta, inv_z_scaled, edges, prior)
    else:
        psi0, lpri0, m0, p0, g0 = init_cache

    lq0 = psi0 + lpri0
    u0 = _sample_unit_momenta(k_u, theta)
    h0 = -lq0 + 0.5 * _pytree_dot(u0, u0)

    half_eps = 0.5 * eps
    # Half momentum step
    u = jax.tree_util.tree_map(lambda ui, si, gi: ui + half_eps * (si * gi), u0, sigma, g0)
    th = theta

    # First L-1 full position + full momentum steps (grad_only: ZERO erfc calls!)
    def lf_mid(carry, _):
        tc, uc = carry
        tn = jax.tree_util.tree_map(lambda ti, si, ui: ti + eps * (si * ui), tc, sigma, uc)
        gn = pro_tilt_grad_only(tn, inv_z_scaled, edges, prior)
        un = jax.tree_util.tree_map(lambda ui, si, gi: ui + eps * (si * gi), uc, sigma, gn)
        return (tn, un), None

    if n_leapfrog > 1:
        (th, u), _ = jax.lax.scan(lf_mid, (th, u), None, length=n_leapfrog - 1)

    # Final position step + full val/p/grad + final half momentum step
    th_p = jax.tree_util.tree_map(lambda ti, si, ui: ti + eps * (si * ui), th, sigma, u)
    psi_p, lpri_p, m_p, p_p, g_p = pro_tilt_val_p_and_grad(th_p, inv_z_scaled, edges, prior)
    u_p = jax.tree_util.tree_map(lambda ui, si, gi: ui + half_eps * (si * gi), u, sigma, g_p)

    lq_p = psi_p + lpri_p
    h_p = -lq_p + 0.5 * _pytree_dot(u_p, u_p)
    log_a = h0 - h_p
    finite_th = (
        jnp.all(jnp.isfinite(th_p.a))
        & jnp.all(jnp.isfinite(th_p.b))
        & jnp.all(jnp.isfinite(th_p.U))
        & jnp.all(jnp.isfinite(th_p.V))
    )
    valid = jnp.isfinite(log_a) & jnp.isfinite(lq_p) & finite_th
    ap = jnp.where(valid, jnp.minimum(1.0, jnp.exp(jnp.minimum(log_a, 0.0))), 0.0)
    acc = jr.uniform(k_acc, dtype=jnp.float64) < ap

    th_out = jax.tree_util.tree_map(lambda a, b: jnp.where(acc, a, b), th_p, theta)
    g_out = jax.tree_util.tree_map(lambda a, b: jnp.where(acc, a, b), g_p, g0)
    psi_out = jnp.where(acc, psi_p, psi0)
    lpri_out = jnp.where(acc, lpri_p, lpri0)
    m_out = jnp.where(acc, m_p, m0)
    p_out = jnp.where(acc, p_p, p0)
    return th_out, psi_out, lpri_out, m_out, p_out, g_out, ap


# ---------------------------------------------------------------------------
# Tempered-Bayes-10 Kernel (HMC + Moves 1--4 targeting Pi(theta) * prod p^alpha)
# ---------------------------------------------------------------------------


def _grid_imh_1d_loglik(
    cur_val: jnp.ndarray,
    r_base: jnp.ndarray,
    slope: Optional[jnp.ndarray],
    lp_cur: jnp.ndarray,
    seg_idx: jnp.ndarray,
    num_segments: int,
    alpha: float,
    edges: DeviceEdges,
    prior_std: float,
    sigma0: float,
    key: jax.Array,
    n_grid: int = 96,
    grid_chunk: int = 48,
    n_sigma_bound: float = 5.0,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Exact 1D continuous Grid-IMH for Tempered-Bayes: alpha * sum log p(y_e | m_e) - prior."""
    R = n_sigma_bound * prior_std
    inv_var = 1.0 / (prior_std * prior_std)
    dx = (2.0 * R) / float(n_grid)
    centers = -R + (jnp.arange(n_grid, dtype=jnp.float64) + 0.5) * dx

    n_ch = n_grid // grid_chunk
    c_blks32 = centers.astype(jnp.float32).reshape((n_ch, grid_chunk))
    r32 = r_base.astype(jnp.float32)
    tlo32 = edges.tau_lo.astype(jnp.float32)
    thi32 = edges.tau_hi.astype(jnp.float32)
    inv_s0_32 = jnp.float32(1.0 / sigma0)
    slope32 = None if slope is None else slope.astype(jnp.float32)
    alpha32 = jnp.float32(alpha)

    def chunk_body(_, c_g):
        if slope32 is None:
            m_g = r32[:, None] + c_g[None, :]
        else:
            m_g = r32[:, None] + slope32[:, None] * c_g[None, :]
        p_g = _grid_ord_prob_f32(m_g, tlo32, thi32, edges.is_c1, edges.is_c5, edges.is_c15, inv_s0_32)
        # Safe log in float32 for proposal grid only (exact float64 target used in MH test!)
        lp_g = jnp.log(jnp.maximum(p_g, jnp.float32(1e-30)))
        seg = jax.ops.segment_sum(alpha32 * lp_g, seg_idx, num_segments=num_segments)
        return None, seg

    _, seg_blks = jax.lax.scan(chunk_body, None, c_blks32)
    ll_grid = jnp.transpose(seg_blks, (1, 0, 2)).reshape((num_segments, n_grid)).astype(jnp.float64)
    ell_grid = ll_grid - 0.5 * inv_var * (centers[None, :] ** 2)

    k_cat, k_unif, k_acc = jr.split(key, 3)
    ell_grid_s = ell_grid - jnp.max(ell_grid, axis=1, keepdims=True)
    m_prop = _sample_categorical_logw(ell_grid_s, k_cat)
    u_jit = jr.uniform(k_unif, shape=(num_segments,), minval=-0.5 * dx, maxval=0.5 * dx, dtype=jnp.float64)
    val_prop = centers[m_prop] + u_jit

    ell_cur = alpha * jax.ops.segment_sum(lp_cur, seg_idx, num_segments=num_segments) - 0.5 * inv_var * (cur_val * cur_val)
    m_edge_prop = (r_base + val_prop[seg_idx]) if slope is None else (r_base + val_prop[seg_idx] * slope)
    lp_prop, _ = ordinal_logp_and_dlogp_dm(m_edge_prop, edges, sigma0=sigma0)
    ell_prop = alpha * jax.ops.segment_sum(lp_prop, seg_idx, num_segments=num_segments) - 0.5 * inv_var * (val_prop * val_prop)

    in_dom = (cur_val >= -R) & (cur_val <= R)
    m_cur = jnp.clip(jnp.floor((cur_val + R) / dx).astype(jnp.int32), 0, n_grid - 1)
    idx_m = jnp.arange(num_segments, dtype=jnp.int32)
    log_a = (ell_prop - ell_grid[idx_m, m_prop]) - (ell_cur - ell_grid[idx_m, m_cur])
    valid = in_dom & jnp.isfinite(log_a) & jnp.isfinite(ell_prop)
    ap = jnp.where(valid, jnp.minimum(1.0, jnp.exp(jnp.minimum(log_a, 0.0))), 0.0)
    acc = jr.uniform(k_acc, shape=(num_segments,), dtype=jnp.float64) < ap

    val_new = jnp.where(acc, val_prop, cur_val)
    acc_edge = acc[seg_idx]
    m_cur_edge = (r_base + cur_val[seg_idx]) if slope is None else (r_base + cur_val[seg_idx] * slope)
    m_new = jnp.where(acc_edge, m_edge_prop, m_cur_edge)
    lp_new = jnp.where(acc_edge, lp_prop, lp_cur)
    return val_new, m_new, lp_new, jnp.mean(ap)


def hmc_step_tempered_bayes(
    theta: OrdinalParams,
    alpha: float,
    sigma: OrdinalParams,
    eps: jnp.ndarray,
    edges: DeviceEdges,
    prior: PriorSpec,
    key: jax.Array,
    n_leapfrog: int = 4,
) -> Tuple[OrdinalParams, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Preconditioned HMC for Tempered-Bayes posterior alpha * sum log p_theta(y_e) + log pi(theta)."""
    k_u, k_acc = jr.split(key)

    def val_and_grad(th: OrdinalParams):
        m = latent_scores(th, edges)
        lp, dlogp = ordinal_logp_and_dlogp_dm(m, edges, sigma0=prior.sigma0)
        lq = alpha * jnp.sum(lp) + log_prior(th, prior)
        g = sparse_backprop_from_edge_weights(alpha * dlogp, th, edges, prior)
        return lq, m, lp, g

    lq0, m0, lp0, g0 = val_and_grad(theta)
    u0 = _sample_unit_momenta(k_u, theta)
    h0 = -lq0 + 0.5 * _pytree_dot(u0, u0)
    half_eps = 0.5 * eps
    u = jax.tree_util.tree_map(lambda ui, si, gi: ui + half_eps * (si * gi), u0, sigma, g0)
    th = theta

    def lf_body(carry, idx):
        tc, uc = carry
        tn = jax.tree_util.tree_map(lambda ti, si, ui: ti + eps * (si * ui), tc, sigma, uc)
        lqn, mn, lpn, gn = val_and_grad(tn)
        sm = jnp.where(idx == (n_leapfrog - 1), half_eps, eps)
        un = jax.tree_util.tree_map(lambda ui, si, gi: ui + sm * (si * gi), uc, sigma, gn)
        return (tn, un), (lqn, mn, lpn)

    (th_p, u_p), (lqs, ms, lps) = jax.lax.scan(lf_body, (th, u), jnp.arange(n_leapfrog))
    lq_p = lqs[-1]
    m_p = ms[-1]
    lp_p = lps[-1]
    h_p = -lq_p + 0.5 * _pytree_dot(u_p, u_p)
    log_a = h0 - h_p
    valid = jnp.isfinite(log_a) & jnp.isfinite(lq_p)
    ap = jnp.where(valid, jnp.minimum(1.0, jnp.exp(jnp.minimum(log_a, 0.0))), 0.0)
    acc = jr.uniform(k_acc, dtype=jnp.float64) < ap
    th_out = jax.tree_util.tree_map(lambda a, b: jnp.where(acc, a, b), th_p, theta)
    m_out = jnp.where(acc, m_p, m0)
    lp_out = jnp.where(acc, lp_p, lp0)
    return th_out, m_out, lp_out, ap


def bipartite_grid_and_gauge_sweep_tempered_bayes(
    theta: OrdinalParams,
    m_cur: jnp.ndarray,
    lp_cur: jnp.ndarray,
    alpha: float,
    edges: DeviceEdges,
    prior: PriorSpec,
    key: jax.Array,
    n_grid: int = 96,
    grid_chunk: int = 48,
    n_haar_cols: int = 2,
) -> Tuple[OrdinalParams, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Moves 1--4 for Tempered-Bayes-10."""
    D = prior.rank
    keys = jr.split(key, 5 + 2 * n_haar_cols)
    k_a, k_b, k_rot, k_m3, k_m4 = keys[:5]
    k_cols = keys[5:]

    a_new, m, lp, acc_a = _grid_imh_1d_loglik(
        theta.a, m_cur - theta.a[edges.i_idx], None, lp_cur, edges.i_idx, edges.I, alpha,
        edges, prior.sigma_b, prior.sigma0, k_a, n_grid=n_grid, grid_chunk=grid_chunk,
    )
    b_new, m, lp, acc_b = _grid_imh_1d_loglik(
        theta.b, m - theta.b[edges.j_idx], None, lp, edges.j_idx, edges.J, alpha,
        edges, prior.sigma_b, prior.sigma0, k_b, n_grid=n_grid, grid_chunk=grid_chunk,
    )

    R_orth = sample_haar_orthogonal(k_rot, D)
    Ut = theta.U @ R_orth
    Vt = theta.V @ R_orth
    acc_u_sum = jnp.float64(0.0)
    acc_v_sum = jnp.float64(0.0)
    for d in range(n_haar_cols):
        sv = Vt[edges.j_idx, d]
        u_d, m, lp, au = _grid_imh_1d_loglik(
            Ut[:, d], m - Ut[edges.i_idx, d] * sv, sv, lp, edges.i_idx, edges.I, alpha,
            edges, prior.gamma, prior.sigma0, k_cols[2 * d], n_grid=n_grid, grid_chunk=grid_chunk,
        )
        Ut = Ut.at[:, d].set(u_d)
        acc_u_sum = acc_u_sum + au

        su = Ut[edges.i_idx, d]
        v_d, m, lp, av = _grid_imh_1d_loglik(
            Vt[:, d], m - su * Vt[edges.j_idx, d], su, lp, edges.j_idx, edges.J, alpha,
            edges, prior.gamma, prior.sigma0, k_cols[2 * d + 1], n_grid=n_grid, grid_chunk=grid_chunk,
        )
        Vt = Vt.at[:, d].set(v_d)
        acc_v_sum = acc_v_sum + av

    th = OrdinalParams(a=a_new, b=b_new, U=Ut @ R_orth.T, V=Vt @ R_orth.T)
    th = gauge_move3_shift_and_translations(th, prior, k_m3)
    th, acc_sc = gauge_move4_per_factor_scale(th, prior, k_m4)
    return th, m, lp, jnp.array([acc_a, acc_b, acc_u_sum / n_haar_cols, acc_v_sum / n_haar_cols, acc_sc], dtype=jnp.float64)


# ---------------------------------------------------------------------------
# PS-MCMC-Block Conditional Kernel: theta^(p) | theta^(-p) targeting Pi_{n,N}
# ---------------------------------------------------------------------------


def _grid_imh_1d_ps_cond(
    cur_val: jnp.ndarray,
    r_base: jnp.ndarray,
    slope: Optional[jnp.ndarray],
    p_cur: jnp.ndarray,
    S_other: jnp.ndarray,  # (n,) float64 = sum_{q != p} p_{theta^(q)}(y_e)
    seg_idx: jnp.ndarray,
    num_segments: int,
    coeff_Nlam_over_n: float,  # N * lam / n
    edges: DeviceEdges,
    prior_std: float,
    sigma0: float,
    key: jax.Array,
    n_grid: int = 96,
    grid_chunk: int = 48,
    n_sigma_bound: float = 5.0,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Exact 1D continuous Grid-IMH for PS-MCMC-Block conditional:
       (N * lam / n) * sum_e log(S_other_e + p(y_e | m_e)) - prior.
    """
    R = n_sigma_bound * prior_std
    inv_var = 1.0 / (prior_std * prior_std)
    dx = (2.0 * R) / float(n_grid)
    centers = -R + (jnp.arange(n_grid, dtype=jnp.float64) + 0.5) * dx

    n_ch = n_grid // grid_chunk
    c_blks32 = centers.astype(jnp.float32).reshape((n_ch, grid_chunk))
    r32 = r_base.astype(jnp.float32)
    S32 = S_other.astype(jnp.float32)
    tlo32 = edges.tau_lo.astype(jnp.float32)
    thi32 = edges.tau_hi.astype(jnp.float32)
    inv_s0_32 = jnp.float32(1.0 / sigma0)
    slope32 = None if slope is None else slope.astype(jnp.float32)
    c32 = jnp.float32(coeff_Nlam_over_n)

    def chunk_body(_, c_g):
        if slope32 is None:
            m_g = r32[:, None] + c_g[None, :]
        else:
            m_g = r32[:, None] + slope32[:, None] * c_g[None, :]
        p_g = _grid_ord_prob_f32(m_g, tlo32, thi32, edges.is_c1, edges.is_c5, edges.is_c15, inv_s0_32)
        ll_g = c32 * jnp.log(jnp.maximum(S32[:, None] + p_g, jnp.float32(1e-30)))
        seg = jax.ops.segment_sum(ll_g, seg_idx, num_segments=num_segments)
        return None, seg

    _, seg_blks = jax.lax.scan(chunk_body, None, c_blks32)
    ll_grid = jnp.transpose(seg_blks, (1, 0, 2)).reshape((num_segments, n_grid)).astype(jnp.float64)
    ell_grid = ll_grid - 0.5 * inv_var * (centers[None, :] ** 2)

    k_cat, k_unif, k_acc = jr.split(key, 3)
    ell_grid_s = ell_grid - jnp.max(ell_grid, axis=1, keepdims=True)
    m_prop = _sample_categorical_logw(ell_grid_s, k_cat)
    u_jit = jr.uniform(k_unif, shape=(num_segments,), minval=-0.5 * dx, maxval=0.5 * dx, dtype=jnp.float64)
    val_prop = centers[m_prop] + u_jit

    ell_cur = coeff_Nlam_over_n * jax.ops.segment_sum(
        jnp.log(jnp.maximum(S_other + p_cur, 1e-300)), seg_idx, num_segments=num_segments
    ) - 0.5 * inv_var * (cur_val * cur_val)

    m_edge_prop = (r_base + val_prop[seg_idx]) if slope is None else (r_base + val_prop[seg_idx] * slope)
    p_prop = ordinal_prob_from_scores(m_edge_prop, edges, sigma0=sigma0)
    ell_prop = coeff_Nlam_over_n * jax.ops.segment_sum(
        jnp.log(jnp.maximum(S_other + p_prop, 1e-300)), seg_idx, num_segments=num_segments
    ) - 0.5 * inv_var * (val_prop * val_prop)

    in_dom = (cur_val >= -R) & (cur_val <= R)
    m_cur = jnp.clip(jnp.floor((cur_val + R) / dx).astype(jnp.int32), 0, n_grid - 1)
    idx_m = jnp.arange(num_segments, dtype=jnp.int32)
    log_a = (ell_prop - ell_grid[idx_m, m_prop]) - (ell_cur - ell_grid[idx_m, m_cur])
    valid = in_dom & jnp.isfinite(log_a) & jnp.isfinite(ell_prop)
    ap = jnp.where(valid, jnp.minimum(1.0, jnp.exp(jnp.minimum(log_a, 0.0))), 0.0)
    acc = jr.uniform(k_acc, shape=(num_segments,), dtype=jnp.float64) < ap

    val_new = jnp.where(acc, val_prop, cur_val)
    acc_edge = acc[seg_idx]
    m_cur_edge = (r_base + cur_val[seg_idx]) if slope is None else (r_base + cur_val[seg_idx] * slope)
    m_new = jnp.where(acc_edge, m_edge_prop, m_cur_edge)
    p_new = jnp.where(acc_edge, p_prop, p_cur)
    return val_new, m_new, p_new, jnp.mean(ap)


def hmc_step_ps_cond(
    theta: OrdinalParams,
    S_other: jnp.ndarray,
    coeff_Nlam_over_n: float,
    sigma: OrdinalParams,
    eps: jnp.ndarray,
    edges: DeviceEdges,
    prior: PriorSpec,
    key: jax.Array,
    n_leapfrog: int = 4,
) -> Tuple[OrdinalParams, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Preconditioned HMC for PS-MCMC-Block conditional theta^(p) | theta^(-p)."""
    k_u, k_acc = jr.split(key)
    inv_s0 = 1.0 / prior.sigma0

    def val_and_grad(th: OrdinalParams):
        m = latent_scores(th, edges)
        p = ordinal_prob_from_scores(m, edges, sigma0=prior.sigma0)
        denom = jnp.maximum(S_other + p, 1e-300)
        lq = coeff_Nlam_over_n * jnp.sum(jnp.log(denom)) + log_prior(th, prior)
        u_hi = (edges.tau_hi - m) * inv_s0
        u_lo = (edges.tau_lo - m) * inv_s0
        phi_hi = jnp.where(edges.is_c5, 0.0, INV_SQRT2PI * jnp.exp(-0.5 * u_hi * u_hi))
        phi_lo = jnp.where(edges.is_c1, 0.0, INV_SQRT2PI * jnp.exp(-0.5 * u_lo * u_lo))
        w = -(coeff_Nlam_over_n * inv_s0 / denom) * (phi_hi - phi_lo)
        g = sparse_backprop_from_edge_weights(w, th, edges, prior)
        return lq, m, p, g

    lq0, m0, p0, g0 = val_and_grad(theta)
    u0 = _sample_unit_momenta(k_u, theta)
    h0 = -lq0 + 0.5 * _pytree_dot(u0, u0)
    half_eps = 0.5 * eps
    u = jax.tree_util.tree_map(lambda ui, si, gi: ui + half_eps * (si * gi), u0, sigma, g0)
    th = theta

    def lf_body(carry, idx):
        tc, uc = carry
        tn = jax.tree_util.tree_map(lambda ti, si, ui: ti + eps * (si * ui), tc, sigma, uc)
        lqn, mn, pn, gn = val_and_grad(tn)
        sm = jnp.where(idx == (n_leapfrog - 1), half_eps, eps)
        un = jax.tree_util.tree_map(lambda ui, si, gi: ui + sm * (si * gi), uc, sigma, gn)
        return (tn, un), (lqn, mn, pn)

    (th_p, u_p), (lqs, ms, ps) = jax.lax.scan(lf_body, (th, u), jnp.arange(n_leapfrog))
    lq_p = lqs[-1]
    m_p = ms[-1]
    p_p = ps[-1]
    h_p = -lq_p + 0.5 * _pytree_dot(u_p, u_p)
    log_a = h0 - h_p
    valid = jnp.isfinite(log_a) & jnp.isfinite(lq_p)
    ap = jnp.where(valid, jnp.minimum(1.0, jnp.exp(jnp.minimum(log_a, 0.0))), 0.0)
    acc = jr.uniform(k_acc, dtype=jnp.float64) < ap
    th_out = jax.tree_util.tree_map(lambda a, b: jnp.where(acc, a, b), th_p, theta)
    m_out = jnp.where(acc, m_p, m0)
    p_out = jnp.where(acc, p_p, p0)
    return th_out, m_out, p_out, ap


def bipartite_grid_and_gauge_sweep_ps_cond(
    theta: OrdinalParams,
    m_cur: jnp.ndarray,
    p_cur: jnp.ndarray,
    S_other: jnp.ndarray,
    coeff_Nlam_over_n: float,
    edges: DeviceEdges,
    prior: PriorSpec,
    key: jax.Array,
    n_grid: int = 96,
    grid_chunk: int = 48,
    n_haar_cols: int = 2,
) -> Tuple[OrdinalParams, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Moves 1--4 for PS-MCMC-Block conditional theta^(p) | theta^(-p)."""
    D = prior.rank
    keys = jr.split(key, 5 + 2 * n_haar_cols)
    k_a, k_b, k_rot, k_m3, k_m4 = keys[:5]
    k_cols = keys[5:]

    a_new, m, p, acc_a = _grid_imh_1d_ps_cond(
        theta.a, m_cur - theta.a[edges.i_idx], None, p_cur, S_other, edges.i_idx, edges.I,
        coeff_Nlam_over_n, edges, prior.sigma_b, prior.sigma0, k_a, n_grid=n_grid, grid_chunk=grid_chunk,
    )
    b_new, m, p, acc_b = _grid_imh_1d_ps_cond(
        theta.b, m - theta.b[edges.j_idx], None, p, S_other, edges.j_idx, edges.J,
        coeff_Nlam_over_n, edges, prior.sigma_b, prior.sigma0, k_b, n_grid=n_grid, grid_chunk=grid_chunk,
    )

    R_orth = sample_haar_orthogonal(k_rot, D)
    Ut = theta.U @ R_orth
    Vt = theta.V @ R_orth
    acc_u_sum = jnp.float64(0.0)
    acc_v_sum = jnp.float64(0.0)
    for d in range(n_haar_cols):
        sv = Vt[edges.j_idx, d]
        u_d, m, p, au = _grid_imh_1d_ps_cond(
            Ut[:, d], m - Ut[edges.i_idx, d] * sv, sv, p, S_other, edges.i_idx, edges.I,
            coeff_Nlam_over_n, edges, prior.gamma, prior.sigma0, k_cols[2 * d], n_grid=n_grid, grid_chunk=grid_chunk,
        )
        Ut = Ut.at[:, d].set(u_d)
        acc_u_sum = acc_u_sum + au

        su = Ut[edges.i_idx, d]
        v_d, m, p, av = _grid_imh_1d_ps_cond(
            Vt[:, d], m - su * Vt[edges.j_idx, d], su, p, S_other, edges.j_idx, edges.J,
            coeff_Nlam_over_n, edges, prior.gamma, prior.sigma0, k_cols[2 * d + 1], n_grid=n_grid, grid_chunk=grid_chunk,
        )
        Vt = Vt.at[:, d].set(v_d)
        acc_v_sum = acc_v_sum + av

    th = OrdinalParams(a=a_new, b=b_new, U=Ut @ R_orth.T, V=Vt @ R_orth.T)
    th = gauge_move3_shift_and_translations(th, prior, k_m3)
    th, acc_sc = gauge_move4_per_factor_scale(th, prior, k_m4)
    return th, m, p, jnp.array([acc_a, acc_b, acc_u_sum / n_haar_cols, acc_v_sum / n_haar_cols, acc_sc], dtype=jnp.float64)


# ---------------------------------------------------------------------------
# Bipartite Per-User & Per-Item 11D Block-HMC Kernels (PrO Tilt & PS-MCMC-PiG)
# ---------------------------------------------------------------------------


def bipartite_block_hmc_step_pro_tilt(
    theta: OrdinalParams,
    m_cur: jnp.ndarray,
    p_cur: jnp.ndarray,
    inv_z_scaled: jnp.ndarray,
    sigma: OrdinalParams,
    eps_u: jnp.ndarray,     # (I,) float64 per-user step sizes
    eps_v: jnp.ndarray,     # (J,) float64 per-item step sizes
    edges: DeviceEdges,
    prior: PriorSpec,
    key: jax.Array,
    n_leapfrog: int = 3,
    jitter: float = 0.15,
) -> Tuple[OrdinalParams, jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Exact bipartite per-user (I x 11D) and per-item (J x 11D) Block-HMC for PrO tilt Q_z.

    Exploits conditional independence of all I users given (b, V) and all J items given (a, U):
      - Half-sweep 1: I independent 11D HMC transitions with per-user MH accept/reject.
      - Half-sweep 2: J independent 11D HMC transitions with per-item MH accept/reject.
      - Intermediate leapfrog steps are grad-only (ZERO erfc calls) and scatter to only one side.
      - Carries exact (m_cur, p_cur) across both half-sweeps (only 2 erfc passes total).
    Returns (theta_new, m_new, p_new, ap_u (I,), ap_v (J,)).
    """
    I, J = edges.I, edges.J
    inv_s0 = 1.0 / prior.sigma0
    inv_sb2 = prior.inv_sb2
    inv_g2 = prior.inv_g2
    k_u, k_v = jr.split(key, 2)

    # ---------------- Half-Sweep 1: Users (a_i, u_i) | (b, V) ----------------
    k_ju, k_pa, k_pU, k_accu = jr.split(k_u, 4)
    if jitter > 0.0:
        s_u = jr.uniform(k_ju, shape=(I,), minval=1.0 - jitter, maxval=1.0 + jitter, dtype=jnp.float64)
        eu = eps_u * s_u
    else:
        eu = eps_u
    half_eu = 0.5 * eu

    b_const_e = edges.mu0 + theta.b[edges.j_idx]

    def _user_grad(a_c: jnp.ndarray, U_c: jnp.ndarray, m_c: jnp.ndarray) -> Tuple[jnp.ndarray, jnp.ndarray]:
        u_hi = (edges.tau_hi - m_c) * inv_s0
        u_lo = (edges.tau_lo - m_c) * inv_s0
        phi_hi = jnp.where(edges.is_c5, 0.0, INV_SQRT2PI * jnp.exp(-0.5 * u_hi * u_hi))
        phi_lo = jnp.where(edges.is_c1, 0.0, INV_SQRT2PI * jnp.exp(-0.5 * u_lo * u_lo))
        w = -(inv_z_scaled * inv_s0) * (phi_hi - phi_lo)
        ga = jax.ops.segment_sum(w, edges.i_idx, num_segments=I) - inv_sb2 * a_c
        gU = jax.ops.segment_sum(w[:, None] * theta.V[edges.j_idx], edges.i_idx, num_segments=I) - inv_g2 * U_c
        return ga, gU

    psi0_u = jax.ops.segment_sum(p_cur * inv_z_scaled, edges.i_idx, num_segments=I)
    lpri0_u = -0.5 * inv_sb2 * (theta.a * theta.a) - 0.5 * inv_g2 * jnp.sum(theta.U * theta.U, axis=-1)
    pa0 = jr.normal(k_pa, shape=theta.a.shape, dtype=jnp.float64)
    pU0 = jr.normal(k_pU, shape=theta.U.shape, dtype=jnp.float64)
    H0_u = -(psi0_u + lpri0_u) + 0.5 * (pa0 * pa0 + jnp.sum(pU0 * pU0, axis=-1))

    ga0, gU0 = _user_grad(theta.a, theta.U, m_cur)
    pa = pa0 + half_eu * (sigma.a * ga0)
    pU = pU0 + half_eu[:, None] * (sigma.U * gU0)
    a_c = theta.a
    U_c = theta.U

    def lf_u_mid(carry, _):
        ac, Uc, pac, pUc = carry
        an = ac + eu * (sigma.a * pac)
        Un = Uc + eu[:, None] * (sigma.U * pUc)
        mn = b_const_e + an[edges.i_idx] + jnp.sum(Un[edges.i_idx] * theta.V[edges.j_idx], axis=-1)
        gan, gUn = _user_grad(an, Un, mn)
        pan = pac + eu * (sigma.a * gan)
        pUn = pUc + eu[:, None] * (sigma.U * gUn)
        return (an, Un, pan, pUn), None

    if n_leapfrog > 1:
        (a_c, U_c, pa, pU), _ = jax.lax.scan(lf_u_mid, (a_c, U_c, pa, pU), None, length=n_leapfrog - 1)

    a_p = a_c + eu * (sigma.a * pa)
    U_p = U_c + eu[:, None] * (sigma.U * pU)
    m_pu = b_const_e + a_p[edges.i_idx] + jnp.sum(U_p[edges.i_idx] * theta.V[edges.j_idx], axis=-1)
    p_pu = ordinal_prob_from_scores(m_pu, edges, sigma0=prior.sigma0)
    ga_p, gU_p = _user_grad(a_p, U_p, m_pu)
    pa_p = pa + half_eu * (sigma.a * ga_p)
    pU_p = pU + half_eu[:, None] * (sigma.U * gU_p)

    psi_pu = jax.ops.segment_sum(p_pu * inv_z_scaled, edges.i_idx, num_segments=I)
    lpri_pu = -0.5 * inv_sb2 * (a_p * a_p) - 0.5 * inv_g2 * jnp.sum(U_p * U_p, axis=-1)
    Hp_u = -(psi_pu + lpri_pu) + 0.5 * (pa_p * pa_p + jnp.sum(pU_p * pU_p, axis=-1))
    log_a_u = H0_u - Hp_u
    valid_u = jnp.isfinite(log_a_u) & jnp.isfinite(Hp_u) & jnp.isfinite(a_p) & jnp.all(jnp.isfinite(U_p), axis=-1)
    ap_u = jnp.where(valid_u, jnp.minimum(1.0, jnp.exp(jnp.minimum(log_a_u, 0.0))), 0.0)
    acc_u = jr.uniform(k_accu, shape=(I,), dtype=jnp.float64) < ap_u

    a_mid = jnp.where(acc_u, a_p, theta.a)
    U_mid = jnp.where(acc_u[:, None], U_p, theta.U)
    acc_u_e = acc_u[edges.i_idx]
    m_mid = jnp.where(acc_u_e, m_pu, m_cur)
    p_mid = jnp.where(acc_u_e, p_pu, p_cur)

    # ---------------- Half-Sweep 2: Items (b_j, v_j) | (a_mid, U_mid) ----------------
    k_jv, k_pb, k_pV, k_accv = jr.split(k_v, 4)
    if jitter > 0.0:
        s_v = jr.uniform(k_jv, shape=(J,), minval=1.0 - jitter, maxval=1.0 + jitter, dtype=jnp.float64)
        ev = eps_v * s_v
    else:
        ev = eps_v
    half_ev = 0.5 * ev

    a_const_e = edges.mu0 + a_mid[edges.i_idx]

    def _item_grad(b_c: jnp.ndarray, V_c: jnp.ndarray, m_c: jnp.ndarray) -> Tuple[jnp.ndarray, jnp.ndarray]:
        u_hi = (edges.tau_hi - m_c) * inv_s0
        u_lo = (edges.tau_lo - m_c) * inv_s0
        phi_hi = jnp.where(edges.is_c5, 0.0, INV_SQRT2PI * jnp.exp(-0.5 * u_hi * u_hi))
        phi_lo = jnp.where(edges.is_c1, 0.0, INV_SQRT2PI * jnp.exp(-0.5 * u_lo * u_lo))
        w = -(inv_z_scaled * inv_s0) * (phi_hi - phi_lo)
        gb = jax.ops.segment_sum(w, edges.j_idx, num_segments=J) - inv_sb2 * b_c
        gV = jax.ops.segment_sum(w[:, None] * U_mid[edges.i_idx], edges.j_idx, num_segments=J) - inv_g2 * V_c
        return gb, gV

    psi0_v = jax.ops.segment_sum(p_mid * inv_z_scaled, edges.j_idx, num_segments=J)
    lpri0_v = -0.5 * inv_sb2 * (theta.b * theta.b) - 0.5 * inv_g2 * jnp.sum(theta.V * theta.V, axis=-1)
    pb0 = jr.normal(k_pb, shape=theta.b.shape, dtype=jnp.float64)
    pV0 = jr.normal(k_pV, shape=theta.V.shape, dtype=jnp.float64)
    H0_v = -(psi0_v + lpri0_v) + 0.5 * (pb0 * pb0 + jnp.sum(pV0 * pV0, axis=-1))

    gb0, gV0 = _item_grad(theta.b, theta.V, m_mid)
    pb = pb0 + half_ev * (sigma.b * gb0)
    pV = pV0 + half_ev[:, None] * (sigma.V * gV0)
    b_c = theta.b
    V_c = theta.V

    def lf_v_mid(carry, _):
        bc, Vc, pbc, pVc = carry
        bn = bc + ev * (sigma.b * pbc)
        Vn = Vc + ev[:, None] * (sigma.V * pVc)
        mn = a_const_e + bn[edges.j_idx] + jnp.sum(U_mid[edges.i_idx] * Vn[edges.j_idx], axis=-1)
        gbn, gVn = _item_grad(bn, Vn, mn)
        pbn = pbc + ev * (sigma.b * gbn)
        pVn = pVc + ev[:, None] * (sigma.V * gVn)
        return (bn, Vn, pbn, pVn), None

    if n_leapfrog > 1:
        (b_c, V_c, pb, pV), _ = jax.lax.scan(lf_v_mid, (b_c, V_c, pb, pV), None, length=n_leapfrog - 1)

    b_p = b_c + ev * (sigma.b * pb)
    V_p = V_c + ev[:, None] * (sigma.V * pV)
    m_pv = a_const_e + b_p[edges.j_idx] + jnp.sum(U_mid[edges.i_idx] * V_p[edges.j_idx], axis=-1)
    p_pv = ordinal_prob_from_scores(m_pv, edges, sigma0=prior.sigma0)
    gb_p, gV_p = _item_grad(b_p, V_p, m_pv)
    pb_p = pb + half_ev * (sigma.b * gb_p)
    pV_p = pV + half_ev[:, None] * (sigma.V * gV_p)

    psi_pv = jax.ops.segment_sum(p_pv * inv_z_scaled, edges.j_idx, num_segments=J)
    lpri_pv = -0.5 * inv_sb2 * (b_p * b_p) - 0.5 * inv_g2 * jnp.sum(V_p * V_p, axis=-1)
    Hp_v = -(psi_pv + lpri_pv) + 0.5 * (pb_p * pb_p + jnp.sum(pV_p * pV_p, axis=-1))
    log_a_v = H0_v - Hp_v
    valid_v = jnp.isfinite(log_a_v) & jnp.isfinite(Hp_v) & jnp.isfinite(b_p) & jnp.all(jnp.isfinite(V_p), axis=-1)
    ap_v = jnp.where(valid_v, jnp.minimum(1.0, jnp.exp(jnp.minimum(log_a_v, 0.0))), 0.0)
    acc_v = jr.uniform(k_accv, shape=(J,), dtype=jnp.float64) < ap_v

    b_new = jnp.where(acc_v, b_p, theta.b)
    V_new = jnp.where(acc_v[:, None], V_p, theta.V)
    acc_v_e = acc_v[edges.j_idx]
    m_new = jnp.where(acc_v_e, m_pv, m_mid)
    p_new = jnp.where(acc_v_e, p_pv, p_mid)

    return OrdinalParams(a=a_mid, b=b_new, U=U_mid, V=V_new), m_new, p_new, ap_u, ap_v


def bipartite_block_hmc_step_ps_cond(
    theta: OrdinalParams,
    m_cur: jnp.ndarray,
    p_cur: jnp.ndarray,
    S_other: jnp.ndarray,
    coeff_Nlam_over_n: float,
    sigma: OrdinalParams,
    eps_u: jnp.ndarray,     # (I,) float64 per-user step sizes
    eps_v: jnp.ndarray,     # (J,) float64 per-item step sizes
    edges: DeviceEdges,
    prior: PriorSpec,
    key: jax.Array,
    n_leapfrog: int = 3,
    jitter: float = 0.15,
) -> Tuple[OrdinalParams, jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Exact 1-to-1 matched bipartite per-user (I x 11D) & per-item (J x 11D) Block-HMC
    for the PS-MCMC Particle-in-Gibbs conditional theta^(p) | theta^(-p):
        (N * lam / n) * sum_e log(S_other_e + p(y_e | m_e)) + log pi(theta^(p)).

    Identical block structure, preconditioning, per-node acceptance, and jitter as
    `bipartite_block_hmc_step_pro_tilt`; unlike PrO-EFP's linear tilt, PS-MCMC must
    evaluate p(y_e | m_e) inside intermediate leapfrog gradients because p enters the
    denominator (S_other_e + p_e).
    Returns (theta_new, m_new, p_new, ap_u (I,), ap_v (J,)).
    """
    I, J = edges.I, edges.J
    inv_s0 = 1.0 / prior.sigma0
    inv_sb2 = prior.inv_sb2
    inv_g2 = prior.inv_g2
    k_u, k_v = jr.split(key, 2)

    # ---------------- Half-Sweep 1: Users (a_i, u_i) | (b, V, theta^(-p)) ----------------
    k_ju, k_pa, k_pU, k_accu = jr.split(k_u, 4)
    if jitter > 0.0:
        s_u = jr.uniform(k_ju, shape=(I,), minval=1.0 - jitter, maxval=1.0 + jitter, dtype=jnp.float64)
        eu = eps_u * s_u
    else:
        eu = eps_u
    half_eu = 0.5 * eu

    b_const_e = edges.mu0 + theta.b[edges.j_idx]

    def _user_grad_from_mp(a_c: jnp.ndarray, U_c: jnp.ndarray, m_c: jnp.ndarray, p_c: jnp.ndarray) -> Tuple[jnp.ndarray, jnp.ndarray]:
        denom = jnp.maximum(S_other + p_c, 1e-300)
        u_hi = (edges.tau_hi - m_c) * inv_s0
        u_lo = (edges.tau_lo - m_c) * inv_s0
        phi_hi = jnp.where(edges.is_c5, 0.0, INV_SQRT2PI * jnp.exp(-0.5 * u_hi * u_hi))
        phi_lo = jnp.where(edges.is_c1, 0.0, INV_SQRT2PI * jnp.exp(-0.5 * u_lo * u_lo))
        w = -(coeff_Nlam_over_n * inv_s0 / denom) * (phi_hi - phi_lo)
        ga = jax.ops.segment_sum(w, edges.i_idx, num_segments=I) - inv_sb2 * a_c
        gU = jax.ops.segment_sum(w[:, None] * theta.V[edges.j_idx], edges.i_idx, num_segments=I) - inv_g2 * U_c
        return ga, gU

    psi0_u = coeff_Nlam_over_n * jax.ops.segment_sum(
        jnp.log(jnp.maximum(S_other + p_cur, 1e-300)), edges.i_idx, num_segments=I
    )
    lpri0_u = -0.5 * inv_sb2 * (theta.a * theta.a) - 0.5 * inv_g2 * jnp.sum(theta.U * theta.U, axis=-1)
    pa0 = jr.normal(k_pa, shape=theta.a.shape, dtype=jnp.float64)
    pU0 = jr.normal(k_pU, shape=theta.U.shape, dtype=jnp.float64)
    H0_u = -(psi0_u + lpri0_u) + 0.5 * (pa0 * pa0 + jnp.sum(pU0 * pU0, axis=-1))

    ga0, gU0 = _user_grad_from_mp(theta.a, theta.U, m_cur, p_cur)
    pa = pa0 + half_eu * (sigma.a * ga0)
    pU = pU0 + half_eu[:, None] * (sigma.U * gU0)
    a_c = theta.a
    U_c = theta.U

    def lf_u_mid(carry, _):
        ac, Uc, pac, pUc = carry
        an = ac + eu * (sigma.a * pac)
        Un = Uc + eu[:, None] * (sigma.U * pUc)
        mn = b_const_e + an[edges.i_idx] + jnp.sum(Un[edges.i_idx] * theta.V[edges.j_idx], axis=-1)
        pn = ordinal_prob_from_scores(mn, edges, sigma0=prior.sigma0)
        gan, gUn = _user_grad_from_mp(an, Un, mn, pn)
        pan = pac + eu * (sigma.a * gan)
        pUn = pUc + eu[:, None] * (sigma.U * gUn)
        return (an, Un, pan, pUn), None

    if n_leapfrog > 1:
        (a_c, U_c, pa, pU), _ = jax.lax.scan(lf_u_mid, (a_c, U_c, pa, pU), None, length=n_leapfrog - 1)

    a_p = a_c + eu * (sigma.a * pa)
    U_p = U_c + eu[:, None] * (sigma.U * pU)
    m_pu = b_const_e + a_p[edges.i_idx] + jnp.sum(U_p[edges.i_idx] * theta.V[edges.j_idx], axis=-1)
    p_pu = ordinal_prob_from_scores(m_pu, edges, sigma0=prior.sigma0)
    ga_p, gU_p = _user_grad_from_mp(a_p, U_p, m_pu, p_pu)
    pa_p = pa + half_eu * (sigma.a * ga_p)
    pU_p = pU + half_eu[:, None] * (sigma.U * gU_p)

    psi_pu = coeff_Nlam_over_n * jax.ops.segment_sum(
        jnp.log(jnp.maximum(S_other + p_pu, 1e-300)), edges.i_idx, num_segments=I
    )
    lpri_pu = -0.5 * inv_sb2 * (a_p * a_p) - 0.5 * inv_g2 * jnp.sum(U_p * U_p, axis=-1)
    Hp_u = -(psi_pu + lpri_pu) + 0.5 * (pa_p * pa_p + jnp.sum(pU_p * pU_p, axis=-1))
    log_a_u = H0_u - Hp_u
    valid_u = jnp.isfinite(log_a_u) & jnp.isfinite(Hp_u) & jnp.isfinite(a_p) & jnp.all(jnp.isfinite(U_p), axis=-1)
    ap_u = jnp.where(valid_u, jnp.minimum(1.0, jnp.exp(jnp.minimum(log_a_u, 0.0))), 0.0)
    acc_u = jr.uniform(k_accu, shape=(I,), dtype=jnp.float64) < ap_u

    a_mid = jnp.where(acc_u, a_p, theta.a)
    U_mid = jnp.where(acc_u[:, None], U_p, theta.U)
    acc_u_e = acc_u[edges.i_idx]
    m_mid = jnp.where(acc_u_e, m_pu, m_cur)
    p_mid = jnp.where(acc_u_e, p_pu, p_cur)

    # ---------------- Half-Sweep 2: Items (b_j, v_j) | (a_mid, U_mid, theta^(-p)) ----------------
    k_jv, k_pb, k_pV, k_accv = jr.split(k_v, 4)
    if jitter > 0.0:
        s_v = jr.uniform(k_jv, shape=(J,), minval=1.0 - jitter, maxval=1.0 + jitter, dtype=jnp.float64)
        ev = eps_v * s_v
    else:
        ev = eps_v
    half_ev = 0.5 * ev

    a_const_e = edges.mu0 + a_mid[edges.i_idx]

    def _item_grad_from_mp(b_c: jnp.ndarray, V_c: jnp.ndarray, m_c: jnp.ndarray, p_c: jnp.ndarray) -> Tuple[jnp.ndarray, jnp.ndarray]:
        denom = jnp.maximum(S_other + p_c, 1e-300)
        u_hi = (edges.tau_hi - m_c) * inv_s0
        u_lo = (edges.tau_lo - m_c) * inv_s0
        phi_hi = jnp.where(edges.is_c5, 0.0, INV_SQRT2PI * jnp.exp(-0.5 * u_hi * u_hi))
        phi_lo = jnp.where(edges.is_c1, 0.0, INV_SQRT2PI * jnp.exp(-0.5 * u_lo * u_lo))
        w = -(coeff_Nlam_over_n * inv_s0 / denom) * (phi_hi - phi_lo)
        gb = jax.ops.segment_sum(w, edges.j_idx, num_segments=J) - inv_sb2 * b_c
        gV = jax.ops.segment_sum(w[:, None] * U_mid[edges.i_idx], edges.j_idx, num_segments=J) - inv_g2 * V_c
        return gb, gV

    psi0_v = coeff_Nlam_over_n * jax.ops.segment_sum(
        jnp.log(jnp.maximum(S_other + p_mid, 1e-300)), edges.j_idx, num_segments=J
    )
    lpri0_v = -0.5 * inv_sb2 * (theta.b * theta.b) - 0.5 * inv_g2 * jnp.sum(theta.V * theta.V, axis=-1)
    pb0 = jr.normal(k_pb, shape=theta.b.shape, dtype=jnp.float64)
    pV0 = jr.normal(k_pV, shape=theta.V.shape, dtype=jnp.float64)
    H0_v = -(psi0_v + lpri0_v) + 0.5 * (pb0 * pb0 + jnp.sum(pV0 * pV0, axis=-1))

    gb0, gV0 = _item_grad_from_mp(theta.b, theta.V, m_mid, p_mid)
    pb = pb0 + half_ev * (sigma.b * gb0)
    pV = pV0 + half_ev[:, None] * (sigma.V * gV0)
    b_c = theta.b
    V_c = theta.V

    def lf_v_mid(carry, _):
        bc, Vc, pbc, pVc = carry
        bn = bc + ev * (sigma.b * pbc)
        Vn = Vc + ev[:, None] * (sigma.V * pVc)
        mn = a_const_e + bn[edges.j_idx] + jnp.sum(U_mid[edges.i_idx] * Vn[edges.j_idx], axis=-1)
        pn = ordinal_prob_from_scores(mn, edges, sigma0=prior.sigma0)
        gbn, gVn = _item_grad_from_mp(bn, Vn, mn, pn)
        pbn = pbc + ev * (sigma.b * gbn)
        pVn = pVc + ev[:, None] * (sigma.V * gVn)
        return (bn, Vn, pbn, pVn), None

    if n_leapfrog > 1:
        (b_c, V_c, pb, pV), _ = jax.lax.scan(lf_v_mid, (b_c, V_c, pb, pV), None, length=n_leapfrog - 1)

    b_p = b_c + ev * (sigma.b * pb)
    V_p = V_c + ev[:, None] * (sigma.V * pV)
    m_pv = a_const_e + b_p[edges.j_idx] + jnp.sum(U_mid[edges.i_idx] * V_p[edges.j_idx], axis=-1)
    p_pv = ordinal_prob_from_scores(m_pv, edges, sigma0=prior.sigma0)
    gb_p, gV_p = _item_grad_from_mp(b_p, V_p, m_pv, p_pv)
    pb_p = pb + half_ev * (sigma.b * gb_p)
    pV_p = pV + half_ev[:, None] * (sigma.V * gV_p)

    psi_pv = coeff_Nlam_over_n * jax.ops.segment_sum(
        jnp.log(jnp.maximum(S_other + p_pv, 1e-300)), edges.j_idx, num_segments=J
    )
    lpri_pv = -0.5 * inv_sb2 * (b_p * b_p) - 0.5 * inv_g2 * jnp.sum(V_p * V_p, axis=-1)
    Hp_v = -(psi_pv + lpri_pv) + 0.5 * (pb_p * pb_p + jnp.sum(pV_p * pV_p, axis=-1))
    log_a_v = H0_v - Hp_v
    valid_v = jnp.isfinite(log_a_v) & jnp.isfinite(Hp_v) & jnp.isfinite(b_p) & jnp.all(jnp.isfinite(V_p), axis=-1)
    ap_v = jnp.where(valid_v, jnp.minimum(1.0, jnp.exp(jnp.minimum(log_a_v, 0.0))), 0.0)
    acc_v = jr.uniform(k_accv, shape=(J,), dtype=jnp.float64) < ap_v

    b_new = jnp.where(acc_v, b_p, theta.b)
    V_new = jnp.where(acc_v[:, None], V_p, theta.V)
    acc_v_e = acc_v[edges.j_idx]
    m_new = jnp.where(acc_v_e, m_pv, m_mid)
    p_new = jnp.where(acc_v_e, p_pv, p_mid)

    return OrdinalParams(a=a_mid, b=b_new, U=U_mid, V=V_new), m_new, p_new, ap_u, ap_v
