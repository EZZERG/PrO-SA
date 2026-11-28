"""Ordinal-BPMF statistical model, branch-safe float64 likelihoods, MAP L-BFGS, curvature metric,
and exact extreme-tail float64 truncated normal sampler."""

from __future__ import annotations

from dataclasses import dataclass
import math
import time
from typing import Any, Dict, NamedTuple, Optional, Tuple

import numpy as np
from scipy.optimize import minimize

from pro_efp.movielens import configure_jax_movielens

configure_jax_movielens()

import jax
import jax.numpy as jnp
import jax.random as jr
from jax.scipy.special import erfc, log_ndtr, ndtri

from pro_efp.movielens.data import MovieLensDataset


INV_SQRT2 = 1.0 / math.sqrt(2.0)
INV_SQRT2PI = 1.0 / math.sqrt(2.0 * math.pi)
LOG_INV_SQRT2PI = -0.5 * math.log(2.0 * math.pi)
DEFAULT_CUTPOINTS = (1.5, 2.5, 3.5, 4.5)
DEFAULT_SIGMA0 = 0.80


class OrdinalParams(NamedTuple):
    """Parameter state theta = (a, b, U, V) in IEEE float64."""

    a: jnp.ndarray  # (I,)
    b: jnp.ndarray  # (J,)
    U: jnp.ndarray  # (I, D)
    V: jnp.ndarray  # (J, D)


class PriorSpec(NamedTuple):
    """Variance-matched Gaussian prior Pi (§2.1)."""

    rank: int
    sigma_b: float
    sigma_lat: float
    sigma0: float = DEFAULT_SIGMA0
    tau1: float = 1.5
    tau2: float = 2.5
    tau3: float = 3.5
    tau4: float = 4.5

    @property
    def gamma2(self) -> float:
        return (self.sigma_lat ** 2) / math.sqrt(float(self.rank))

    @property
    def gamma(self) -> float:
        return math.sqrt(self.gamma2)

    @property
    def inv_sb2(self) -> float:
        return 1.0 / (self.sigma_b ** 2)

    @property
    def inv_g2(self) -> float:
        return 1.0 / self.gamma2


class DeviceEdges(NamedTuple):
    """Precomputed edge tensors on GPU for fast sparse evaluation."""

    I: int
    J: int
    n: int
    mu0: float
    i_idx: jnp.ndarray    # (n,) int32
    j_idx: jnp.ndarray    # (n,) int32
    y_int: jnp.ndarray    # (n,) int32 in {1..5}
    tau_lo: jnp.ndarray   # (n,) float64 (finite dummy at c=1)
    tau_hi: jnp.ndarray   # (n,) float64 (finite dummy at c=5)
    is_c1: jnp.ndarray    # (n,) bool
    is_c5: jnp.ndarray    # (n,) bool
    is_c15: jnp.ndarray   # (n,) bool (c==1 | c==5)


def make_device_edges(
    i_np: np.ndarray,
    j_np: np.ndarray,
    y_np: np.ndarray,
    I: int,
    J: int,
    mu0: float,
    cutpoints: Tuple[float, float, float, float] = DEFAULT_CUTPOINTS,
) -> DeviceEdges:
    """Create GPU edge bundle with precomputed cutpoint bounds (NaN-free)."""
    t1, t2, t3, t4 = cutpoints
    lo_tbl = np.array([0.0, t1, t2, t3, t4], dtype=np.float64)
    hi_tbl = np.array([t1, t2, t3, t4, 0.0], dtype=np.float64)
    y0 = np.asarray(y_np, dtype=np.int32) - 1
    is_c1_np = y_np == 1
    is_c5_np = y_np == 5
    return DeviceEdges(
        I=int(I),
        J=int(J),
        n=int(len(y_np)),
        mu0=float(mu0),
        i_idx=jnp.asarray(i_np, dtype=jnp.int32),
        j_idx=jnp.asarray(j_np, dtype=jnp.int32),
        y_int=jnp.asarray(y_np, dtype=jnp.int32),
        tau_lo=jnp.asarray(lo_tbl[y0], dtype=jnp.float64),
        tau_hi=jnp.asarray(hi_tbl[y0], dtype=jnp.float64),
        is_c1=jnp.asarray(is_c1_np),
        is_c5=jnp.asarray(is_c5_np),
        is_c15=jnp.asarray(is_c1_np | is_c5_np),
    )


def build_train_val_test_edges(ds: MovieLensDataset) -> Tuple[DeviceEdges, DeviceEdges, DeviceEdges]:
    tr = make_device_edges(ds.train_i, ds.train_j, ds.train_y, ds.I, ds.J, ds.mu0)
    va = make_device_edges(ds.val_i, ds.val_j, ds.val_y, ds.I, ds.J, ds.mu0)
    te = make_device_edges(ds.test_i, ds.test_j, ds.test_y, ds.I, ds.J, ds.mu0)
    return tr, va, te


# ---------------------------------------------------------------------------
# Branch-Safe Float64 Ordinal Probit Evaluation (§2.1)
# ---------------------------------------------------------------------------


def latent_scores(theta: OrdinalParams, edges: DeviceEdges) -> jnp.ndarray:
    """Compute m_e = mu0 + a_{i_e} + b_{j_e} + u_{i_e}^T v_{j_e} in IEEE float64."""
    return (
        edges.mu0
        + theta.a[edges.i_idx]
        + theta.b[edges.j_idx]
        + jnp.sum(theta.U[edges.i_idx] * theta.V[edges.j_idx], axis=-1)
    )


def ordinal_prob_from_scores(
    m: jnp.ndarray,
    edges: DeviceEdges,
    sigma0: float = DEFAULT_SIGMA0,
) -> jnp.ndarray:
    """Exact branch-safe float64 evaluation of p_theta(y_e = c) = Phi(u^+) - Phi(u^-) (§2.1).

    Uses exactly 2 erfc calls per edge:
      - c = 1:        0.5 * erfc(-u^+ / sqrt(2))
      - c = 5:        0.5 * erfc( u^- / sqrt(2))
      - c in {2,3,4}: 0.5 * (erfc(u^-/sqrt(2)) - erfc(u^+/sqrt(2)))   if u^- > 0
                      0.5 * (erfc(-u^+/sqrt(2)) - erfc(-u^-/sqrt(2))) otherwise.
    """
    inv_s0 = 1.0 / sigma0
    u_hi = (edges.tau_hi - m) * inv_s0
    u_lo = (edges.tau_lo - m) * inv_s0
    flip = ((u_lo > 0.0) & (~edges.is_c1)) | edges.is_c5
    arg1 = jnp.where(flip, u_lo, -u_hi) * INV_SQRT2
    arg2 = jnp.where(flip, u_hi, -u_lo) * INV_SQRT2
    e1 = erfc(arg1)
    e2 = jnp.where(edges.is_c15, 0.0, erfc(arg2))
    return jnp.maximum(0.5 * (e1 - e2), 0.0)


def ordinal_prob_dynamic_cuts(
    m: jnp.ndarray,
    y_int: jnp.ndarray,
    sigma_eps: jnp.ndarray,
    tau1: jnp.ndarray,
    tau4: jnp.ndarray,
    tau2: float = 2.5,
    tau3: float = 3.5,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Branch-safe float64 p and log_p with dynamic (sigma_eps, tau1, tau4) for Bayes-10-Flex."""
    lo_tbl = jnp.array([0.0, tau1, tau2, tau3, tau4], dtype=jnp.float64)
    hi_tbl = jnp.array([tau1, tau2, tau3, tau4, 0.0], dtype=jnp.float64)
    y0 = y_int - 1
    is_c1 = y_int == 1
    is_c5 = y_int == 5
    is_c15 = is_c1 | is_c5
    inv_s = 1.0 / sigma_eps
    u_hi = (hi_tbl[y0] - m) * inv_s
    u_lo = (lo_tbl[y0] - m) * inv_s
    return _ordinal_prob_and_logp_core(u_lo, u_hi, is_c1, is_c5, is_c15)


def _ordinal_prob_and_logp_core(
    u_lo: jnp.ndarray,
    u_hi: jnp.ndarray,
    is_c1: jnp.ndarray,
    is_c5: jnp.ndarray,
    is_c15: jnp.ndarray,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Compute exact (p, log_p) with full tail accuracy down to |u| > 40."""
    flip = ((u_lo > 0.0) & (~is_c1)) | is_c5
    arg1 = jnp.where(flip, u_lo, -u_hi) * INV_SQRT2
    arg2 = jnp.where(flip, u_hi, -u_lo) * INV_SQRT2
    e1 = erfc(arg1)
    e2 = jnp.where(is_c15, 0.0, erfc(arg2))
    p = jnp.maximum(0.5 * (e1 - e2), 0.0)

    # Exact tail-safe log_p
    lp_c1 = log_ndtr(u_hi)
    lp_c5 = log_ndtr(-u_lo)

    # For c in {2,3,4}:
    # If u_lo > 0: log(Phi(-u_lo) - Phi(-u_hi)) = log_ndtr(-u_lo) + log(-expm1(log_ndtr(-u_hi) - log_ndtr(-u_lo)))
    # If u_hi < 0: log(Phi(u_hi) - Phi(u_lo)) = log_ndtr(u_hi) + log(-expm1(log_ndtr(u_lo) - log_ndtr(u_hi)))
    # Else (u_lo <= 0 <= u_hi): p is O(1), log(p) is exact!
    safe_hi = jnp.where(is_c5, 1.0, u_hi)
    safe_lo = jnp.where(is_c1, -1.0, u_lo)

    a_pos = log_ndtr(-safe_lo)
    b_pos = log_ndtr(-safe_hi)
    diff_pos = jnp.minimum(b_pos - a_pos, -1e-15)
    lp_mid_pos = a_pos + jnp.log(-jnp.expm1(diff_pos))

    a_neg = log_ndtr(safe_hi)
    b_neg = log_ndtr(safe_lo)
    diff_neg = jnp.minimum(b_neg - a_neg, -1e-15)
    lp_mid_neg = a_neg + jnp.log(-jnp.expm1(diff_neg))

    lp_mid_cen = jnp.log(jnp.maximum(p, 1e-300))
    lp_mid = jnp.where(safe_lo > 0.0, lp_mid_pos, jnp.where(safe_hi < 0.0, lp_mid_neg, lp_mid_cen))
    log_p = jnp.where(is_c1, lp_c1, jnp.where(is_c5, lp_c5, lp_mid))
    return p, log_p


def ordinal_logp_and_dlogp_dm(
    m: jnp.ndarray,
    edges: DeviceEdges,
    sigma0: float = DEFAULT_SIGMA0,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Exact tail-safe (log p(y_e | m_e), d log p / d m_e) for MAP and Tempered-Bayes."""
    inv_s0 = 1.0 / sigma0
    u_hi = (edges.tau_hi - m) * inv_s0
    u_lo = (edges.tau_lo - m) * inv_s0
    p, log_p = _ordinal_prob_and_logp_core(u_lo, u_hi, edges.is_c1, edges.is_c5, edges.is_c15)

    # Regular branch (when p > 1e-12, direct ratio is exact to 1e-15)
    phi_hi = jnp.where(edges.is_c5, 0.0, INV_SQRT2PI * jnp.exp(-0.5 * u_hi * u_hi))
    phi_lo = jnp.where(edges.is_c1, 0.0, INV_SQRT2PI * jnp.exp(-0.5 * u_lo * u_lo))
    dlogp_reg = -inv_s0 * (phi_hi - phi_lo) / jnp.maximum(p, 1e-300)

    # Asymptotic / log-space Mills-ratio branch for extreme tails (p <= 1e-12)
    lphi_hi = LOG_INV_SQRT2PI - 0.5 * u_hi * u_hi
    lphi_lo = LOG_INV_SQRT2PI - 0.5 * u_lo * u_lo
    # c = 1 (tail u_hi << 0): -inv_s0 * exp(lphi_hi - log_p)
    d_c1_tail = -inv_s0 * jnp.exp(jnp.clip(lphi_hi - log_p, -700.0, 50.0))
    # c = 5 (tail u_lo >> 0): +inv_s0 * exp(lphi_lo - log_p)
    d_c5_tail = inv_s0 * jnp.exp(jnp.clip(lphi_lo - log_p, -700.0, 50.0))
    # c in {2,3,4}:
    # u_lo > 0 tail: +inv_s0 * exp(lphi_lo - log_p) * (1 - exp(lphi_hi - lphi_lo))
    d_mid_pos = inv_s0 * jnp.exp(jnp.clip(lphi_lo - log_p, -700.0, 50.0)) * (-jnp.expm1(jnp.minimum(lphi_hi - lphi_lo, 0.0)))
    # u_hi < 0 tail: -inv_s0 * exp(lphi_hi - log_p) * (1 - exp(lphi_lo - lphi_hi))
    d_mid_neg = -inv_s0 * jnp.exp(jnp.clip(lphi_hi - log_p, -700.0, 50.0)) * (-jnp.expm1(jnp.minimum(lphi_lo - lphi_hi, 0.0)))
    d_mid_tail = jnp.where(u_lo > 0.0, d_mid_pos, d_mid_neg)
    d_tail = jnp.where(edges.is_c1, d_c1_tail, jnp.where(edges.is_c5, d_c5_tail, d_mid_tail))

    dlogp = jnp.where(p > 1e-12, dlogp_reg, d_tail)
    return log_p, dlogp


def ordinal_all_class_probs(
    m: jnp.ndarray,
    sigma0: float = DEFAULT_SIGMA0,
    tau1: float = 1.5,
    tau2: float = 2.5,
    tau3: float = 3.5,
    tau4: float = 4.5,
) -> jnp.ndarray:
    """Compute exact branch-safe (..., 5) class probability matrix P(y = c | m) for c=1..5."""
    inv_s0 = 1.0 / sigma0
    u1 = (tau1 - m) * inv_s0
    u2 = (tau2 - m) * inv_s0
    u3 = (tau3 - m) * inv_s0
    u4 = (tau4 - m) * inv_s0

    p1 = 0.5 * erfc(-u1 * INV_SQRT2)
    p5 = 0.5 * erfc(u4 * INV_SQRT2)

    def _mid(ul: jnp.ndarray, uh: jnp.ndarray) -> jnp.ndarray:
        pos = 0.5 * (erfc(ul * INV_SQRT2) - erfc(uh * INV_SQRT2))
        neg = 0.5 * (erfc(-uh * INV_SQRT2) - erfc(-ul * INV_SQRT2))
        return jnp.maximum(jnp.where(ul > 0.0, pos, neg), 0.0)

    p2 = _mid(u1, u2)
    p3 = _mid(u2, u3)
    p4 = _mid(u3, u4)
    P = jnp.stack([p1, p2, p3, p4, p5], axis=-1)
    # Normalize strictly to sum to 1 (handles tiny ~1e-16 rounding)
    return P / jnp.maximum(jnp.sum(P, axis=-1, keepdims=True), 1e-300)


# ---------------------------------------------------------------------------
# Prior & Sparse Gradient Helpers
# ---------------------------------------------------------------------------


def log_prior(theta: OrdinalParams, prior: PriorSpec) -> jnp.ndarray:
    return -0.5 * prior.inv_sb2 * (jnp.sum(theta.a * theta.a) + jnp.sum(theta.b * theta.b)) - 0.5 * prior.inv_g2 * (
        jnp.sum(theta.U * theta.U) + jnp.sum(theta.V * theta.V)
    )


def sample_prior(key: jax.Array, I: int, J: int, prior: PriorSpec, batch: Optional[int] = None) -> OrdinalParams:
    k1, k2, k3, k4 = jr.split(key, 4)
    prefix = () if batch is None else (int(batch),)
    a = jr.normal(k1, prefix + (I,), dtype=jnp.float64) * prior.sigma_b
    b = jr.normal(k2, prefix + (J,), dtype=jnp.float64) * prior.sigma_b
    U = jr.normal(k3, prefix + (I, prior.rank), dtype=jnp.float64) * prior.gamma
    V = jr.normal(k4, prefix + (J, prior.rank), dtype=jnp.float64) * prior.gamma
    return OrdinalParams(a=a, b=b, U=U, V=V)


def sparse_backprop_from_edge_weights(
    w: jnp.ndarray,
    theta: OrdinalParams,
    edges: DeviceEdges,
    prior: PriorSpec,
) -> OrdinalParams:
    """One sparse pass computing (W 1_J - sb^-2 a, W^T 1_I - sb^-2 b, W V - g^-2 U, W^T U - g^-2 V)."""
    ga = jax.ops.segment_sum(w, edges.i_idx, num_segments=edges.I) - prior.inv_sb2 * theta.a
    gb = jax.ops.segment_sum(w, edges.j_idx, num_segments=edges.J) - prior.inv_sb2 * theta.b
    gU = jax.ops.segment_sum(w[:, None] * theta.V[edges.j_idx], edges.i_idx, num_segments=edges.I) - prior.inv_g2 * theta.U
    gV = jax.ops.segment_sum(w[:, None] * theta.U[edges.i_idx], edges.j_idx, num_segments=edges.J) - prior.inv_g2 * theta.V
    return OrdinalParams(a=ga, b=gb, U=gU, V=gV)


def pro_tilt_grad_only(
    theta: OrdinalParams,
    inv_z_scaled: jnp.ndarray,  # (n,) = (tau * lam / n) / max(z_e, z_floor)
    edges: DeviceEdges,
    prior: PriorSpec,
) -> OrdinalParams:
    """Fast FP64 gradient of tau * psi_z(theta) + log pi(theta) with ZERO erfc calls!"""
    m = latent_scores(theta, edges)
    inv_s0 = 1.0 / prior.sigma0
    u_hi = (edges.tau_hi - m) * inv_s0
    u_lo = (edges.tau_lo - m) * inv_s0
    phi_hi = jnp.where(edges.is_c5, 0.0, INV_SQRT2PI * jnp.exp(-0.5 * u_hi * u_hi))
    phi_lo = jnp.where(edges.is_c1, 0.0, INV_SQRT2PI * jnp.exp(-0.5 * u_lo * u_lo))
    w = -(inv_z_scaled * inv_s0) * (phi_hi - phi_lo)
    return sparse_backprop_from_edge_weights(w, theta, edges, prior)


def pro_tilt_val_p_and_grad(
    theta: OrdinalParams,
    inv_z_scaled: jnp.ndarray,
    edges: DeviceEdges,
    prior: PriorSpec,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray, OrdinalParams]:
    """Compute (psi_scaled, log_pri, m, p, grad_log_q) in one exact FP64 pass."""
    m = latent_scores(theta, edges)
    inv_s0 = 1.0 / prior.sigma0
    u_hi = (edges.tau_hi - m) * inv_s0
    u_lo = (edges.tau_lo - m) * inv_s0
    flip = ((u_lo > 0.0) & (~edges.is_c1)) | edges.is_c5
    arg1 = jnp.where(flip, u_lo, -u_hi) * INV_SQRT2
    arg2 = jnp.where(flip, u_hi, -u_lo) * INV_SQRT2
    e1 = erfc(arg1)
    e2 = jnp.where(edges.is_c15, 0.0, erfc(arg2))
    p = jnp.maximum(0.5 * (e1 - e2), 0.0)
    psi_scaled = jnp.sum(p * inv_z_scaled)
    lpri = log_prior(theta, prior)

    phi_hi = jnp.where(edges.is_c5, 0.0, INV_SQRT2PI * jnp.exp(-0.5 * u_hi * u_hi))
    phi_lo = jnp.where(edges.is_c1, 0.0, INV_SQRT2PI * jnp.exp(-0.5 * u_lo * u_lo))
    w = -(inv_z_scaled * inv_s0) * (phi_hi - phi_lo)
    grad = sparse_backprop_from_edge_weights(w, theta, edges, prior)
    return psi_scaled, lpri, m, p, grad


def pack_params(theta: OrdinalParams) -> np.ndarray:
    return np.concatenate([
        np.asarray(theta.a, dtype=np.float64),
        np.asarray(theta.b, dtype=np.float64),
        np.asarray(theta.U, dtype=np.float64).ravel(),
        np.asarray(theta.V, dtype=np.float64).ravel(),
    ])


def unpack_params(vec: np.ndarray, I: int, J: int, D: int) -> OrdinalParams:
    o1 = I
    o2 = o1 + J
    o3 = o2 + I * D
    return OrdinalParams(
        a=jnp.asarray(vec[:o1], dtype=jnp.float64),
        b=jnp.asarray(vec[o1:o2], dtype=jnp.float64),
        U=jnp.asarray(vec[o2:o3].reshape(I, D), dtype=jnp.float64),
        V=jnp.asarray(vec[o3:].reshape(J, D), dtype=jnp.float64),
    )


# ---------------------------------------------------------------------------
# Phase-0 MAP L-BFGS Solver & Exact Within-Mode Curvature Metric (§0.2, §3.1)
# ---------------------------------------------------------------------------


def fit_map_lbfgs(
    train_edges: DeviceEdges,
    val_edges: DeviceEdges,
    prior: PriorSpec,
    seed: int = 0,
    maxiter: int = 400,
    init_scale: float = 0.08,
) -> Dict[str, Any]:
    """Fit MAP point estimate of Ordinal-BPMF via L-BFGS-B in strict IEEE float64."""
    t0 = time.perf_counter()
    I, J, D = train_edges.I, train_edges.J, prior.rank

    @jax.jit
    def neg_log_post_and_grad(vec: jnp.ndarray) -> Tuple[jnp.ndarray, jnp.ndarray]:
        o1, o2, o3 = I, I + J, I + J + I * D
        th = OrdinalParams(
            a=vec[:o1],
            b=vec[o1:o2],
            U=vec[o2:o3].reshape(I, D),
            V=vec[o3:].reshape(J, D),
        )
        m = latent_scores(th, train_edges)
        log_p, dlogp = ordinal_logp_and_dlogp_dm(m, train_edges, sigma0=prior.sigma0)
        lpost = jnp.sum(log_p) + log_prior(th, prior)
        g = sparse_backprop_from_edge_weights(dlogp, th, train_edges, prior)
        g_vec = jnp.concatenate([g.a, g.b, g.U.ravel(), g.V.ravel()])
        # Scale objective by 1/n_train for clean L-BFGS step conditioning
        inv_n = 1.0 / float(train_edges.n)
        return -lpost * inv_n, -g_vec * inv_n

    @jax.jit
    def eval_edges_nll(theta: OrdinalParams, edges: DeviceEdges) -> Tuple[jnp.ndarray, jnp.ndarray]:
        m = latent_scores(theta, edges)
        P = ordinal_all_class_probs(m, sigma0=prior.sigma0)
        log_p, _ = ordinal_logp_and_dlogp_dm(m, edges, sigma0=prior.sigma0)
        return -jnp.mean(log_p), P

    # Deterministic small symmetry-breaking initialization
    rng = np.random.default_rng(50_000 + int(seed))
    x0 = np.concatenate([
        np.zeros(I, dtype=np.float64),
        np.zeros(J, dtype=np.float64),
        rng.normal(0.0, init_scale, size=I * D),
        rng.normal(0.0, init_scale, size=J * D),
    ])

    def fg_scipy(x: np.ndarray) -> Tuple[float, np.ndarray]:
        val, g = neg_log_post_and_grad(jnp.asarray(x, dtype=jnp.float64))
        return float(val), np.asarray(g, dtype=np.float64)

    res = minimize(
        fg_scipy,
        x0,
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": int(maxiter), "ftol": 1e-11, "gtol": 1e-7, "maxcor": 20},
    )

    theta_map = unpack_params(res.x, I, J, D)
    train_nll, _ = eval_edges_nll(theta_map, train_edges)
    val_nll, val_probs = eval_edges_nll(theta_map, val_edges)
    wall = time.perf_counter() - t0
    return {
        "theta_map": theta_map,
        "train_nll": float(train_nll),
        "val_nll": float(val_nll),
        "val_probs": np.asarray(val_probs, dtype=np.float64),
        "neg_log_post_per_n": float(res.fun),
        "nit": int(res.nit),
        "success": bool(res.success),
        "grad_inf_norm": float(np.max(np.abs(res.jac))),
        "wall_seconds": float(wall),
    }


def compute_curvature_metric(
    theta_map: OrdinalParams,
    train_edges: DeviceEdges,
    prior: PriorSpec,
) -> OrdinalParams:
    """Compute within-mode curvature metric M_diag^{-1} at theta_MAP (Spec §3.1 Eqs. 69-72).

    Returns `sigma = sqrt(M_diag^{-1})` as an OrdinalParams PyTree with matching shapes:
      a: (I,) = h_a^{-1/2}
      b: (J,) = h_b^{-1/2}
      U: (I, D) = h_u[:, None]^{-1/2}
      V: (J, D) = h_v[:, None]^{-1/2}
    """
    m = latent_scores(theta_map, train_edges)
    inv_s0 = 1.0 / prior.sigma0
    u_hi = (train_edges.tau_hi - m) * inv_s0
    u_lo = (train_edges.tau_lo - m) * inv_s0
    p_hat = ordinal_prob_from_scores(m, train_edges, sigma0=prior.sigma0)
    phi_hi = jnp.where(train_edges.is_c5, 0.0, INV_SQRT2PI * jnp.exp(-0.5 * u_hi * u_hi))
    phi_lo = jnp.where(train_edges.is_c1, 0.0, INV_SQRT2PI * jnp.exp(-0.5 * u_lo * u_lo))

    I_ij = ((phi_hi - phi_lo) ** 2) / ((prior.sigma0 ** 2) * jnp.maximum(p_hat, 1e-6))

    h_a = prior.inv_sb2 + jax.ops.segment_sum(I_ij, train_edges.i_idx, num_segments=train_edges.I)
    h_b = prior.inv_sb2 + jax.ops.segment_sum(I_ij, train_edges.j_idx, num_segments=train_edges.J)

    D = float(prior.rank)
    v_norm2 = jnp.sum(theta_map.V * theta_map.V, axis=-1) + D * prior.gamma2
    u_norm2 = jnp.sum(theta_map.U * theta_map.U, axis=-1) + D * prior.gamma2

    h_u = prior.inv_g2 + (1.0 / D) * jax.ops.segment_sum(
        v_norm2[train_edges.j_idx] * I_ij, train_edges.i_idx, num_segments=train_edges.I
    )
    h_v = prior.inv_g2 + (1.0 / D) * jax.ops.segment_sum(
        u_norm2[train_edges.i_idx] * I_ij, train_edges.j_idx, num_segments=train_edges.J
    )

    return OrdinalParams(
        a=1.0 / jnp.sqrt(h_a),
        b=1.0 / jnp.sqrt(h_b),
        U=jnp.broadcast_to((1.0 / jnp.sqrt(h_u))[:, None], (train_edges.I, prior.rank)),
        V=jnp.broadcast_to((1.0 / jnp.sqrt(h_v))[:, None], (train_edges.J, prior.rank)),
    )


# ---------------------------------------------------------------------------
# Exact Extreme-Tail Float64 Truncated Standard Normal Sampler (Robert 1995)
# ---------------------------------------------------------------------------


def _sample_std_truncnorm_upper_tail(
    key: jax.Array,
    a: jnp.ndarray,
    b: jnp.ndarray,
) -> jnp.ndarray:
    """Exact Robert (1995) exponential-proposal rejection sampler for N(0,1) on [a, b] with a > 0.

    Works stably in IEEE float64 for arbitrary extreme tails (e.g. a = 50, b = +inf or b = a + 1.25).
    At a >= 3.0, acceptance rate is >= 96% on a single draw; 8 fixed iterations gives
    failure probability < (0.04)^8 < 1e-11 (fallback uses conditional mode a + 1/(a + sqrt(a^2+4))/2).
    """
    alpha = 0.5 * (a + jnp.sqrt(a * a + 4.0))
    span = b - a  # may be +inf when b = +inf

    def step(carry, idx):
        z_cur, done = carry
        k_u, k_acc = jr.split(jr.fold_in(key, idx))
        u1 = jr.uniform(k_u, shape=a.shape, minval=1e-15, maxval=1.0 - 1e-15, dtype=jnp.float64)
        # Draw truncated exponential on [0, span] with rate alpha:
        # delta = -log(1 - u1 * (1 - exp(-alpha * span))) / alpha
        # When span = +inf, exp(-alpha*span) = 0 -> delta = -log(1 - u1) / alpha
        neg_expm1_cap = jnp.where(jnp.isfinite(span), -jnp.expm1(-alpha * span), 1.0)
        delta = -jnp.log1p(-u1 * neg_expm1_cap) / alpha
        z_prop = a + delta
        log_rho = -0.5 * ((z_prop - alpha) ** 2)
        u2 = jr.uniform(k_acc, shape=a.shape, minval=1e-15, maxval=1.0, dtype=jnp.float64)
        acc = (jnp.log(u2) <= log_rho) & (z_prop >= a) & (z_prop <= b)
        take = (~done) & acc
        return (jnp.where(take, z_prop, z_cur), done | acc), None

    # Fallback value strictly inside [a, b] (never reached in practice after 12 rounds!)
    fallback = jnp.minimum(a + 1.0 / alpha, 0.5 * (a + jnp.where(jnp.isfinite(b), b, a + 2.0 / alpha)))
    (z_out, _), _ = jax.lax.scan(step, (fallback, jnp.zeros(a.shape, dtype=bool)), jnp.arange(12))
    return z_out


def sample_truncnorm_exact_f64(
    key: jax.Array,
    mean: jnp.ndarray,
    sigma: jnp.ndarray,
    low: jnp.ndarray,
    high: jnp.ndarray,
    is_low_inf: jnp.ndarray,
    is_high_inf: jnp.ndarray,
) -> jnp.ndarray:
    """Exact IEEE float64 truncated normal N(mean, sigma^2) on (low, high) with no tail NaN/overflow.

    Uses:
      - Standard inverse-CDF (via erfc/ndtri) when interval overlaps [-4, +4].
      - Exact Robert (1995) truncated-exponential rejection sampler when a > 4 or b < -4.
    """
    inv_s = 1.0 / sigma
    a_std = jnp.where(is_low_inf, -jnp.inf, (low - mean) * inv_s)
    b_std = jnp.where(is_high_inf, jnp.inf, (high - mean) * inv_s)

    k_icdf, k_hi, k_lo = jr.split(key, 3)

    # Central inverse-CDF branch (safe for a_std <= 4.0 and b_std >= -4.0)
    u = jr.uniform(k_icdf, shape=mean.shape, minval=1e-15, maxval=1.0 - 1e-15, dtype=jnp.float64)
    # Clip bounds for safe evaluation in central branch
    a_c = jnp.clip(a_std, -30.0, 4.5)
    b_c = jnp.clip(b_std, -4.5, 30.0)
    # Use upper survival when a_c > 0 to avoid cancellation near 1
    use_surv = a_c > 0.0
    pa = jnp.where(is_low_inf, 0.0, 0.5 * erfc(-a_c * INV_SQRT2))
    pb = jnp.where(is_high_inf, 1.0, 0.5 * erfc(-b_c * INV_SQRT2))
    sa = jnp.where(is_low_inf, 1.0, 0.5 * erfc(a_c * INV_SQRT2))
    sb = jnp.where(is_high_inf, 0.0, 0.5 * erfc(b_c * INV_SQRT2))
    z_lower = ndtri(jnp.clip(pa + u * jnp.maximum(pb - pa, 1e-300), 1e-300, 1.0 - 1e-16))
    z_upper = -ndtri(jnp.clip(sb + u * jnp.maximum(sa - sb, 1e-300), 1e-300, 1.0 - 1e-16))
    z_central = jnp.where(use_surv, z_upper, z_lower)

    # Upper-tail exact Robert sampler (a_std > 4.0)
    a_pos = jnp.maximum(a_std, 4.0)
    b_pos = jnp.maximum(b_std, a_pos + 1e-6)
    z_tail_hi = _sample_std_truncnorm_upper_tail(k_hi, a_pos, b_pos)

    # Lower-tail exact Robert sampler by negation (b_std < -4.0 -> sample [-b_std, -a_std] then negate)
    a_neg = jnp.maximum(-b_std, 4.0)
    b_neg = jnp.maximum(-a_std, a_neg + 1e-6)
    z_tail_lo = -_sample_std_truncnorm_upper_tail(k_lo, a_neg, b_neg)

    z = jnp.where(a_std > 4.0, z_tail_hi, jnp.where(b_std < -4.0, z_tail_lo, z_central))
    # Final hard clamp to exact open/closed interval for floating-point hygiene
    y = mean + sigma * z
    y = jnp.where(is_low_inf, y, jnp.maximum(y, low))
    y = jnp.where(is_high_inf, y, jnp.minimum(y, high))
    return y
