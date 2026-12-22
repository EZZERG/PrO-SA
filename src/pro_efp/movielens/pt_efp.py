"""Adaptive-Ladder DEO-NRPT + Exact-Prior-Split Bipartite `inf-GHMC` for MovieLens-1M (`Bipartite-PT-EFP`).

Unifies MovieLens's 17.6x-faster bipartite per-user/per-item (D+1)-D block HMC structure with the
universal PrO-EFP recipe validated on Continuum Tomography/STEMPO, 106th Congress Roll-Call, and
Theophylline (`reports/pro_efp_updated_fit_recipe.md`, `reports/pro_efp_high_T_followup_report.md`):
  1. Whitened standard-normal parameterization: zeta = (a/sb, b/sb, U/gamma, V/gamma) ~ N(0, I).
  2. Supports both Calibrated Ordinal Probit PMF (arbitrary Phase-0 frozen cutpoints + sigma0)
     and Gaussian PMF (dimensionless normalized kernel exp(-(y - m)^2 / (2 sigma0^2)) in (0, 1]).
  3. Blended whitened Fisher diagonal preconditioner 0.5 * d_FI(0) + 0.5 * d_FI(zeta_MAP)
     scaled per rung by tau_r * (lam / n): omega_r^(0) = (1 + tau_r * (lam/n) * d_blend)^(-1/2),
     plus Phase-B per-rung empirical variance refinement (isotropic across D, frozen before round 4).
  4. Exact-prior-split (D+1)-D Bipartite Block `inf-GHMC` with full momentum refresh (gamma_mom=0.0),
     symmetric per-node step jitter (+/- 15%), exact H_0 cos/sin rotations, zero-cost exact gauge
     Moves 3--4, and strict IEEE float64 Horowitz MH tests (with optional exact-reversibility FP32
     inner gradient gather/scatter cast immediately to float64).
  5. Adaptive-Ladder DEO-NRPT with exact i.i.d. prior regeneration at tau_0 = 0.0, 5 Syed et al. (2022)
     communication-barrier rounds, rung-block `jax.vmap` batching, and Three-Phase High-T scheduling
     with Two-Invariant Robbins-Monro dual decay gamma_t = min(1, c * (t + b)^{-beta}).
  6. Standalone `Bipartite-NRPT` frozen-Q_z certifier, 60-second thermodynamic barrier probe,
     Phase-0 link-calibrated MAP solver, and exact conjugate/Albert-Chib Gibbs baselines.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
import math
import time
from typing import Any, Dict, List, Literal, NamedTuple, Optional, Tuple

import numpy as np
from scipy.optimize import minimize
from scipy.special import erfc as scipy_erfc
from scipy.special import erfcinv as scipy_erfcinv
from scipy.special import ndtr as scipy_ndtr

from pro_efp.movielens import configure_jax_movielens

configure_jax_movielens()

import jax
import jax.numpy as jnp
import jax.random as jr
from jax.scipy.special import erfc

from pro_efp.movielens.baselines import _albert_chib_block_update, _prepare_chunked_edges
from pro_efp.movielens.certify import _adapt_ladder_syed, rank_split_rhat_and_ess, summarize_certification
from pro_efp.movielens.data import MovieLensDataset
from pro_efp.movielens.kernels import gauge_move3_shift_and_translations, gauge_move4_per_factor_scale
from pro_efp.movielens.model import (
    INV_SQRT2,
    INV_SQRT2PI,
    DeviceEdges,
    OrdinalParams,
    PriorSpec,
    latent_scores,
    log_prior,
    make_device_edges,
    ordinal_all_class_probs,
    ordinal_logp_and_dlogp_dm,
    ordinal_prob_dynamic_cuts,
    ordinal_prob_from_scores,
    sample_prior,
    sample_truncnorm_exact_f64,
    sparse_backprop_from_edge_weights,
)

LikelihoodKind = Literal["ordinal", "gaussian"]
LOG_SQRT_2PI = 0.5 * math.log(2.0 * math.pi)


# ---------------------------------------------------------------------------
# Edge Builders, Whitening Helpers, & Exact Divergences
# ---------------------------------------------------------------------------


def build_edges_for_prior(ds: MovieLensDataset, prior: PriorSpec) -> Tuple[DeviceEdges, DeviceEdges, DeviceEdges]:
    """Build GPU edges using the exact cutpoints stored in `prior`."""
    cuts = (float(prior.tau1), float(prior.tau2), float(prior.tau3), float(prior.tau4))
    tr = make_device_edges(ds.train_i, ds.train_j, ds.train_y, ds.I, ds.J, ds.mu0, cutpoints=cuts)
    va = make_device_edges(ds.val_i, ds.val_j, ds.val_y, ds.I, ds.J, ds.mu0, cutpoints=cuts)
    te = make_device_edges(ds.test_i, ds.test_j, ds.test_y, ds.I, ds.J, ds.mu0, cutpoints=cuts)
    return tr, va, te


def bregman_d_l(u: np.ndarray, z: np.ndarray, z_floor: float = 1e-12) -> float:
    """Normalized Bregman / Itakura-Saito PrO divergence D_L(u || z) = mean(u/z - 1 - log(u/z))."""
    ua = np.maximum(np.asarray(u, dtype=np.float64), z_floor)
    zb = np.maximum(np.asarray(z, dtype=np.float64), z_floor)
    dl = np.log(ua) - np.log(zb)
    return float(np.mean(np.expm1(dl) - dl))


def unwhiten(zeta: OrdinalParams, prior: PriorSpec) -> OrdinalParams:
    sb = float(prior.sigma_b)
    g = float(prior.gamma)
    return OrdinalParams(a=sb * zeta.a, b=sb * zeta.b, U=g * zeta.U, V=g * zeta.V)


def whiten(theta: OrdinalParams, prior: PriorSpec) -> OrdinalParams:
    inv_sb = 1.0 / float(prior.sigma_b)
    inv_g = 1.0 / float(prior.gamma)
    return OrdinalParams(a=inv_sb * theta.a, b=inv_sb * theta.b, U=inv_g * theta.U, V=inv_g * theta.V)


def sample_std_normal_params(
    key: jax.Array, I: int, J: int, D: int, prefix: Tuple[int, ...] = ()
) -> OrdinalParams:
    k1, k2, k3, k4 = jr.split(key, 4)
    return OrdinalParams(
        a=jr.normal(k1, prefix + (I,), dtype=jnp.float64),
        b=jr.normal(k2, prefix + (J,), dtype=jnp.float64),
        U=jr.normal(k3, prefix + (I, D), dtype=jnp.float64),
        V=jr.normal(k4, prefix + (J, D), dtype=jnp.float64),
    )


class BipartiteOmega(NamedTuple):
    """Per-node positive inverse-mass-sqrt omega_k > 0 in whitened coordinates (isotropic across D)."""

    a: jnp.ndarray  # (..., I)
    b: jnp.ndarray  # (..., J)
    u: jnp.ndarray  # (..., I)
    v: jnp.ndarray  # (..., J)


class BiasReference(NamedTuple):
    """Phase-0 training-only bias-only diagonal Gaussian reference pi_0(zeta_a, zeta_b)
    (while keeping non-convex bilinear factors (zeta_U, zeta_V) ~ N(0, I) blind prior at tau_0 = 0!).
    """

    mu_a: jnp.ndarray  # (I,) whitened bias mean
    s_a: jnp.ndarray   # (I,) whitened bias std in (0, 1]
    mu_b: jnp.ndarray  # (J,)
    s_b: jnp.ndarray   # (J,)


def build_bias_reference(
    theta_map: OrdinalParams,
    d_blend: BipartiteOmega,
    prior: PriorSpec,
    lam_over_n: float,
    s_mult: float = 2.0,
    s_min: float = 0.20,
    s_max: float = 1.0,
) -> BiasReference:
    """Build Phase-0 training-only bias reference pi_0 from MAP biases and blended Fisher curvature."""
    zb_map = whiten(theta_map, prior)
    om_a = 1.0 / jnp.sqrt(1.0 + float(lam_over_n) * d_blend.a)
    om_b = 1.0 / jnp.sqrt(1.0 + float(lam_over_n) * d_blend.b)
    sa = jnp.clip(float(s_mult) * om_a, float(s_min), float(s_max))
    sb = jnp.clip(float(s_mult) * om_b, float(s_min), float(s_max))
    return BiasReference(mu_a=zb_map.a, s_a=sa, mu_b=zb_map.b, s_b=sb)


def fit_cold_bias_reference(
    ds: MovieLensDataset,
    prior: PriorSpec,
    d_blend: BipartiteOmega,
    z_bar: np.ndarray,
    lam_over_n: float,
    likelihood: LikelihoodKind = "ordinal",
    n_chains: int = 4,
    n_burnin: int = 150,
    n_keep: int = 150,
    s_mult: float = 1.20,
    s_min: float = 0.12,
    s_max: float = 1.0,
    z_floor: float = 1e-4,
    fast_f32_grad: bool = True,
    seed: int = 0,
) -> BiasReference:
    """Fit a training-only diagonal Gaussian reference pi_0(zeta_a, zeta_b) to the target Q_{z_bar}'s
    bias marginals via a ~10s warmup before independent NRPT certification (Syed et al. 2022 §2.1).
    All non-convex bilinear latent factors (zeta_U, zeta_V) remain 100% blind N(0, I) at tau_0 = 0!
    """
    tr, _, _ = build_edges_for_prior(ds, prior)
    I, J, D = ds.I, ds.J, prior.rank
    inv_z = jnp.asarray(float(lam_over_n) / np.maximum(np.asarray(z_bar, dtype=np.float64), float(z_floor)), dtype=jnp.float64)
    om1 = jax.tree_util.tree_map(lambda x: x[0], omega_from_d_blend(d_blend, jnp.array([1.0]), lam_over_n))
    K = int(n_chains)
    key = jr.key(950_000 + int(seed) * 37)
    key, k0, k1, k2 = jr.split(key, 4)
    z0 = sample_std_normal_params(k0, I, J, D, prefix=(K,))
    leu0 = jnp.full((I,), math.log(0.70), dtype=jnp.float64)
    lev0 = jnp.full((J,), math.log(0.70), dtype=jnp.float64)

    @partial(jax.jit, static_argnames=("n_steps", "adapt"))
    def _run(zc0, leu, lev, off, rk, n_steps: int, adapt: bool):
        def one(z1, eu, ev, do_g, k_one):
            _, m0, phi0 = _eval_psi_and_phi_zeta(z1, inv_z, tr, prior, likelihood)
            zn, _, _, _, apu, apv = bipartite_inf_ghmc_step(
                z1, m0, phi0, inv_z, jnp.float64(1.0), om1, eu, ev, tr, prior, k_one,
                likelihood=likelihood, l_lf=3, step_jitter=0.15, fast_f32_grad=fast_f32_grad,
            )
            zn = jax.lax.cond(do_g, lambda a: _apply_gauge_whitened(a[0], prior, a[1]), lambda a: a[0], (zn, jr.fold_in(k_one, 777)))
            return zn, apu, apv

        def body(carry, loc_i):
            zc, le_u, le_v, s1a, s2a, s1b, s2b = carry
            t = off + loc_i
            do_g = ((t + 1) % 4) == 0
            ks = jr.split(jr.fold_in(rk, loc_i), K)
            zn, apu, apv = jax.vmap(lambda z1, k1: one(z1, jnp.exp(le_u), jnp.exp(le_v), do_g, k1))(zc, ks)
            if adapt:
                eta = 0.12 / jnp.sqrt(1.0 + t.astype(jnp.float64) / 20.0)
                le_u = jnp.clip(le_u + eta * (jnp.mean(apu, axis=0) - 0.65), math.log(1e-3), math.log(3.0))
                le_v = jnp.clip(le_v + eta * (jnp.mean(apv, axis=0) - 0.65), math.log(1e-3), math.log(3.0))
            return (
                zn, le_u, le_v,
                s1a + jnp.mean(zn.a, axis=0), s2a + jnp.mean(zn.a * zn.a, axis=0),
                s1b + jnp.mean(zn.b, axis=0), s2b + jnp.mean(zn.b * zn.b, axis=0),
            ), None

        z_a, z_b = jnp.zeros((I,), dtype=jnp.float64), jnp.zeros((J,), dtype=jnp.float64)
        (zf, leuf, levf, s1a, s2a, s1b, s2b), _ = jax.lax.scan(
            body, (zc0, leu, lev, z_a, z_a, z_b, z_b), jnp.arange(n_steps, dtype=jnp.int32)
        )
        inv_s = 1.0 / float(n_steps)
        return zf, leuf, levf, s1a * inv_s, s2a * inv_s, s1b * inv_s, s2b * inv_s

    zc, leu, lev, _, _, _, _ = _run(z0, leu0, lev0, jnp.int32(0), k1, n_burnin, True)
    _, _, _, m1a, m2a, m1b, m2b = _run(zc, leu, lev, jnp.int32(n_burnin), k2, n_keep, False)
    sa = jnp.clip(float(s_mult) * jnp.sqrt(jnp.maximum(m2a - m1a * m1a, 1e-4)), float(s_min), float(s_max))
    sb = jnp.clip(float(s_mult) * jnp.sqrt(jnp.maximum(m2b - m1b * m1b, 1e-4)), float(s_min), float(s_max))
    return BiasReference(mu_a=m1a, s_a=sa, mu_b=m1b, s_b=sb)


def sample_reference_params(
    key: jax.Array,
    I: int,
    J: int,
    D: int,
    bias_ref: Optional[BiasReference] = None,
    prefix: Tuple[int, ...] = (),
) -> OrdinalParams:
    """Exact i.i.d. draw from pi_0 (or N(0, I) if bias_ref is None). Always draws (U, V) ~ N(0, I)!"""
    z = sample_std_normal_params(key, I, J, D, prefix=prefix)
    if bias_ref is None:
        return z
    return OrdinalParams(
        a=bias_ref.mu_a + bias_ref.s_a * z.a,
        b=bias_ref.mu_b + bias_ref.s_b * z.b,
        U=z.U,
        V=z.V,
    )


def _tempered_bias_prior_params(
    tau: jnp.ndarray,
    bias_ref: Optional[BiasReference],
) -> Optional[Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]]:
    """Return (m_tau_a, sig_tau_a, m_tau_b, sig_tau_b) for pi_tau proportional to pi_0^(1-tau) * Pi^tau."""
    if bias_ref is None:
        return None
    one_m_tau = 1.0 - tau
    inv_sa2 = 1.0 / (bias_ref.s_a * bias_ref.s_a)
    inv_sb2 = 1.0 / (bias_ref.s_b * bias_ref.s_b)
    v_a = 1.0 / (tau + one_m_tau * inv_sa2)
    v_b = 1.0 / (tau + one_m_tau * inv_sb2)
    m_a = v_a * (one_m_tau * inv_sa2) * bias_ref.mu_a
    m_b = v_b * (one_m_tau * inv_sb2) * bias_ref.mu_b
    return m_a, jnp.sqrt(v_a), m_b, jnp.sqrt(v_b)


def _bias_ref_log_ratio(zeta: OrdinalParams, bias_ref: Optional[BiasReference]) -> jnp.ndarray:
    """Exact log(Pi(zeta) / pi_0(zeta)) up to additive constant independent of zeta:
        0.5 * sum((zeta_a - mu_a)^2 / s_a^2 - zeta_a^2) + 0.5 * sum((zeta_b - mu_b)^2 / s_b^2 - zeta_b^2).
    """
    if bias_ref is None:
        return jnp.float64(0.0)
    ra = (zeta.a - bias_ref.mu_a) / bias_ref.s_a
    rb = (zeta.b - bias_ref.mu_b) / bias_ref.s_b
    return 0.5 * (jnp.sum(ra * ra - zeta.a * zeta.a) + jnp.sum(rb * rb - zeta.b * zeta.b))


def _feature_from_scores(
    m: jnp.ndarray,
    edges: DeviceEdges,
    sigma0: float,
    likelihood: LikelihoodKind,
) -> jnp.ndarray:
    """Dimensionless normalized feature tilde_phi_e(m) in (0, 1] in strict IEEE float64."""
    if likelihood == "ordinal":
        return ordinal_prob_from_scores(m, edges, sigma0=sigma0)
    y_f = edges.y_int.astype(jnp.float64)
    r = (y_f - m) * (1.0 / float(sigma0))
    return jnp.exp(-0.5 * r * r)


def _edge_grad_weight_f64(
    m: jnp.ndarray,
    inv_z_scaled: jnp.ndarray,
    edges: DeviceEdges,
    sigma0: float,
    likelihood: LikelihoodKind,
) -> jnp.ndarray:
    """Exact IEEE float64 d(psi_scaled)/dm_e without any erfc calls."""
    inv_s0 = 1.0 / float(sigma0)
    if likelihood == "ordinal":
        u_hi = (edges.tau_hi - m) * inv_s0
        u_lo = (edges.tau_lo - m) * inv_s0
        phi_hi = jnp.where(edges.is_c5, 0.0, INV_SQRT2PI * jnp.exp(-0.5 * u_hi * u_hi))
        phi_lo = jnp.where(edges.is_c1, 0.0, INV_SQRT2PI * jnp.exp(-0.5 * u_lo * u_lo))
        return -(inv_z_scaled * inv_s0) * (phi_hi - phi_lo)
    y_f = edges.y_int.astype(jnp.float64)
    r = (y_f - m) * inv_s0
    return (inv_z_scaled * inv_s0) * r * jnp.exp(-0.5 * r * r)


def _edge_grad_weight_f32(
    m32: jnp.ndarray,
    inv_z32: jnp.ndarray,
    edges: DeviceEdges,
    sigma0: float,
    likelihood: LikelihoodKind,
) -> jnp.ndarray:
    """IEEE float32 (no TF32) intermediate leapfrog gradient weight (reversible + volume-preserving)."""
    inv_s0 = jnp.float32(1.0 / float(sigma0))
    if likelihood == "ordinal":
        u_hi = (edges.tau_hi.astype(jnp.float32) - m32) * inv_s0
        u_lo = (edges.tau_lo.astype(jnp.float32) - m32) * inv_s0
        c = jnp.float32(INV_SQRT2PI)
        phi_hi = jnp.where(edges.is_c5, jnp.float32(0.0), c * jnp.exp(jnp.float32(-0.5) * u_hi * u_hi))
        phi_lo = jnp.where(edges.is_c1, jnp.float32(0.0), c * jnp.exp(jnp.float32(-0.5) * u_lo * u_lo))
        return -(inv_z32 * inv_s0) * (phi_hi - phi_lo)
    y32 = edges.y_int.astype(jnp.float32)
    r = (y32 - m32) * inv_s0
    return (inv_z32 * inv_s0) * r * jnp.exp(jnp.float32(-0.5) * r * r)


def _latent_scores_zeta(zeta: OrdinalParams, edges: DeviceEdges, prior: PriorSpec) -> jnp.ndarray:
    sb = float(prior.sigma_b)
    g2 = float(prior.gamma2)
    return (
        edges.mu0
        + sb * (zeta.a[edges.i_idx] + zeta.b[edges.j_idx])
        + g2 * jnp.sum(zeta.U[edges.i_idx] * zeta.V[edges.j_idx], axis=-1)
    )


def _eval_psi_and_phi_zeta(
    zeta: OrdinalParams,
    inv_z_base: jnp.ndarray,
    edges: DeviceEdges,
    prior: PriorSpec,
    likelihood: LikelihoodKind,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    m = _latent_scores_zeta(zeta, edges, prior)
    phi = _feature_from_scores(m, edges, prior.sigma0, likelihood)
    return jnp.sum(phi * inv_z_base), m, phi


# ---------------------------------------------------------------------------
# Phase-0 Link Calibration & MAP + Blended Fisher Preconditioner
# ---------------------------------------------------------------------------


def fit_phase0_map_and_link(
    ds: MovieLensDataset,
    rank: int,
    sigma_b: float,
    sigma_lat: float,
    likelihood: LikelihoodKind = "ordinal",
    calibrate_link: bool = True,
    sigma0_init: float = 0.80,
    seed: int = 0,
    maxiter: int = 400,
) -> Dict[str, Any]:
    """Fit Phase-0 MAP on training split (optionally calibrating (sigma0, tau1, tau4) for ordinal
    or residual sigma0 for gaussian strictly on training data!).
    """
    t0 = time.perf_counter()
    I, J, D = ds.I, ds.J, int(rank)
    prior0 = PriorSpec(rank=D, sigma_b=sigma_b, sigma_lat=sigma_lat, sigma0=sigma0_init)
    tr0, va0, te0 = build_edges_for_prior(ds, prior0)
    o1, o2, o3, o4 = I, I + J, I + J + I * D, I + J + (I + J) * D

    rng = np.random.default_rng(60_000 + int(seed) * 31 + D * 7)
    x_theta0 = np.concatenate([
        np.zeros(I, dtype=np.float64),
        np.zeros(J, dtype=np.float64),
        rng.normal(0.0, 0.08, size=I * D),
        rng.normal(0.0, 0.08, size=J * D),
    ])

    if likelihood == "ordinal" and calibrate_link:
        # Joint L-BFGS-B over (theta, log_sigma0, tau1, tau4) with tau2=2.5, tau3=3.5 fixed
        # Weakly informative regularizing priors identical to Bayes-10-Flex!
        inv_n = 1.0 / float(tr0.n)

        @jax.jit
        def obj_and_grad(vec: jnp.ndarray) -> Tuple[jnp.ndarray, jnp.ndarray]:
            def loss_fn(v):
                th = OrdinalParams(
                    a=v[:o1], b=v[o1:o2], U=v[o2:o3].reshape(I, D), V=v[o3:o4].reshape(J, D)
                )
                ls, t1, t4 = v[o4], v[o4 + 1], v[o4 + 2]
                sig = jnp.exp(ls)
                m = latent_scores(th, tr0)
                _, lp = ordinal_prob_dynamic_cuts(m, tr0.y_int, sig, t1, t4)
                lpri_link = (
                    -0.5 * ((ls - math.log(0.80)) / 0.5) ** 2
                    - 0.5 * (t1 - 1.5) ** 2
                    - 0.5 * (t4 - 4.5) ** 2
                )
                return -(jnp.sum(lp) + log_prior(th, prior0) + lpri_link) * inv_n

            return jax.value_and_grad(loss_fn)(vec)

        x0 = np.concatenate([x_theta0, np.array([math.log(sigma0_init), 1.5, 4.5], dtype=np.float64)])
        bounds = [(None, None)] * o4 + [(-2.0, 1.0), (-2.0, 2.40), (3.60, 8.0)]

        def fg(x: np.ndarray):
            v, g = obj_and_grad(jnp.asarray(x, dtype=jnp.float64))
            return float(v), np.asarray(g, dtype=np.float64)

        res = minimize(fg, x0, method="L-BFGS-B", jac=True, bounds=bounds, options={"maxiter": maxiter, "ftol": 1e-11})
        sig_fit = float(math.exp(res.x[o4]))
        t1_fit = float(res.x[o4 + 1])
        t4_fit = float(res.x[o4 + 2])
        prior_fit = PriorSpec(rank=D, sigma_b=sigma_b, sigma_lat=sigma_lat, sigma0=sig_fit, tau1=t1_fit, tau4=t4_fit)
        th_map = OrdinalParams(
            a=jnp.asarray(res.x[:o1], dtype=jnp.float64),
            b=jnp.asarray(res.x[o1:o2], dtype=jnp.float64),
            U=jnp.asarray(res.x[o2:o3].reshape(I, D), dtype=jnp.float64),
            V=jnp.asarray(res.x[o3:o4].reshape(J, D), dtype=jnp.float64),
        )
    elif likelihood == "ordinal":
        inv_n = 1.0 / float(tr0.n)

        @jax.jit
        def obj_and_grad_ord(v: jnp.ndarray):
            th = OrdinalParams(a=v[:o1], b=v[o1:o2], U=v[o2:o3].reshape(I, D), V=v[o3:o4].reshape(J, D))
            m = latent_scores(th, tr0)
            lp, dlp = ordinal_logp_and_dlogp_dm(m, tr0, sigma0=prior0.sigma0)
            lpost = jnp.sum(lp) + log_prior(th, prior0)
            g = sparse_backprop_from_edge_weights(dlp, th, tr0, prior0)
            gv = jnp.concatenate([g.a, g.b, g.U.ravel(), g.V.ravel()])
            return -lpost * inv_n, -gv * inv_n

        def fg(x: np.ndarray):
            v, g = obj_and_grad_ord(jnp.asarray(x, dtype=jnp.float64))
            return float(v), np.asarray(g, dtype=np.float64)

        res = minimize(fg, x_theta0, method="L-BFGS-B", jac=True, options={"maxiter": maxiter, "ftol": 1e-11})
        prior_fit = prior0
        th_map = OrdinalParams(
            a=jnp.asarray(res.x[:o1], dtype=jnp.float64),
            b=jnp.asarray(res.x[o1:o2], dtype=jnp.float64),
            U=jnp.asarray(res.x[o2:o3].reshape(I, D), dtype=jnp.float64),
            V=jnp.asarray(res.x[o3:o4].reshape(J, D), dtype=jnp.float64),
        )
    else:
        # Gaussian PMF MAP (if calibrate_link=True, jointly fit log_sigma0 on training split via profile MAP)
        inv_n = 1.0 / float(tr0.n)
        y_tr_f = tr0.y_int.astype(jnp.float64)

        if calibrate_link:
            @jax.jit
            def obj_and_grad_g(v: jnp.ndarray):
                def loss_fn(vv):
                    th = OrdinalParams(a=vv[:o1], b=vv[o1:o2], U=vv[o2:o3].reshape(I, D), V=vv[o3:o4].reshape(J, D))
                    ls = vv[o4]
                    sig2 = jnp.exp(2.0 * ls)
                    m = latent_scores(th, tr0)
                    ll = -0.5 * jnp.sum(((y_tr_f - m) ** 2) / sig2) - float(tr0.n) * (ls + LOG_SQRT_2PI)
                    lpri_s = -0.5 * ((ls - math.log(0.90)) / 0.5) ** 2
                    return -(ll + log_prior(th, prior0) + lpri_s) * inv_n

                return jax.value_and_grad(loss_fn)(v)

            x0 = np.concatenate([x_theta0, np.array([math.log(0.90)], dtype=np.float64)])
            bounds = [(None, None)] * o4 + [(-2.0, 1.0)]

            def fg(x: np.ndarray):
                v, g = obj_and_grad_g(jnp.asarray(x, dtype=jnp.float64))
                return float(v), np.asarray(g, dtype=np.float64)

            res = minimize(fg, x0, method="L-BFGS-B", jac=True, bounds=bounds, options={"maxiter": maxiter, "ftol": 1e-11})
            sig_fit = float(math.exp(res.x[o4]))
            prior_fit = PriorSpec(rank=D, sigma_b=sigma_b, sigma_lat=sigma_lat, sigma0=sig_fit)
            th_map = OrdinalParams(
                a=jnp.asarray(res.x[:o1], dtype=jnp.float64),
                b=jnp.asarray(res.x[o1:o2], dtype=jnp.float64),
                U=jnp.asarray(res.x[o2:o3].reshape(I, D), dtype=jnp.float64),
                V=jnp.asarray(res.x[o3:o4].reshape(J, D), dtype=jnp.float64),
            )
        else:
            inv_s2 = 1.0 / (prior0.sigma0 ** 2)

            @jax.jit
            def obj_and_grad_gf(v: jnp.ndarray):
                th = OrdinalParams(a=v[:o1], b=v[o1:o2], U=v[o2:o3].reshape(I, D), V=v[o3:o4].reshape(J, D))
                m = latent_scores(th, tr0)
                res_e = y_tr_f - m
                ll = -0.5 * inv_s2 * jnp.sum(res_e * res_e) - float(tr0.n) * (math.log(prior0.sigma0) + LOG_SQRT_2PI)
                g = sparse_backprop_from_edge_weights(inv_s2 * res_e, th, tr0, prior0)
                gv = jnp.concatenate([g.a, g.b, g.U.ravel(), g.V.ravel()])
                return -(ll + log_prior(th, prior0)) * inv_n, -gv * inv_n

            def fg(x: np.ndarray):
                v, g = obj_and_grad_gf(jnp.asarray(x, dtype=jnp.float64))
                return float(v), np.asarray(g, dtype=np.float64)

            res = minimize(fg, x_theta0, method="L-BFGS-B", jac=True, options={"maxiter": maxiter, "ftol": 1e-11})
            prior_fit = prior0
            th_map = OrdinalParams(
                a=jnp.asarray(res.x[:o1], dtype=jnp.float64),
                b=jnp.asarray(res.x[o1:o2], dtype=jnp.float64),
                U=jnp.asarray(res.x[o2:o3].reshape(I, D), dtype=jnp.float64),
                V=jnp.asarray(res.x[o3:o4].reshape(J, D), dtype=jnp.float64),
            )

    tr, va, te = build_edges_for_prior(ds, prior_fit)
    m_tr = np.asarray(latent_scores(th_map, tr), dtype=np.float64)
    m_va = np.asarray(latent_scores(th_map, va), dtype=np.float64)
    m_te = np.asarray(latent_scores(th_map, te), dtype=np.float64)
    if likelihood == "ordinal":
        lp_tr, _ = ordinal_logp_and_dlogp_dm(jnp.asarray(m_tr), tr, sigma0=prior_fit.sigma0)
        lp_va, _ = ordinal_logp_and_dlogp_dm(jnp.asarray(m_va), va, sigma0=prior_fit.sigma0)
        lp_te, _ = ordinal_logp_and_dlogp_dm(jnp.asarray(m_te), te, sigma0=prior_fit.sigma0)
        tr_nll, va_nll, te_nll = float(-jnp.mean(lp_tr)), float(-jnp.mean(lp_va)), float(-jnp.mean(lp_te))
    else:
        s0 = prior_fit.sigma0
        c0 = math.log(s0) + LOG_SQRT_2PI
        tr_nll = float(0.5 * np.mean(((ds.train_y - m_tr) / s0) ** 2) + c0)
        va_nll = float(0.5 * np.mean(((ds.val_y - m_va) / s0) ** 2) + c0)
        te_nll = float(0.5 * np.mean(((ds.test_y - m_te) / s0) ** 2) + c0)

    return {
        "prior": prior_fit,
        "theta_map": th_map,
        "train_nll": tr_nll,
        "val_nll": va_nll,
        "test_nll": te_nll,
        "train_rmse": float(np.sqrt(np.mean((ds.train_y - m_tr) ** 2))),
        "val_rmse": float(np.sqrt(np.mean((ds.val_y - m_va) ** 2))),
        "test_rmse": float(np.sqrt(np.mean((ds.test_y - m_te) ** 2))),
        "nit": int(res.nit),
        "success": bool(res.success),
        "wall_seconds": float(time.perf_counter() - t0),
    }


def build_movielens_blended_precond(
    theta_map: OrdinalParams,
    train_edges: DeviceEdges,
    prior: PriorSpec,
    likelihood: LikelihoodKind = "ordinal",
    n_prior_mc: int = 32,
    seed: int = 0,
) -> BipartiteOmega:
    """Blended whitened Fisher/Gauss-Newton diagonal curvature d_blend:
        d_blend = 0.5 * d_FI(theta_MAP) + 0.5 * E_{prior}[d_FI(theta)]
    converted to whitened prior coordinates (d_zeta = prior_var * d_raw), isotropic across D.
    """
    I, J, D = train_edges.I, train_edges.J, prior.rank
    inv_s0 = 1.0 / float(prior.sigma0)
    sb2 = float(prior.sigma_b ** 2)
    g2 = float(prior.gamma2)

    @jax.jit
    def _fi_diag_whitened(th: OrdinalParams) -> BipartiteOmega:
        if likelihood == "ordinal":
            m = latent_scores(th, train_edges)
            u_hi = (train_edges.tau_hi - m) * inv_s0
            u_lo = (train_edges.tau_lo - m) * inv_s0
            p_hat = ordinal_prob_from_scores(m, train_edges, sigma0=prior.sigma0)
            phi_hi = jnp.where(train_edges.is_c5, 0.0, INV_SQRT2PI * jnp.exp(-0.5 * u_hi * u_hi))
            phi_lo = jnp.where(train_edges.is_c1, 0.0, INV_SQRT2PI * jnp.exp(-0.5 * u_lo * u_lo))
            I_e = ((phi_hi - phi_lo) ** 2) / ((prior.sigma0 ** 2) * jnp.maximum(p_hat, 1e-6))
        else:
            I_e = jnp.full((train_edges.n,), inv_s0 * inv_s0, dtype=jnp.float64)

        da = jax.ops.segment_sum(I_e, train_edges.i_idx, num_segments=I)
        db = jax.ops.segment_sum(I_e, train_edges.j_idx, num_segments=J)
        v_n2 = jnp.sum(th.V * th.V, axis=-1) + float(D) * g2
        u_n2 = jnp.sum(th.U * th.U, axis=-1) + float(D) * g2
        du = (1.0 / float(D)) * jax.ops.segment_sum(v_n2[train_edges.j_idx] * I_e, train_edges.i_idx, num_segments=I)
        dv = (1.0 / float(D)) * jax.ops.segment_sum(u_n2[train_edges.i_idx] * I_e, train_edges.j_idx, num_segments=J)
        return BipartiteOmega(a=sb2 * da, b=sb2 * db, u=g2 * du, v=g2 * dv)

    d_map = _fi_diag_whitened(theta_map)

    @jax.jit
    def _avg_prior(key: jax.Array) -> BipartiteOmega:
        def body(acc, idx):
            th_p = sample_prior(jr.fold_in(key, idx), I, J, prior)
            dp = _fi_diag_whitened(th_p)
            return jax.tree_util.tree_map(lambda a, b: a + b, acc, dp), None

        z0 = BipartiteOmega(
            a=jnp.zeros((I,), dtype=jnp.float64),
            b=jnp.zeros((J,), dtype=jnp.float64),
            u=jnp.zeros((I,), dtype=jnp.float64),
            v=jnp.zeros((J,), dtype=jnp.float64),
        )
        s, _ = jax.lax.scan(body, z0, jnp.arange(n_prior_mc))
        return jax.tree_util.tree_map(lambda x: x / float(n_prior_mc), s)

    d_pri = _avg_prior(jr.key(410_000 + int(seed)))
    return jax.tree_util.tree_map(lambda a, b: jnp.maximum(0.5 * a + 0.5 * b, 0.0), d_map, d_pri)


def omega_from_d_blend(
    d_blend: BipartiteOmega,
    taus: jnp.ndarray,
    lam_over_n: float,
    bias_ref: Optional[BiasReference] = None,
) -> BipartiteOmega:
    """Compute per-rung initial frequencies omega_r in the exact H_0 coordinates at rung tau_r.
    When bias_ref is provided, bias H_0 coordinate is x_a = (zeta_a - m_tau) / sig_tau, so
    omega_a = (1 + tau_r * (lam/n) * sig_tau^2 * d_blend.a)^(-1/2).
    """
    sc = taus * float(lam_over_n)  # (R,)
    if bias_ref is None:
        va_r = jnp.ones((taus.shape[0], d_blend.a.shape[0]), dtype=jnp.float64)
        vb_r = jnp.ones((taus.shape[0], d_blend.b.shape[0]), dtype=jnp.float64)
    else:
        one_m = (1.0 - taus)[:, None]
        va_r = 1.0 / (taus[:, None] + one_m / (bias_ref.s_a[None, :] ** 2))
        vb_r = 1.0 / (taus[:, None] + one_m / (bias_ref.s_b[None, :] ** 2))
    return BipartiteOmega(
        a=1.0 / jnp.sqrt(1.0 + sc[:, None] * va_r * d_blend.a[None, :]),
        b=1.0 / jnp.sqrt(1.0 + sc[:, None] * vb_r * d_blend.b[None, :]),
        u=1.0 / jnp.sqrt(1.0 + sc[:, None] * d_blend.u[None, :]),
        v=1.0 / jnp.sqrt(1.0 + sc[:, None] * d_blend.v[None, :]),
    )


# ---------------------------------------------------------------------------
# Core Kernel: Whitened Exact-Prior-Split (D+1)-D Bipartite Block `inf-GHMC`
# ---------------------------------------------------------------------------


def bipartite_inf_ghmc_step(
    zeta: OrdinalParams,
    m_cur: Optional[jnp.ndarray],
    phi_cur: jnp.ndarray,
    inv_z_base: jnp.ndarray,     # (n_train,) = (lam / n) / max(z_e, z_floor)  [unscaled by tau]
    tau: jnp.ndarray,            # scalar in (0, 1]
    omega: BipartiteOmega,       # per-node positive diagonal inverse-mass-sqrt (in H_0 coords)
    eps_u: jnp.ndarray,          # (I,) per-user step size
    eps_v: jnp.ndarray,          # (J,) per-item step size
    edges: DeviceEdges,
    prior: PriorSpec,
    key: jax.Array,
    likelihood: LikelihoodKind = "ordinal",
    l_lf: int = 3,
    step_jitter: float = 0.15,
    fast_f32_grad: bool = False,
    use_barrier: bool = False,
    bias_ref: Optional[BiasReference] = None,
) -> Tuple[OrdinalParams, jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Single-particle exact-prior-split bipartite (D+1)-D Block `inf-GHMC` transition targeting
    pi_tau(zeta) proportional to pi_0(zeta)^(1-tau) * (Pi(zeta) exp(psi_z(zeta)))^tau
    (which reduces identically to exp(tau * psi_z(zeta) - 0.5 * ||zeta||^2) when bias_ref is None or tau = 1).

    Full momentum refresh (gamma_mom = 0.0), symmetric per-node step jitter U(1-j, 1+j),
    exact H_0-preserving cos/sin rotations, and strict IEEE float64 Horowitz MH per user & item.
    Returns: (zeta_new, m_new, phi_new, psi_unscaled_new, ap_u (I,), ap_v (J,)).
    """
    I, J = edges.I, edges.J
    sb = float(prior.sigma_b)
    g2 = float(prior.gamma2)
    inv_z_sc = tau * inv_z_base
    k_u, k_v = jr.split(key, 2)
    tbp = _tempered_bias_prior_params(tau, bias_ref)

    # ---------------- Half-Sweep 1: Users (zeta_a_i, zeta_u_i) | (zeta_b, zeta_V) ----------------
    k_ju, k_pa, k_pU, k_accu = jr.split(k_u, 4)
    if step_jitter > 0.0:
        eu = eps_u * jr.uniform(k_ju, shape=(I,), minval=1.0 - step_jitter, maxval=1.0 + step_jitter, dtype=jnp.float64)
    else:
        eu = eps_u
    half_eu = 0.5 * eu

    ang_a = omega.a * eu
    cs_a, sn_a = jnp.cos(ang_a), jnp.sin(ang_a)
    ang_u = omega.u * eu
    cs_u, sn_u = jnp.cos(ang_u)[:, None], jnp.sin(ang_u)[:, None]

    b_const_e = edges.mu0 + sb * zeta.b[edges.j_idx]
    zV_e = zeta.V[edges.j_idx]  # (n, D)
    m_cur_e = (
        m_cur if (m_cur is not None)
        else (b_const_e + sb * zeta.a[edges.i_idx] + g2 * jnp.sum(zeta.U[edges.i_idx] * zV_e, axis=-1))
    )

    if fast_f32_grad:
        b_const32 = b_const_e.astype(jnp.float32)
        zV_e32 = zV_e.astype(jnp.float32)
        inv_z32 = inv_z_sc.astype(jnp.float32)
        sb32 = jnp.float32(sb)
        g2_32 = jnp.float32(g2)

        def _user_grad(za_c: jnp.ndarray, zU_c: jnp.ndarray, m_c: jnp.ndarray, use_m: bool):
            if use_m:
                m32 = m_c.astype(jnp.float32)
            else:
                m32 = b_const32 + sb32 * za_c.astype(jnp.float32)[edges.i_idx] + g2_32 * jnp.sum(
                    zU_c.astype(jnp.float32)[edges.i_idx] * zV_e32, axis=-1
                )
            w32 = _edge_grad_weight_f32(m32, inv_z32, edges, prior.sigma0, likelihood)
            if use_barrier:
                w32 = jax.lax.optimization_barrier(w32)
            ga = (sb32 * jax.ops.segment_sum(w32, edges.i_idx, num_segments=I)).astype(jnp.float64)
            gU = (g2_32 * jax.ops.segment_sum(w32[:, None] * zV_e32, edges.i_idx, num_segments=I)).astype(jnp.float64)
            return ga, gU
    else:
        def _user_grad(za_c: jnp.ndarray, zU_c: jnp.ndarray, m_c: jnp.ndarray, use_m: bool):
            m_use = m_c if use_m else (b_const_e + sb * za_c[edges.i_idx] + g2 * jnp.sum(zU_c[edges.i_idx] * zV_e, axis=-1))
            w = _edge_grad_weight_f64(m_use, inv_z_sc, edges, prior.sigma0, likelihood)
            if use_barrier:
                w = jax.lax.optimization_barrier(w)
            ga = sb * jax.ops.segment_sum(w, edges.i_idx, num_segments=I)
            gU = g2 * jax.ops.segment_sum(w[:, None] * zV_e, edges.i_idx, num_segments=I)
            return ga, gU

    psi0_u = jax.ops.segment_sum(phi_cur * inv_z_sc, edges.i_idx, num_segments=I)
    pa0 = jr.normal(k_pa, shape=zeta.a.shape, dtype=jnp.float64)
    pU0 = jr.normal(k_pU, shape=zeta.U.shape, dtype=jnp.float64)

    if tbp is not None:
        m_tau_a, sig_tau_a, m_tau_b, sig_tau_b = tbp
        xa0 = (zeta.a - m_tau_a) / sig_tau_a
        om_a_kick = omega.a * sig_tau_a
    else:
        xa0 = zeta.a
        om_a_kick = omega.a

    H0_u = 0.5 * (xa0 * xa0 + jnp.sum(zeta.U * zeta.U, axis=-1) + pa0 * pa0 + jnp.sum(pU0 * pU0, axis=-1)) - psi0_u

    ga0, gU0 = _user_grad(zeta.a, zeta.U, m_cur_e, True)
    pa = pa0 + half_eu * (om_a_kick * ga0)
    pU = pU0 + (half_eu * omega.u)[:, None] * gU0
    xa_c, zU_c = xa0, zeta.U

    def _lf_u_mid(carry, _):
        xac, zUc, pac, pUc = carry
        xan = cs_a * xac + sn_a * pac
        pan = -sn_a * xac + cs_a * pac
        zUn = cs_u * zUc + sn_u * pUc
        pUn = -sn_u * zUc + cs_u * pUc
        zan = (m_tau_a + sig_tau_a * xan) if (tbp is not None) else xan
        gan, gUn = _user_grad(zan, zUn, m_cur_e, False)
        pan = pan + eu * (om_a_kick * gan)
        pUn = pUn + (eu * omega.u)[:, None] * gUn
        return (xan, zUn, pan, pUn), None

    if l_lf > 1:
        (xa_c, zU_c, pa, pU), _ = jax.lax.scan(_lf_u_mid, (xa_c, zU_c, pa, pU), None, length=l_lf - 1)

    xa_p = cs_a * xa_c + sn_a * pa
    pa_p = -sn_a * xa_c + cs_a * pa
    zU_p = cs_u * zU_c + sn_u * pU
    pU_p = -sn_u * zU_c + cs_u * pU
    za_p = (m_tau_a + sig_tau_a * xa_p) if (tbp is not None) else xa_p

    # Strict IEEE float64 endpoint score & feature for exact MH!
    m_pu = b_const_e + sb * za_p[edges.i_idx] + g2 * jnp.sum(zU_p[edges.i_idx] * zV_e, axis=-1)
    phi_pu = _feature_from_scores(m_pu, edges, prior.sigma0, likelihood)
    ga_p, gU_p = _user_grad(za_p, zU_p, m_pu, True)
    pa_p = pa_p + half_eu * (om_a_kick * ga_p)
    pU_p = pU_p + (half_eu * omega.u)[:, None] * gU_p

    psi_pu = jax.ops.segment_sum(phi_pu * inv_z_sc, edges.i_idx, num_segments=I)
    Hp_u = 0.5 * (xa_p * xa_p + jnp.sum(zU_p * zU_p, axis=-1) + pa_p * pa_p + jnp.sum(pU_p * pU_p, axis=-1)) - psi_pu
    log_a_u = H0_u - Hp_u
    valid_u = jnp.isfinite(log_a_u) & jnp.isfinite(Hp_u) & jnp.isfinite(za_p) & jnp.all(jnp.isfinite(zU_p), axis=-1)
    ap_u = jnp.where(valid_u, jnp.minimum(1.0, jnp.exp(jnp.minimum(log_a_u, 0.0))), 0.0)
    acc_u = jr.uniform(k_accu, shape=(I,), dtype=jnp.float64) < ap_u

    za_mid = jnp.where(acc_u, za_p, zeta.a)
    zU_mid = jnp.where(acc_u[:, None], zU_p, zeta.U)
    acc_u_e = acc_u[edges.i_idx]
    m_mid = jnp.where(acc_u_e, m_pu, m_cur_e)
    phi_mid = jnp.where(acc_u_e, phi_pu, phi_cur)

    # ---------------- Half-Sweep 2: Items (zeta_b_j, zeta_v_j) | (za_mid, zU_mid) ----------------
    k_jv, k_pb, k_pV, k_accv = jr.split(k_v, 4)
    if step_jitter > 0.0:
        ev = eps_v * jr.uniform(k_jv, shape=(J,), minval=1.0 - step_jitter, maxval=1.0 + step_jitter, dtype=jnp.float64)
    else:
        ev = eps_v
    half_ev = 0.5 * ev

    ang_b = omega.b * ev
    cs_b, sn_b = jnp.cos(ang_b), jnp.sin(ang_b)
    ang_v = omega.v * ev
    cs_v, sn_v = jnp.cos(ang_v)[:, None], jnp.sin(ang_v)[:, None]

    a_const_e = edges.mu0 + sb * za_mid[edges.i_idx]
    zU_e = zU_mid[edges.i_idx]  # (n, D)

    if fast_f32_grad:
        a_const32 = a_const_e.astype(jnp.float32)
        zU_e32 = zU_e.astype(jnp.float32)

        def _item_grad(zb_c: jnp.ndarray, zV_c: jnp.ndarray, m_c: jnp.ndarray, use_m: bool):
            if use_m:
                m32 = m_c.astype(jnp.float32)
            else:
                m32 = a_const32 + sb32 * zb_c.astype(jnp.float32)[edges.j_idx] + g2_32 * jnp.sum(
                    zU_e32 * zV_c.astype(jnp.float32)[edges.j_idx], axis=-1
                )
            w32 = _edge_grad_weight_f32(m32, inv_z32, edges, prior.sigma0, likelihood)
            if use_barrier:
                w32 = jax.lax.optimization_barrier(w32)
            gb = (sb32 * jax.ops.segment_sum(w32, edges.j_idx, num_segments=J)).astype(jnp.float64)
            gV = (g2_32 * jax.ops.segment_sum(w32[:, None] * zU_e32, edges.j_idx, num_segments=J)).astype(jnp.float64)
            return gb, gV
    else:
        def _item_grad(zb_c: jnp.ndarray, zV_c: jnp.ndarray, m_c: jnp.ndarray, use_m: bool):
            m_use = m_c if use_m else (a_const_e + sb * zb_c[edges.j_idx] + g2 * jnp.sum(zU_e * zV_c[edges.j_idx], axis=-1))
            w = _edge_grad_weight_f64(m_use, inv_z_sc, edges, prior.sigma0, likelihood)
            if use_barrier:
                w = jax.lax.optimization_barrier(w)
            gb = sb * jax.ops.segment_sum(w, edges.j_idx, num_segments=J)
            gV = g2 * jax.ops.segment_sum(w[:, None] * zU_e, edges.j_idx, num_segments=J)
            return gb, gV

    psi0_v = jax.ops.segment_sum(phi_mid * inv_z_sc, edges.j_idx, num_segments=J)
    pb0 = jr.normal(k_pb, shape=zeta.b.shape, dtype=jnp.float64)
    pV0 = jr.normal(k_pV, shape=zeta.V.shape, dtype=jnp.float64)

    if tbp is not None:
        xb0 = (zeta.b - m_tau_b) / sig_tau_b
        om_b_kick = omega.b * sig_tau_b
    else:
        xb0 = zeta.b
        om_b_kick = omega.b

    H0_v = 0.5 * (xb0 * xb0 + jnp.sum(zeta.V * zeta.V, axis=-1) + pb0 * pb0 + jnp.sum(pV0 * pV0, axis=-1)) - psi0_v

    gb0, gV0 = _item_grad(zeta.b, zeta.V, m_mid, True)
    pb = pb0 + half_ev * (om_b_kick * gb0)
    pV = pV0 + (half_ev * omega.v)[:, None] * gV0
    xb_c, zV_c = xb0, zeta.V

    def _lf_v_mid(carry, _):
        xbc, zVc, pbc, pVc = carry
        xbn = cs_b * xbc + sn_b * pbc
        pbn = -sn_b * xbc + cs_b * pbc
        zVn = cs_v * zVc + sn_v * pVc
        pVn = -sn_v * zVc + cs_v * pVc
        zbn = (m_tau_b + sig_tau_b * xbn) if (tbp is not None) else xbn
        gbn, gVn = _item_grad(zbn, zVn, m_mid, False)
        pbn = pbn + ev * (om_b_kick * gbn)
        pVn = pVn + (ev * omega.v)[:, None] * gVn
        return (xbn, zVn, pbn, pVn), None

    if l_lf > 1:
        (xb_c, zV_c, pb, pV), _ = jax.lax.scan(_lf_v_mid, (xb_c, zV_c, pb, pV), None, length=l_lf - 1)

    xb_p = cs_b * xb_c + sn_b * pb
    pb_p = -sn_b * xb_c + cs_b * pb
    zV_p = cs_v * zV_c + sn_v * pV
    pV_p = -sn_v * zV_c + cs_v * pV
    zb_p = (m_tau_b + sig_tau_b * xb_p) if (tbp is not None) else xb_p

    m_pv = a_const_e + sb * zb_p[edges.j_idx] + g2 * jnp.sum(zU_e * zV_p[edges.j_idx], axis=-1)
    phi_pv = _feature_from_scores(m_pv, edges, prior.sigma0, likelihood)
    gb_p, gV_p = _item_grad(zb_p, zV_p, m_pv, True)
    pb_p = pb_p + half_ev * (om_b_kick * gb_p)
    pV_p = pV_p + (half_ev * omega.v)[:, None] * gV_p

    psi_pv = jax.ops.segment_sum(phi_pv * inv_z_sc, edges.j_idx, num_segments=J)
    Hp_v = 0.5 * (xb_p * xb_p + jnp.sum(zV_p * zV_p, axis=-1) + pb_p * pb_p + jnp.sum(pV_p * pV_p, axis=-1)) - psi_pv
    log_a_v = H0_v - Hp_v
    valid_v = jnp.isfinite(log_a_v) & jnp.isfinite(Hp_v) & jnp.isfinite(zb_p) & jnp.all(jnp.isfinite(zV_p), axis=-1)
    ap_v = jnp.where(valid_v, jnp.minimum(1.0, jnp.exp(jnp.minimum(log_a_v, 0.0))), 0.0)
    acc_v = jr.uniform(k_accv, shape=(J,), dtype=jnp.float64) < ap_v

    zb_new = jnp.where(acc_v, zb_p, zeta.b)
    zV_new = jnp.where(acc_v[:, None], zV_p, zeta.V)
    acc_v_e = acc_v[edges.j_idx]
    m_new = jnp.where(acc_v_e, m_pv, m_mid)
    phi_new = jnp.where(acc_v_e, phi_pv, phi_mid)
    psi_unsc = jnp.sum(phi_new * inv_z_base)

    return OrdinalParams(a=za_mid, b=zb_new, U=zU_mid, V=zV_new), m_new, phi_new, psi_unsc, ap_u, ap_v


def _apply_gauge_whitened(
    zeta: OrdinalParams,
    prior: PriorSpec,
    key: jax.Array,
    tau: jnp.ndarray | float = 1.0,
    bias_ref: Optional[BiasReference] = None,
) -> OrdinalParams:
    """Apply exact likelihood-invariant gauge Moves 3 & 4 in whitened coordinates (zero edge passes!).
    When `bias_ref` is provided, uses the exact rung-tau Gaussian bias prior pi_tau(a, b) for Move 3
    (while Move 4 on (U, V) always uses the exact N(0, I) prior!).
    """
    k3, k4 = jr.split(key, 2)
    th = unwhiten(zeta, prior)
    if bias_ref is None:
        th = gauge_move3_shift_and_translations(th, prior, k3)
    else:
        I, J, D = th.a.shape[0], th.b.shape[0], th.U.shape[1]
        m_a, sig_a, m_b, sig_b = _tempered_bias_prior_params(jnp.asarray(tau, dtype=jnp.float64), bias_ref)
        a_bar = float(prior.sigma_b) * m_a
        b_bar = float(prior.sigma_b) * m_b
        tau_a = float(prior.inv_sb2) / (sig_a * sig_a)  # (I,)
        tau_b = float(prior.inv_sb2) / (sig_b * sig_b)  # (J,)
        k3a, k3b, k3c = jr.split(k3, 3)

        # 3a. Global bias shift: (a + delta, b - delta)
        P_d = jnp.sum(tau_a) + jnp.sum(tau_b)
        q_d = -jnp.sum(tau_a * (th.a - a_bar)) + jnp.sum(tau_b * (th.b - b_bar))
        delta = (q_d / P_d) + jr.normal(k3a, shape=(), dtype=jnp.float64) / jnp.sqrt(P_d)
        a = th.a + delta
        b = th.b - delta

        # 3b. User-factor translation: (U + eta, b - V eta)
        P_u = (float(I) * prior.inv_g2) * jnp.eye(D, dtype=jnp.float64) + (th.V.T * tau_b[None, :]) @ th.V
        q_u = -prior.inv_g2 * jnp.sum(th.U, axis=0) + th.V.T @ (tau_b * (b - b_bar))
        L_u = jnp.linalg.cholesky(P_u)
        w_u = jax.lax.linalg.triangular_solve(L_u, q_u[:, None], left_side=True, lower=True)[:, 0]
        eta = jax.lax.linalg.triangular_solve(
            L_u, (w_u + jr.normal(k3b, shape=(D,), dtype=jnp.float64))[:, None],
            left_side=True, lower=True, transpose_a=True,
        )[:, 0]
        U = th.U + eta[None, :]
        b = b - th.V @ eta

        # 3c. Movie-factor translation: (V + xi, a - U xi)
        P_v = (float(J) * prior.inv_g2) * jnp.eye(D, dtype=jnp.float64) + (U.T * tau_a[None, :]) @ U
        q_v = -prior.inv_g2 * jnp.sum(th.V, axis=0) + U.T @ (tau_a * (a - a_bar))
        L_v = jnp.linalg.cholesky(P_v)
        w_v = jax.lax.linalg.triangular_solve(L_v, q_v[:, None], left_side=True, lower=True)[:, 0]
        xi = jax.lax.linalg.triangular_solve(
            L_v, (w_v + jr.normal(k3c, shape=(D,), dtype=jnp.float64))[:, None],
            left_side=True, lower=True, transpose_a=True,
        )[:, 0]
        V = th.V + xi[None, :]
        a = a - U @ xi
        th = OrdinalParams(a=a, b=b, U=U, V=V)

    th, _ = gauge_move4_per_factor_scale(th, prior, k4)
    return whiten(th, prior)


# ---------------------------------------------------------------------------
# Batched Active-Rung Mover (Rung 0 Exact Prior + Active Rungs 1..R-1 via vmap Blocks)
# ---------------------------------------------------------------------------


def _compute_phi_lr(
    zeta_lr: OrdinalParams,
    tr: DeviceEdges,
    prior: PriorSpec,
    likelihood: LikelihoodKind,
) -> jnp.ndarray:
    """Compute phi_lr (L_lad, R, n_train) cleanly via sequential scan over R to avoid peak VRAM spikes."""
    L_lad, R = zeta_lr.a.shape[0], zeta_lr.a.shape[1]
    z_flat = jax.tree_util.tree_map(lambda x: x.reshape((L_lad * R,) + x.shape[2:]), zeta_lr)

    def body(_, z1):
        m1 = _latent_scores_zeta(z1, tr, prior)
        return None, _feature_from_scores(m1, tr, prior.sigma0, likelihood)

    _, phi_flat = jax.lax.scan(body, None, z_flat)
    return phi_flat.reshape((L_lad, R, tr.n))


def _make_batched_ladder_mover(
    tr: DeviceEdges,
    prior: PriorSpec,
    L_lad: int,
    R: int,
    n_inner: int,
    l_lf: int,
    step_jitter: float,
    likelihood: LikelihoodKind,
    fast_f32_grad: bool,
    use_barrier: bool,
    rung_block: int,
    bias_ref: Optional[BiasReference] = None,
    cache_phi: bool = False,
):
    """Build compiled mover for L_lad x R ladders:
    - Rung 0 (tau_0 = 0.0): exact i.i.d. reference regeneration from pi_0 (or N(0, I)), 0 leapfrogs.
    - Active rungs r = 1..R-1: batched in chunks of `rung_block` via jax.vmap over (L_lad * (R - 1)).
    - Returns swap potential V_eff = psi_z + log(Pi / pi_0) (equals psi_z when bias_ref is None).
    - When `cache_phi=True`, accepts and returns cached `phi_lr` (L_lad, R, n_train) to skip the
      redundant start-of-sweep erfc evaluation on active rungs!
    """
    I, J, D = tr.I, tr.J, prior.rank
    n_act = L_lad * (R - 1)
    blk = max(1, min(int(rung_block), n_act))
    n_blks = (n_act + blk - 1) // blk
    n_pad = n_blks * blk - n_act

    def _move_one_active(z1, phi_in, inv_z_base, tau1, om1, eu1, ev1, do_gauge, key1):
        if cache_phi:
            m0_init = None
            phi0 = phi_in
        else:
            _, m0_init, phi0 = _eval_psi_and_phi_zeta(z1, inv_z_base, tr, prior, likelihood)

        def inner_body(carry, idx):
            zc, phic, apu_acc, apv_acc = carry
            ks = jr.fold_in(key1, idx)
            zn, _, phin, psin, apu, apv = bipartite_inf_ghmc_step(
                zc, None, phic, inv_z_base, tau1, om1, eu1, ev1, tr, prior, ks,
                likelihood=likelihood, l_lf=l_lf, step_jitter=step_jitter,
                fast_f32_grad=fast_f32_grad, use_barrier=use_barrier, bias_ref=bias_ref,
            )
            return (zn, phin, apu_acc + apu, apv_acc + apv), psin

        if (not cache_phi) and n_inner == 1:
            zf, _, phif, psi_f, apu_f, apv_f = bipartite_inf_ghmc_step(
                z1, m0_init, phi0, inv_z_base, tau1, om1, eu1, ev1, tr, prior, jr.fold_in(key1, 0),
                likelihood=likelihood, l_lf=l_lf, step_jitter=step_jitter,
                fast_f32_grad=fast_f32_grad, use_barrier=use_barrier, bias_ref=bias_ref,
            )
            apu_mean, apv_mean = apu_f, apv_f
        else:
            (zf, phif, apu_sum, apv_sum), psis = jax.lax.scan(
                inner_body,
                (z1, phi0, jnp.zeros((I,), dtype=jnp.float64), jnp.zeros((J,), dtype=jnp.float64)),
                jnp.arange(n_inner, dtype=jnp.int32),
            )
            psi_f = psis[-1]
            apu_mean = apu_sum / float(n_inner)
            apv_mean = apv_sum / float(n_inner)

        zf = jax.lax.cond(
            do_gauge,
            lambda args: _apply_gauge_whitened(args[0], prior, args[1], tau=tau1, bias_ref=bias_ref),
            lambda args: args[0],
            (zf, jr.fold_in(key1, 99991)),
        )
        # Compute V_eff AFTER gauge move (psi_z is gauge-invariant; log(Pi/pi_0) depends on post-gauge a, b!)
        v_eff = psi_f + _bias_ref_log_ratio(zf, bias_ref)
        return zf, phif, v_eff, apu_mean, apv_mean

    def move_all(
        zeta_lr: OrdinalParams,        # (L_lad, R, ...)
        inv_z_base: jnp.ndarray,       # (n_train,)
        taus: jnp.ndarray,             # (R,) with taus[0] == 0.0
        om_r: BipartiteOmega,          # (R, ...)
        eps_u_r: jnp.ndarray,          # (R, I)
        eps_v_r: jnp.ndarray,          # (R, J)
        do_gauge: jnp.ndarray,
        key: jax.Array,
        phi_lr: Optional[jnp.ndarray] = None,
    ):
        k_r0, k_act = jr.split(key, 2)

        # 1. Exact i.i.d. reference regeneration on rung 0 (zero leapfrogs!)
        z_r0 = sample_reference_params(k_r0, I, J, D, bias_ref=bias_ref, prefix=(L_lad,))

        def _eval_r0(z1):
            psi1, _, phi1 = _eval_psi_and_phi_zeta(z1, inv_z_base, tr, prior, likelihood)
            return psi1 + _bias_ref_log_ratio(z1, bias_ref), phi1

        veff_r0, phi_r0 = jax.vmap(_eval_r0)(z_r0)

        # 2. Flatten active rungs r = 1..R-1 across all L_lad ladders -> (n_act, ...)
        z_act = jax.tree_util.tree_map(lambda x: x[:, 1:].reshape((n_act,) + x.shape[2:]), zeta_lr)
        tau_act = jnp.tile(taus[1:], L_lad)  # (n_act,)
        om_act = jax.tree_util.tree_map(
            lambda x: jnp.broadcast_to(x[None, 1:], (L_lad, R - 1) + x.shape[1:]).reshape((n_act,) + x.shape[1:]),
            om_r,
        )
        eu_act = jnp.broadcast_to(eps_u_r[None, 1:], (L_lad, R - 1, I)).reshape((n_act, I))
        ev_act = jnp.broadcast_to(eps_v_r[None, 1:], (L_lad, R - 1, J)).reshape((n_act, J))
        ks_act = jr.split(k_act, n_act)
        phi_act = phi_lr[:, 1:].reshape((n_act, tr.n)) if cache_phi else jnp.zeros((n_act, 1), dtype=jnp.float64)

        if n_pad > 0:
            def _pad0(arr):
                return jnp.concatenate([arr, arr[:n_pad]], axis=0)

            z_act_p = jax.tree_util.tree_map(_pad0, z_act)
            phi_act_p = _pad0(phi_act)
            tau_act_p = _pad0(tau_act)
            om_act_p = jax.tree_util.tree_map(_pad0, om_act)
            eu_act_p = _pad0(eu_act)
            ev_act_p = _pad0(ev_act)
            ks_act_p = _pad0(ks_act)
        else:
            z_act_p, phi_act_p, tau_act_p, om_act_p, eu_act_p, ev_act_p, ks_act_p = (
                z_act, phi_act, tau_act, om_act, eu_act, ev_act, ks_act
            )

        z_blks = jax.tree_util.tree_map(lambda x: x.reshape((n_blks, blk) + x.shape[1:]), z_act_p)
        phi_blks = phi_act_p.reshape((n_blks, blk) + phi_act_p.shape[1:])
        tau_blks = tau_act_p.reshape((n_blks, blk))
        om_blks = jax.tree_util.tree_map(lambda x: x.reshape((n_blks, blk) + x.shape[1:]), om_act_p)
        eu_blks = eu_act_p.reshape((n_blks, blk, I))
        ev_blks = ev_act_p.reshape((n_blks, blk, J))
        k_blks = ks_act_p.reshape((n_blks, blk) + ks_act_p.shape[1:])

        def blk_body(_, inp):
            zb, phib, tb, omb, eub, evb, kb = inp
            zn, phin, veffn, apu, apv = jax.vmap(
                lambda z1, p1, t1, o1, eu1, ev1, k1: _move_one_active(z1, p1, inv_z_base, t1, o1, eu1, ev1, do_gauge, k1)
            )(zb, phib, tb, omb, eub, evb, kb)
            if cache_phi:
                return None, (zn, phin, veffn, apu, apv)
            return None, (zn, jnp.zeros((blk, 1), dtype=jnp.float64), veffn, apu, apv)

        _, (zn_b, phin_b, veff_b, apu_b, apv_b) = jax.lax.scan(
            blk_body, None, (z_blks, phi_blks, tau_blks, om_blks, eu_blks, ev_blks, k_blks)
        )
        z_act_out = jax.tree_util.tree_map(
            lambda x: x.reshape((n_blks * blk,) + x.shape[2:])[:n_act].reshape((L_lad, R - 1) + x.shape[2:]),
            zn_b,
        )
        veff_act_out = veff_b.reshape((n_blks * blk,))[:n_act].reshape((L_lad, R - 1))
        apu_act_out = apu_b.reshape((n_blks * blk, I))[:n_act].reshape((L_lad, R - 1, I))
        apv_act_out = apv_b.reshape((n_blks * blk, J))[:n_act].reshape((L_lad, R - 1, J))

        # Reassemble full (L_lad, R, ...) ladder with rung 0 prepended
        zeta_out = jax.tree_util.tree_map(lambda r0, act: jnp.concatenate([r0[:, None], act], axis=1), z_r0, z_act_out)
        veff_out = jnp.concatenate([veff_r0[:, None], veff_act_out], axis=1)  # (L_lad, R)
        apu_r = jnp.concatenate([jnp.ones((1, I), dtype=jnp.float64), jnp.mean(apu_act_out, axis=0)], axis=0)  # (R, I)
        apv_r = jnp.concatenate([jnp.ones((1, J), dtype=jnp.float64), jnp.mean(apv_act_out, axis=0)], axis=0)  # (R, J)
        if cache_phi:
            phi_act_out = phin_b.reshape((n_blks * blk, tr.n))[:n_act].reshape((L_lad, R - 1, tr.n))
            phi_out = jnp.concatenate([phi_r0[:, None, :], phi_act_out], axis=1)
            return zeta_out, veff_out, apu_r, apv_r, phi_out
        return zeta_out, veff_out, apu_r, apv_r

    return move_all


def _deo_swap_batched(
    zeta_lr: OrdinalParams,   # (L_lad, R, ...)
    psi_lr: jnp.ndarray,      # (L_lad, R) effective swap potential V_eff
    flag_lr: jnp.ndarray,     # (L_lad, R)
    taus: jnp.ndarray,        # (R,)
    parity: jnp.ndarray,      # int32 in {0, 1}
    key: jax.Array,
    phi_lr: Optional[jnp.ndarray] = None,
):
    """Exact non-reversible Deterministic Even-Odd (DEO) parallel tempering swap."""
    L_lad, R = psi_lr.shape
    pair_idx = jnp.arange(R - 1, dtype=jnp.int32)
    base_idx = jnp.broadcast_to(jnp.arange(R, dtype=jnp.int32)[None, :], (L_lad, R))
    lad_rows = jnp.arange(L_lad, dtype=jnp.int32)[:, None]

    d_tau = taus[1:] - taus[:-1]
    log_sw = d_tau[None, :] * (psi_lr[:, :-1] - psi_lr[:, 1:])
    sw_prob = jnp.where(jnp.isfinite(log_sw), jnp.exp(jnp.minimum(0.0, log_sw)), 0.0)
    active = (pair_idx % 2) == parity
    do_swap = (jr.uniform(key, shape=(L_lad, R - 1), dtype=jnp.float64) < sw_prob) & active[None, :]
    left_sw = jnp.pad(do_swap, ((0, 0), (0, 1)), constant_values=False)
    right_sw = jnp.pad(do_swap, ((0, 0), (1, 0)), constant_values=False)
    perm = jnp.where(left_sw, base_idx + 1, jnp.where(right_sw, base_idx - 1, base_idx))

    zeta_n = jax.tree_util.tree_map(lambda a: a[lad_rows, perm], zeta_lr)
    psi_n = psi_lr[lad_rows, perm]
    flag_n = flag_lr[lad_rows, perm]
    if phi_lr is not None:
        phi_n = phi_lr[lad_rows, perm]
        return zeta_n, psi_n, flag_n, jnp.mean(sw_prob, axis=0), active.astype(jnp.float64), phi_n
    return zeta_n, psi_n, flag_n, jnp.mean(sw_prob, axis=0), active.astype(jnp.float64)


# ---------------------------------------------------------------------------
# Predictive Accumulator Helpers (Ordinal 5-Class & Gaussian Mixture)
# ---------------------------------------------------------------------------


def _eval_pred_batch(
    zeta_cold: OrdinalParams,   # (L_lad, ...)
    edges: DeviceEdges,
    prior: PriorSpec,
    likelihood: LikelihoodKind,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Return batch-averaged predictive summary on `edges`:
    - ordinal: (P_5class (n_eval, 5), dummy_zeros (n_eval,))
    - gaussian: (p_dens (n_eval,), cdf_pit (n_eval,))  [exact mixture density & CDF!]
    """
    L_lad = zeta_cold.a.shape[0]
    inv_s0 = 1.0 / float(prior.sigma0)
    norm_c = INV_SQRT2PI * inv_s0

    if likelihood == "ordinal":
        def body(acc, z1):
            m = _latent_scores_zeta(z1, edges, prior)
            P = ordinal_all_class_probs(
                m, sigma0=prior.sigma0, tau1=prior.tau1, tau2=prior.tau2, tau3=prior.tau3, tau4=prior.tau4
            )
            return acc + P, None

        P_sum, _ = jax.lax.scan(body, jnp.zeros((edges.n, 5), dtype=jnp.float64), zeta_cold)
        return P_sum / float(L_lad), jnp.zeros((edges.n,), dtype=jnp.float64)

    y_f = edges.y_int.astype(jnp.float64)

    def body_g(acc, z1):
        p_s, f_s = acc
        m = _latent_scores_zeta(z1, edges, prior)
        r = (y_f - m) * inv_s0
        dens = norm_c * jnp.exp(-0.5 * r * r)
        cdf = 0.5 * erfc(-r * INV_SQRT2)
        return (p_s + dens, f_s + cdf), None

    (p_sum, f_sum), _ = jax.lax.scan(
        body_g,
        (jnp.zeros((edges.n,), dtype=jnp.float64), jnp.zeros((edges.n,), dtype=jnp.float64)),
        zeta_cold,
    )
    return p_sum / float(L_lad), f_sum / float(L_lad)


def evaluate_gaussian_predictions(
    p_dens: np.ndarray,
    cdf_pit: np.ndarray,
    y_true: np.ndarray,
    movie_idx: np.ndarray,
    polarizing_mask: np.ndarray,
    consensus_mask: np.ndarray,
) -> Dict[str, Any]:
    """Evaluate Gaussian mixture predictions: NLL, continuous PIT ECE, Cov50/Cov80/Cov90, extreme shocks."""
    nll_vec = -np.log(np.maximum(np.asarray(p_dens, dtype=np.float64), 1e-300))
    u = np.clip(np.asarray(cdf_pit, dtype=np.float64), 0.0, 1.0)
    grid = np.arange(1, 20, dtype=np.float64) * 0.05

    def _pit(u_sub: np.ndarray) -> Dict[str, float]:
        emp = np.mean(u_sub[:, None] <= grid[None, :], axis=0)
        return {
            "count": int(len(u_sub)),
            "ece_pit": float(np.mean(np.abs(emp - grid))),
            "cov50": float(np.mean((u_sub >= 0.25) & (u_sub <= 0.75))),
            "cov80": float(np.mean((u_sub >= 0.10) & (u_sub <= 0.90))),
            "cov90": float(np.mean((u_sub >= 0.05) & (u_sub <= 0.95))),
        }

    is_pol = polarizing_mask[movie_idx]
    is_con = consensus_mask[movie_idx]
    return {
        "nll": float(np.mean(nll_vec)),
        "nll_pol": float(np.mean(nll_vec[is_pol])),
        "nll_con": float(np.mean(nll_vec[is_con])),
        "max_nll": float(np.max(nll_vec)),
        "n_gt_5_nats": int(np.sum(nll_vec > 5.0)),
        "n_gt_8_nats": int(np.sum(nll_vec > 8.0)),
        "pit_all": _pit(u),
        "pit_polarizing": _pit(u[is_pol]),
        "pit_consensus": _pit(u[is_con]),
    }


# ---------------------------------------------------------------------------
# 1. 60-Second Thermodynamic Barrier Probe (`probe_movielens_nrpt_barrier`)
# ---------------------------------------------------------------------------


def probe_movielens_nrpt_barrier(
    ds: MovieLensDataset,
    prior: PriorSpec,
    d_blend: BipartiteOmega,
    z_target: np.ndarray,
    lam_over_n: float,
    likelihood: LikelihoodKind = "ordinal",
    n_rungs: int = 32,
    n_ladders: int = 2,
    n_adapt_rounds: int = 4,
    sweeps_per_round: int = 60,
    n_eval_sweeps: int = 120,
    n_inner: int = 1,
    l_lf: int = 3,
    step_jitter: float = 0.15,
    z_floor: float = 1e-4,
    fast_f32_grad: bool = False,
    rung_block: int = 8,
    bias_ref: Optional[BiasReference] = None,
    cache_phi: bool = True,
    seed: int = 0,
    label: str = "NRPT-Probe",
) -> Dict[str, Any]:
    """Training-side thermodynamic probe measuring exact Lambda(0 -> 1), Delta_V, transition curve,
    cold/mid energy autocorrelation ac1(V), and recommended rung count R for target swap 0.60.
    """
    t0 = time.perf_counter()
    tr, _, _ = build_edges_for_prior(ds, prior)
    I, J, D = ds.I, ds.J, prior.rank
    R = int(n_rungs)
    L_lad = int(n_ladders)
    assert R >= 4 and R % 2 == 0
    use_cache = bool(cache_phi) and (likelihood == "ordinal") and (L_lad * R <= 180)

    inv_z_base = jnp.asarray(
        float(lam_over_n) / np.maximum(np.asarray(z_target, dtype=np.float64), float(z_floor)),
        dtype=jnp.float64,
    )
    mover = _make_batched_ladder_mover(
        tr, prior, L_lad, R, n_inner=n_inner, l_lf=l_lf, step_jitter=step_jitter,
        likelihood=likelihood, fast_f32_grad=fast_f32_grad, use_barrier=False, rung_block=rung_block,
        bias_ref=bias_ref, cache_phi=use_cache,
    )

    u_grid = np.linspace(0.0, 1.0, R)
    taus_np = u_grid.copy() if (bias_ref is not None) else (u_grid ** 2.5)
    taus_np[0], taus_np[-1] = 0.0, 1.0
    taus_j = jnp.asarray(taus_np, dtype=jnp.float64)
    om_r = omega_from_d_blend(d_blend, taus_j, lam_over_n, bias_ref=bias_ref)

    key = jr.key(710_000 + int(seed) * 19 + R)
    key, k_init = jr.split(key)
    zeta = sample_reference_params(k_init, I, J, D, bias_ref=bias_ref, prefix=(L_lad, R))
    log_eu = jnp.full((R, I), math.log(0.70), dtype=jnp.float64)
    log_ev = jnp.full((R, J), math.log(0.70), dtype=jnp.float64)
    flag = jnp.broadcast_to(jnp.where(jnp.arange(R) >= R // 2, jnp.int32(1), jnp.int32(0))[None, :], (L_lad, R))

    @partial(jax.jit, static_argnames=("n_steps", "adapt_eps"))
    def run_block(z0, leu0, lev0, fl0, tj, om, step_off, rng_k, n_steps: int, adapt_eps: bool):
        phi0 = _compute_phi_lr(z0, tr, prior, likelihood) if use_cache else jnp.zeros((1,), dtype=jnp.float64)

        def body(carry, loc_i):
            zc, phic, leu, lev, fl = carry
            step_i = step_off + loc_i
            k_m, k_sw = jr.split(jr.fold_in(rng_k, loc_i), 2)
            do_g = ((step_i + 1) % 4) == 0
            if use_cache:
                zm, psi_lr, apu_r, apv_r, phim = mover(
                    zc, inv_z_base, tj, om, jnp.exp(leu), jnp.exp(lev), do_g, k_m, phi_lr=phic
                )
                parity = (step_i % 2).astype(jnp.int32)
                zn, psi_n, fl_n, sw_p, sw_act, phin = _deo_swap_batched(zm, psi_lr, fl, tj, parity, k_sw, phi_lr=phim)
            else:
                zm, psi_lr, apu_r, apv_r = mover(zc, inv_z_base, tj, om, jnp.exp(leu), jnp.exp(lev), do_g, k_m)
                parity = (step_i % 2).astype(jnp.int32)
                zn, psi_n, fl_n, sw_p, sw_act = _deo_swap_batched(zm, psi_lr, fl, tj, parity, k_sw)
                phin = phic
            rt_inc = jnp.sum(jnp.where(fl_n[:, R - 1] == 0, jnp.int64(1), jnp.int64(0)))
            fl_n = fl_n.at[:, 0].set(jnp.int32(0)).at[:, R - 1].set(jnp.int32(1))
            if adapt_eps:
                eta = 0.10 / jnp.sqrt(1.0 + step_i.astype(jnp.float64) / 20.0)
                leu_n = jnp.clip(leu + eta * (apu_r - 0.65), math.log(1e-3), math.log(3.0))
                lev_n = jnp.clip(lev + eta * (apv_r - 0.65), math.log(1e-3), math.log(3.0))
            else:
                leu_n, lev_n = leu, lev
            return (zn, phin, leu_n, lev_n, fl_n), (psi_n, sw_p, sw_act, apu_r[R - 1], apv_r[R - 1], rt_inc)

        (zf, _, leuf, levf, flf), (psis, sws, acts, apuc, apvc, rts) = jax.lax.scan(
            body, (z0, phi0, leu0, lev0, fl0), jnp.arange(n_steps, dtype=jnp.int32)
        )
        sw_rate = jnp.sum(sws * acts, axis=0) / jnp.maximum(jnp.sum(acts, axis=0), 1.0)
        return zf, leuf, levf, flf, psis, sw_rate, jnp.mean(apuc), jnp.mean(apvc), jnp.sum(rts)

    step_cnt = 0
    for rd in range(n_adapt_rounds):
        key, kr = jr.split(key)
        zeta, log_eu, log_ev, flag, _, sw_j, apu_c, apv_c, _ = run_block(
            zeta, log_eu, log_ev, flag, taus_j, om_r, jnp.int32(step_cnt), kr, sweeps_per_round, True
        )
        jax.block_until_ready(sw_j)
        step_cnt += sweeps_per_round
        sw_np = np.asarray(sw_j, dtype=np.float64)
        taus_np = _adapt_ladder_syed(taus_np, sw_np)
        taus_j = jnp.asarray(taus_np, dtype=jnp.float64)
        om_r = omega_from_d_blend(d_blend, taus_j, lam_over_n, bias_ref=bias_ref)

    key, ke = jr.split(key)
    zeta, _, _, flag, psis_j, sw_j, apu_c, apv_c, rts_j = run_block(
        zeta, log_eu, log_ev, flag, taus_j, om_r, jnp.int32(step_cnt), ke, n_eval_sweeps, False
    )
    jax.block_until_ready(sw_j)

    psis = np.asarray(psis_j, dtype=np.float64)   # (n_eval, L_lad, R)
    sw_np = np.asarray(sw_j, dtype=np.float64)    # (R - 1,)
    psi_mean = np.mean(psis, axis=(0, 1))         # (R,)
    psi_std = np.std(psis, axis=(0, 1))           # (R,)
    delta_psi = float(psi_mean[-1] - psi_mean[0])
    cs_upper = float(math.sqrt(max(delta_psi, 0.0) / math.pi))

    # Empirical communication barrier: raw sum(1 - alpha) AND exact erfc-inverted barrier
    lam_raw = float(np.sum(1.0 - sw_np))
    # For each pair: alpha = erfc(s/2) => s = 2 * erfcinv(alpha); small-s limit gives Lambda = sum(s) / sqrt(pi)
    sw_clip = np.clip(sw_np, 1e-12, 1.0 - 1e-12)
    s_pair = 2.0 * scipy_erfcinv(sw_clip)
    lam_erfc = float(np.sum(s_pair) / math.sqrt(math.pi))
    # Also thermodynamic integral estimate: (1/sqrt(pi)) * sum_r 0.5*(sigma_r + sigma_{r+1}) * dtau_r
    lam_thermo = float(np.sum(0.5 * (psi_std[:-1] + psi_std[1:]) * np.diff(taus_np)) / math.sqrt(math.pi))

    # Lag-1 autocorrelation of psi on cold & mid rungs (averaged across ladders)
    def _ac1(arr_tl: np.ndarray) -> float:
        vals = []
        for l_i in range(arr_tl.shape[1]):
            x = arr_tl[:, l_i] - np.mean(arr_tl[:, l_i])
            v = float(np.dot(x, x))
            if v > 1e-15:
                vals.append(float(np.dot(x[:-1], x[1:]) / v))
        return float(np.mean(vals)) if vals else float("nan")

    ac1_cold = _ac1(psis[:, :, R - 1])
    ac1_mid = _ac1(psis[:, :, R // 2])
    # Recommended even rung count R for target swap = 0.60: R ~ Lambda / (1 - 0.60) + 1
    lam_est = max(lam_raw, lam_thermo)
    r_rec = int(math.ceil(lam_est / 0.40 + 1.0))
    r_rec = max(8, r_rec + (r_rec % 2))
    wall = time.perf_counter() - t0
    print(
        f"  [{label}] R={R} ni={n_inner} | dPsi={delta_psi:,.1f} (C-S<={cs_upper:.1f}) | "
        f"Lambda(raw/thermo/erfc)={lam_raw:.1f}/{lam_thermo:.1f}/{lam_erfc:.1f} | "
        f"swap=[{sw_np.min():.3f},{sw_np.mean():.3f},{sw_np.max():.3f}] RTs={int(rts_j)} | "
        f"acc_cold={float(apu_c):.3f}/{float(apv_c):.3f} | ac1(mid/cold)={ac1_mid:.3f}/{ac1_cold:.3f} | "
        f"R_rec={r_rec} | wall={wall:.1f}s",
        flush=True,
    )
    return {
        "label": label,
        "lam_over_n": float(lam_over_n),
        "n_rungs_probe": R,
        "n_inner": int(n_inner),
        "delta_psi": delta_psi,
        "cs_upper_bound": cs_upper,
        "lambda_raw": lam_raw,
        "lambda_thermo": lam_thermo,
        "lambda_erfc": lam_erfc,
        "recommended_R_sw60": r_rec,
        "min_swap": float(sw_np.min()),
        "mean_swap": float(sw_np.mean()),
        "max_swap": float(sw_np.max()),
        "eval_rts": int(rts_j),
        "acc_u_cold": float(apu_c),
        "acc_v_cold": float(apv_c),
        "ac1_psi_mid": ac1_mid,
        "ac1_psi_cold": ac1_cold,
        "taus_adapted": taus_np.tolist(),
        "swap_rates": sw_np.tolist(),
        "psi_mean_by_rung": psi_mean.tolist(),
        "psi_std_by_rung": psi_std.tolist(),
        "wall_seconds": float(wall),
    }


# ---------------------------------------------------------------------------
# 2. Primary Solver: `Bipartite-PT-EFP` (Three-Phase High-T DEO-NRPT + inf-GHMC)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MovieLensPTEFPConfig:
    n_cold: int = 1
    n_rungs: int = 96
    n_iters: int = 20_000
    n_inner: int = 1
    l_lf: int = 3
    step_jitter: float = 0.15
    k_gauge: int = 4
    target_accept: float = 0.65
    eps_init: float = 0.70
    adapt_ladder: bool = True
    n_ladder_rounds: int = 5
    adapt_sigma: bool = True
    lam_over_n: float = 1.0
    lam_ramp_start: float = 0.20
    lam_ramp_frac: float = 0.10
    adapt_frac: float = 0.40
    t_ramp_steps: Optional[int] = None
    t_adapt_steps: Optional[int] = None
    short_window: int = 500
    record_online_trace: bool = False
    n_save_tail_draws: int = 0
    z_floor: float = 1e-4
    z0_n_prior_draws: int = 64
    gain_c: float = 2.0
    gain_beta: float = 1.0
    gain_b: float = 500.0
    likelihood: LikelihoodKind = "ordinal"
    fast_f32_grad: bool = False
    use_barrier: bool = False
    rung_block: int = 8
    pred_stride: int = 5
    chunk_size: int = 50
    log_every: int = 1_000
    init_mode: Literal["prior", "bayes"] = "prior"
    seed: int = 0


def run_movielens_pt_efp(
    ds: MovieLensDataset,
    prior: PriorSpec,
    d_blend: BipartiteOmega,
    config: MovieLensPTEFPConfig,
    bayes_init_draws: Optional[List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]] = None,
    bias_ref: Optional[BiasReference] = None,
    cache_phi: bool = True,
    label: str = "Bipartite-PT-EFP",
) -> Dict[str, Any]:
    """Run Three-Phase Adaptive-Ladder DEO-NRPT Bipartite `inf-GHMC` PrO-EFP (`Bipartite-PT-EFP`)."""
    t0 = time.perf_counter()
    tr, va, te = build_edges_for_prior(ds, prior)
    I, J, D = ds.I, ds.J, prior.rank
    L_lad = int(config.n_cold)
    R = int(config.n_rungs)
    T = int(config.n_iters)
    chunk_size = int(config.chunk_size)
    assert R >= 4 and R % 2 == 0
    assert T % chunk_size == 0
    use_cache = bool(cache_phi) and (config.likelihood == "ordinal") and (L_lad * R <= 180)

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

    z_floor = float(config.z_floor)
    lam_target = float(config.lam_over_n)
    lam_start = float(config.lam_ramp_start) * lam_target
    gain_c = float(config.gain_c)
    gain_beta = float(config.gain_beta)
    gain_b = float(config.gain_b)
    target_acc = float(config.target_accept)

    key = jr.key(820_000 + int(config.seed) * 101 + L_lad * 17 + R * 3)
    key, k_z0, k_init = jr.split(key, 3)

    # Safe z_0 from 64 i.i.d. prior draws (or 50/50 blend if bayes init)
    @jax.jit
    def _prior_z0(k_in: jax.Array) -> jnp.ndarray:
        def body(acc, idx):
            z1 = sample_std_normal_params(jr.fold_in(k_in, idx), I, J, D)
            m1 = _latent_scores_zeta(z1, tr, prior)
            return acc + _feature_from_scores(m1, tr, prior.sigma0, config.likelihood), None

        s, _ = jax.lax.scan(body, jnp.zeros((tr.n,), dtype=jnp.float64), jnp.arange(config.z0_n_prior_draws))
        return s / float(config.z0_n_prior_draws)

    z0_prior = _prior_z0(k_z0)
    zeta0 = sample_reference_params(k_init, I, J, D, bias_ref=bias_ref, prefix=(L_lad, R))
    if config.init_mode == "bayes":
        if not bayes_init_draws:
            raise ValueError("bayes_init_draws required when init_mode='bayes'")
        idx_l = np.arange(L_lad) % len(bayes_init_draws)
        th_c = OrdinalParams(
            a=jnp.asarray(np.stack([bayes_init_draws[i][0] for i in idx_l], axis=0), dtype=jnp.float64),
            b=jnp.asarray(np.stack([bayes_init_draws[i][1] for i in idx_l], axis=0), dtype=jnp.float64),
            U=jnp.asarray(np.stack([bayes_init_draws[i][2] for i in idx_l], axis=0), dtype=jnp.float64),
            V=jnp.asarray(np.stack([bayes_init_draws[i][3] for i in idx_l], axis=0), dtype=jnp.float64),
        )
        zc_b = whiten(th_c, prior)
        zeta0 = jax.tree_util.tree_map(lambda arr, val: arr.at[:, R - 1].set(val), zeta0, zc_b)
        # Also evaluate Bayes draws for z0 blend
        n_b0 = min(32, len(bayes_init_draws))
        th_b0 = OrdinalParams(
            a=jnp.asarray(np.stack([bayes_init_draws[i][0] for i in range(n_b0)], axis=0), dtype=jnp.float64),
            b=jnp.asarray(np.stack([bayes_init_draws[i][1] for i in range(n_b0)], axis=0), dtype=jnp.float64),
            U=jnp.asarray(np.stack([bayes_init_draws[i][2] for i in range(n_b0)], axis=0), dtype=jnp.float64),
            V=jnp.asarray(np.stack([bayes_init_draws[i][3] for i in range(n_b0)], axis=0), dtype=jnp.float64),
        )
        zb0 = jax.jit(lambda bs: jnp.mean(jax.vmap(
            lambda th1: _feature_from_scores(latent_scores(th1, tr), tr, prior.sigma0, config.likelihood)
        )(bs), axis=0))(th_b0)
        z0 = jnp.maximum(0.5 * zb0 + 0.5 * z0_prior, z_floor)
    else:
        z0 = jnp.maximum(z0_prior, z_floor)

    u_grid = np.linspace(0.0, 1.0, R)
    taus_np = u_grid.copy() if (bias_ref is not None) else (u_grid ** 2.5)
    taus_np[0], taus_np[-1] = 0.0, 1.0
    taus_j = jnp.asarray(taus_np, dtype=jnp.float64)
    om_r = omega_from_d_blend(d_blend, taus_j, lam_target, bias_ref=bias_ref)

    mover = _make_batched_ladder_mover(
        tr, prior, L_lad, R, n_inner=config.n_inner, l_lf=config.l_lf, step_jitter=config.step_jitter,
        likelihood=config.likelihood, fast_f32_grad=config.fast_f32_grad,
        use_barrier=config.use_barrier, rung_block=config.rung_block,
        bias_ref=bias_ref, cache_phi=use_cache,
    )

    class _Carry(NamedTuple):
        zeta: OrdinalParams
        z: jnp.ndarray                 # (n_train,)
        log_eu: jnp.ndarray            # (R, I)
        log_ev: jnp.ndarray            # (R, J)
        flag: jnp.ndarray              # (L_lad, R)
        rt_tail: jnp.ndarray           # int64
        z_tail_sum: jnp.ndarray        # (n_train,)
        z_tail_cnt: jnp.ndarray        # int64
        pred_val_1: jnp.ndarray        # (n_val, 5) ordinal OR (n_val,) gaussian dens
        pred_val_2: jnp.ndarray        # (n_val,) gaussian cdf (zeros for ordinal)
        pred_test_1: jnp.ndarray
        pred_test_2: jnp.ndarray
        pred_cnt: jnp.ndarray          # int64
        step_t: jnp.ndarray            # int64

    pv_shape = (va.n, 5) if config.likelihood == "ordinal" else (va.n,)
    pt_shape = (te.n, 5) if config.likelihood == "ordinal" else (te.n,)
    rec_trace = bool(config.record_online_trace) and (config.likelihood == "ordinal")

    @jax.jit
    def run_chunk(c0: _Carry, tj: jnp.ndarray, om: BipartiteOmega, rng_k: jax.Array):
        phi0 = _compute_phi_lr(c0.zeta, tr, prior, config.likelihood) if use_cache else jnp.zeros((1,), dtype=jnp.float64)

        def body(carry, loc_i):
            if rec_trace:
                st, phic, pv_ch, pt_ch, ch_pcnt = carry
            else:
                st, phic = carry
                pv_ch = pt_ch = ch_pcnt = None
            t = st.step_t
            t_f = t.astype(jnp.float64)
            k_m, k_sw = jr.split(jr.fold_in(rng_k, loc_i), 2)

            frac = jnp.minimum(1.0, (t_f + 1.0) / float(max(t_ramp, 1)))
            lam_t = lam_start + (lam_target - lam_start) * frac
            inv_z_base = lam_t / jnp.maximum(st.z, z_floor)
            do_g = ((t + 1) % config.k_gauge) == 0
            parity = (t % 2).astype(jnp.int32)

            if use_cache:
                zm, psi_lr, apu_r, apv_r, phim = mover(
                    st.zeta, inv_z_base, tj, om, jnp.exp(st.log_eu), jnp.exp(st.log_ev), do_g, k_m, phi_lr=phic
                )
                zn, _, fl_n, sw_p, sw_act, phin = _deo_swap_batched(zm, psi_lr, st.flag, tj, parity, k_sw, phi_lr=phim)
                phi_cold = phin[:, R - 1]
                z_cold = jax.tree_util.tree_map(lambda x: x[:, R - 1], zn)
            else:
                zm, psi_lr, apu_r, apv_r = mover(
                    st.zeta, inv_z_base, tj, om, jnp.exp(st.log_eu), jnp.exp(st.log_ev), do_g, k_m
                )
                zn, _, fl_n, sw_p, sw_act = _deo_swap_batched(zm, psi_lr, st.flag, tj, parity, k_sw)
                phin = phic
                z_cold = jax.tree_util.tree_map(lambda x: x[:, R - 1], zn)
                phi_cold = jax.vmap(
                    lambda z1: _feature_from_scores(_latent_scores_zeta(z1, tr, prior), tr, prior.sigma0, config.likelihood)
                )(z_cold)

            t_next = t + jnp.int64(1)
            in_tail = t_next > tail_start
            rt_inc = jnp.sum(jnp.where(fl_n[:, R - 1] == 0, jnp.int64(1), jnp.int64(0)))
            rt_tail_n = st.rt_tail + jnp.where(in_tail, rt_inc, jnp.int64(0))
            fl_n = fl_n.at[:, 0].set(jnp.int32(0)).at[:, R - 1].set(jnp.int32(1))

            # Cold-rung Robbins-Monro dual update
            mu_hat = jnp.mean(phi_cold, axis=0)
            gamma_t = jnp.minimum(1.0, gain_c / jnp.power(t_f + gain_b, gain_beta))
            z_next = (1.0 - gamma_t) * st.z + gamma_t * mu_hat

            # Phase-B per-rung per-node step adaptation (decay counter resets at t_ramp!)
            eta = 0.08 / jnp.sqrt(1.0 + jnp.maximum(0.0, t_f - float(t_ramp)) / 25.0)
            leu_cand = jnp.clip(st.log_eu + eta * (apu_r - target_acc), math.log(1e-3), math.log(3.0))
            lev_cand = jnp.clip(st.log_ev + eta * (apv_r - target_acc), math.log(1e-3), math.log(3.0))
            in_ad = t < t_adapt
            leu_n = jnp.where(in_ad, leu_cand, st.log_eu)
            lev_n = jnp.where(in_ad, lev_cand, st.log_ev)

            # Polyak-Ruppert tail dual sum & strided held-out cloud prediction
            z_ts_n = jnp.where(in_tail, st.z_tail_sum + z_next, st.z_tail_sum)
            z_tc_n = st.z_tail_cnt + jnp.where(in_tail, jnp.int64(1), jnp.int64(0))

            do_stride = (t_next % config.pred_stride) == 0
            do_pred = in_tail & do_stride

            if rec_trace:
                def _add_p_rec(args):
                    pv1, pv2, pt1, pt2, pvc, ptc, zc = args
                    nv1, nv2 = _eval_pred_batch(zc, va, prior, config.likelihood)
                    nt1, nt2 = _eval_pred_batch(zc, te, prior, config.likelihood)
                    return (
                        jnp.where(in_tail, pv1 + nv1, pv1),
                        jnp.where(in_tail, pv2 + nv2, pv2),
                        jnp.where(in_tail, pt1 + nt1, pt1),
                        jnp.where(in_tail, pt2 + nt2, pt2),
                        pvc + nv1,
                        ptc + nt1,
                    )

                pv1_n, pv2_n, pt1_n, pt2_n, pvc_n, ptc_n = jax.lax.cond(
                    do_stride,
                    _add_p_rec,
                    lambda a: (a[0], a[1], a[2], a[3], a[4], a[5]),
                    (st.pred_val_1, st.pred_val_2, st.pred_test_1, st.pred_test_2, pv_ch, pt_ch, z_cold),
                )
                ch_pcnt_n = ch_pcnt + jnp.where(do_stride, jnp.int64(1), jnp.int64(0))
            else:
                def _add_p(args):
                    pv1, pv2, pt1, pt2, zc = args
                    nv1, nv2 = _eval_pred_batch(zc, va, prior, config.likelihood)
                    nt1, nt2 = _eval_pred_batch(zc, te, prior, config.likelihood)
                    return pv1 + nv1, pv2 + nv2, pt1 + nt1, pt2 + nt2

                pv1_n, pv2_n, pt1_n, pt2_n = jax.lax.cond(
                    do_pred, _add_p, lambda a: (a[0], a[1], a[2], a[3]),
                    (st.pred_val_1, st.pred_val_2, st.pred_test_1, st.pred_test_2, z_cold),
                )
                pvc_n, ptc_n, ch_pcnt_n = pv_ch, pt_ch, ch_pcnt
            pcnt_n = st.pred_cnt + jnp.where(do_pred, jnp.int64(1), jnp.int64(0))

            # Per-rung isotropic moments for Phase-B empirical omega_r refinement
            m1_a = jnp.mean(zn.a, axis=0)            # (R, I)
            m2_a = jnp.mean(zn.a * zn.a, axis=0)
            m1_b = jnp.mean(zn.b, axis=0)            # (R, J)
            m2_b = jnp.mean(zn.b * zn.b, axis=0)
            m2_u = jnp.mean(zn.U * zn.U, axis=(0, 3))  # (R, I) isotropic across D!
            m2_v = jnp.mean(zn.V * zn.V, axis=(0, 3))  # (R, J)

            st_n = _Carry(
                zeta=zn, z=z_next, log_eu=leu_n, log_ev=lev_n, flag=fl_n, rt_tail=rt_tail_n,
                z_tail_sum=z_ts_n, z_tail_cnt=z_tc_n,
                pred_val_1=pv1_n, pred_val_2=pv2_n, pred_test_1=pt1_n, pred_test_2=pt2_n,
                pred_cnt=pcnt_n, step_t=t_next,
            )
            out_s = (
                jnp.mean(apu_r[R - 1]), jnp.mean(apv_r[R - 1]), sw_p, sw_act,
                m1_a, m2_a, m1_b, m2_b, m2_u, m2_v,
            )
            if rec_trace:
                return (st_n, phin, pvc_n, ptc_n, ch_pcnt_n), out_s
            return (st_n, phin), out_s

        if rec_trace:
            (st_f, _, pvc_f, ptc_f, ch_pcnt_f), (apuc, apvc, swh, acth, m1a, m2a, m1b, m2b, m2u, m2v) = jax.lax.scan(
                body,
                (c0, phi0, jnp.zeros(pv_shape, dtype=jnp.float64), jnp.zeros(pt_shape, dtype=jnp.float64), jnp.int64(0)),
                jnp.arange(chunk_size, dtype=jnp.int64),
            )
            denom = jnp.maximum(ch_pcnt_f, jnp.int64(1)).astype(jnp.float64)
            return (
                st_f,
                jnp.mean(apuc),
                jnp.mean(apvc),
                jnp.sum(swh * acth, axis=0),
                jnp.sum(acth, axis=0),
                jnp.mean(m1a, axis=0),
                jnp.mean(m2a, axis=0),
                jnp.mean(m1b, axis=0),
                jnp.mean(m2b, axis=0),
                jnp.mean(m2u, axis=0),
                jnp.mean(m2v, axis=0),
                pvc_f / denom,
                ptc_f / denom,
            )

        (st_f, _), (apuc, apvc, swh, acth, m1a, m2a, m1b, m2b, m2u, m2v) = jax.lax.scan(
            body, (c0, phi0), jnp.arange(chunk_size, dtype=jnp.int64)
        )
        return (
            st_f,
            jnp.mean(apuc),
            jnp.mean(apvc),
            jnp.sum(swh * acth, axis=0),
            jnp.sum(acth, axis=0),
            jnp.mean(m1a, axis=0),
            jnp.mean(m2a, axis=0),
            jnp.mean(m1b, axis=0),
            jnp.mean(m2b, axis=0),
            jnp.mean(m2u, axis=0),
            jnp.mean(m2v, axis=0),
        )

    flag0 = jnp.broadcast_to(jnp.where(jnp.arange(R) >= R // 2, jnp.int32(1), jnp.int32(0))[None, :], (L_lad, R))
    state = _Carry(
        zeta=zeta0,
        z=z0,
        log_eu=jnp.full((R, I), math.log(config.eps_init), dtype=jnp.float64),
        log_ev=jnp.full((R, J), math.log(config.eps_init), dtype=jnp.float64),
        flag=flag0,
        rt_tail=jnp.int64(0),
        z_tail_sum=jnp.zeros((tr.n,), dtype=jnp.float64),
        z_tail_cnt=jnp.int64(0),
        pred_val_1=jnp.zeros(pv_shape, dtype=jnp.float64),
        pred_val_2=jnp.zeros((va.n,), dtype=jnp.float64),
        pred_test_1=jnp.zeros(pt_shape, dtype=jnp.float64),
        pred_test_2=jnp.zeros((te.n,), dtype=jnp.float64),
        pred_cnt=jnp.int64(0),
        step_t=jnp.int64(0),
    )

    # Precompute 5 Syed ladder round boundaries inside [t_ramp, t_adapt)
    n_rds = max(1, int(config.n_ladder_rounds))
    adapt_steps = t_adapt - t_ramp
    rd_len = max(chunk_size, (adapt_steps // n_rds // chunk_size) * chunk_size)
    ladder_update_steps = {
        t_ramp + rd * rd_len for rd in range(1, n_rds) if (t_ramp + rd * rd_len) < t_adapt
    } if (config.adapt_ladder and adapt_steps > 0) else set()

    rd_sw_num = np.zeros(R - 1, dtype=np.float64)
    rd_sw_den = np.zeros(R - 1, dtype=np.float64)
    rd_m1a = np.zeros((R, I), dtype=np.float64)
    rd_m2a = np.zeros((R, I), dtype=np.float64)
    rd_m1b = np.zeros((R, J), dtype=np.float64)
    rd_m2b = np.zeros((R, J), dtype=np.float64)
    rd_m2u = np.zeros((R, I), dtype=np.float64)
    rd_m2v = np.zeros((R, J), dtype=np.float64)
    rd_cnt = 0
    rd_idx = 0

    tail_sw_num = np.zeros(R - 1, dtype=np.float64)
    tail_sw_den = np.zeros(R - 1, dtype=np.float64)
    tail_ap_u, tail_ap_v = [], []

    from pro_efp.movielens.eval import OnlineOrdinalTraceTracker

    @jax.jit
    def _eval_cold_preds(z_cold_b: OrdinalParams):
        pv1, _ = _eval_pred_batch(z_cold_b, va, prior, config.likelihood)
        pt1, _ = _eval_pred_batch(z_cold_b, te, prior, config.likelihood)
        return pv1, pt1

    tracker = (
        OnlineOrdinalTraceTracker(ds.test_y, T, chunk_size, short_window=int(config.short_window))
        if rec_trace else None
    )

    n_save_draws = max(0, int(config.n_save_tail_draws))
    saved_a: List[np.ndarray] = []
    saved_b: List[np.ndarray] = []
    saved_U: List[np.ndarray] = []
    saved_V: List[np.ndarray] = []
    saved_iter: List[np.ndarray] = []
    saved_pid: List[np.ndarray] = []
    tail_chunk_steps = [c * chunk_size for c in range(1, T // chunk_size + 1) if c * chunk_size > tail_start]
    if n_save_draws > 0 and tail_chunk_steps:
        n_snaps = min(len(tail_chunk_steps), max(1, math.ceil(n_save_draws / max(1, L_lad))))
        draw_save_steps = set(int(tail_chunk_steps[i]) for i in np.linspace(0, len(tail_chunk_steps) - 1, n_snaps, dtype=int))
    else:
        draw_save_steps = set()

    # Pre-compile run_chunk BEFORE pure GPU timer starts
    t_jit0 = time.perf_counter()
    compiled_chunk = run_chunk.lower(state, taus_j, om_r, key).compile()
    jit_seconds = float(time.perf_counter() - t_jit0)
    if tracker is not None:
        z_c0 = jax.tree_util.tree_map(lambda x: x[:, R - 1], state.zeta)
        _, pt0 = _eval_cold_preds(z_c0)
        tracker.record_init(np.asarray(pt0, dtype=np.float64))

    gpu_wall_cum = 0.0
    n_chunks = T // chunk_size
    for _ in range(n_chunks):
        key, k_ch = jr.split(key)
        t_c0 = time.perf_counter()
        if rec_trace:
            state, apu_c, apv_c, swn, swd, m1a, m2a, m1b, m2b, m2u, m2v, pv_ch_j, pt_ch_j = compiled_chunk(state, taus_j, om_r, k_ch)
        else:
            state, apu_c, apv_c, swn, swd, m1a, m2a, m1b, m2b, m2u, m2v = compiled_chunk(state, taus_j, om_r, k_ch)
            pv_ch_j = pt_ch_j = None
        jax.block_until_ready(apu_c)
        gpu_wall_cum += time.perf_counter() - t_c0
        cur_step = int(state.step_t)
        swn_np = np.asarray(swn, dtype=np.float64)
        swd_np = np.asarray(swd, dtype=np.float64)

        if tracker is not None and pv_ch_j is not None and pt_ch_j is not None:
            pvl_np = ptl_np = None
            if (cur_step in tracker.milestones) or (cur_step == T):
                z_cc = jax.tree_util.tree_map(lambda x: x[:, R - 1], state.zeta)
                pvl, ptl = _eval_cold_preds(z_cc)
                pvl_np = np.asarray(pvl, dtype=np.float64)
                ptl_np = np.asarray(ptl, dtype=np.float64)
            tracker.update(
                cur_step, gpu_wall_cum,
                np.asarray(pv_ch_j, dtype=np.float64),
                np.asarray(pt_ch_j, dtype=np.float64),
                P_val_last=pvl_np, P_test_last=ptl_np,
            )

        if cur_step in draw_save_steps:
            z_cc = jax.tree_util.tree_map(lambda x: x[:, R - 1], state.zeta)
            th_c = unwhiten(z_cc, prior)
            saved_a.append(np.asarray(th_c.a, dtype=np.float32))
            saved_b.append(np.asarray(th_c.b, dtype=np.float32))
            saved_U.append(np.asarray(th_c.U, dtype=np.float32))
            saved_V.append(np.asarray(th_c.V, dtype=np.float32))
            saved_iter.append(np.full((L_lad,), cur_step, dtype=np.int64))
            saved_pid.append(np.arange(L_lad, dtype=np.int64))

        if t_ramp < cur_step <= t_adapt:
            rd_sw_num += swn_np
            rd_sw_den += swd_np
            rd_m1a += np.asarray(m1a, dtype=np.float64)
            rd_m2a += np.asarray(m2a, dtype=np.float64)
            rd_m1b += np.asarray(m1b, dtype=np.float64)
            rd_m2b += np.asarray(m2b, dtype=np.float64)
            rd_m2u += np.asarray(m2u, dtype=np.float64)
            rd_m2v += np.asarray(m2v, dtype=np.float64)
            rd_cnt += 1

        if cur_step in ladder_update_steps and rd_cnt > 0:
            sw_rd = rd_sw_num / np.maximum(rd_sw_den, 1.0)
            taus_np = _adapt_ladder_syed(taus_np, sw_rd)
            taus_j = jnp.asarray(taus_np, dtype=jnp.float64)
            rd_idx += 1
            om0 = omega_from_d_blend(d_blend, taus_j, lam_target, bias_ref=bias_ref)
            if config.adapt_sigma and rd_idx <= (n_rds - 2):
                va_r = np.maximum(rd_m2a / rd_cnt - (rd_m1a / rd_cnt) ** 2, 1e-5)
                vb_r = np.maximum(rd_m2b / rd_cnt - (rd_m1b / rd_cnt) ** 2, 1e-5)
                if bias_ref is not None:
                    one_m = (1.0 - taus_np)[:, None]
                    vtau_a = 1.0 / (taus_np[:, None] + one_m / (np.asarray(bias_ref.s_a)[None, :] ** 2))
                    vtau_b = 1.0 / (taus_np[:, None] + one_m / (np.asarray(bias_ref.s_b)[None, :] ** 2))
                    va_r = va_r / vtau_a
                    vb_r = vb_r / vtau_b
                om0_a = np.asarray(om0.a, dtype=np.float64)
                om0_b = np.asarray(om0.b, dtype=np.float64)
                oma = np.clip(np.sqrt(0.5 * va_r + 0.5 * (om0_a ** 2)), 0.35 * om0_a, 3.0 * om0_a)
                omb = np.clip(np.sqrt(0.5 * vb_r + 0.5 * (om0_b ** 2)), 0.35 * om0_b, 3.0 * om0_b)
                oma[0], omb[0] = 1.0, 1.0
                # For O(D)-symmetric latent factors (U, V), conditional block curvature is governed by
                # temperature-scaled conditional Fisher om0.u / om0.v (not O(D)-marginal E[zeta_u^2])!
                om_r = BipartiteOmega(
                    a=jnp.asarray(oma, dtype=jnp.float64),
                    b=jnp.asarray(omb, dtype=jnp.float64),
                    u=om0.u,
                    v=om0.v,
                )
            else:
                om_r = om0
            print(
                f"  [{label}] Phase-B round {rd_idx}/{n_rds - 1} @ step={cur_step} | "
                f"swap=[{sw_rd.min():.3f},{sw_rd.mean():.3f},{sw_rd.max():.3f}] | "
                f"acc_cold={float(apu_c):.3f}/{float(apv_c):.3f} | t={time.perf_counter() - t0:.1f}s",
                flush=True,
            )
            rd_sw_num.fill(0.0); rd_sw_den.fill(0.0)
            rd_m1a.fill(0.0); rd_m2a.fill(0.0); rd_m1b.fill(0.0); rd_m2b.fill(0.0)
            rd_m2u.fill(0.0); rd_m2v.fill(0.0); rd_cnt = 0

        if cur_step > tail_start:
            tail_sw_num += swn_np
            tail_sw_den += swd_np
            tail_ap_u.append(float(apu_c))
            tail_ap_v.append(float(apv_c))

        if cur_step % config.log_every == 0 or cur_step == T:
            sw_cur = swn_np / np.maximum(swd_np, 1.0)
            print(
                f"  [{label}] step={cur_step:6d}/{T} | acc_cold={float(apu_c):.3f}/{float(apv_c):.3f} | "
                f"sw=[{sw_cur.min():.2f},{sw_cur.mean():.2f}] | rt_tail={int(state.rt_tail)} | "
                f"min_z={float(jnp.min(state.z)):.3e} | t={time.perf_counter() - t0:.1f}s",
                flush=True,
            )

    wall = time.perf_counter() - t0
    z_cnt = max(1, int(state.z_tail_cnt))
    p_cnt = max(1, int(state.pred_cnt))
    z_bar = np.asarray(state.z_tail_sum, dtype=np.float64) / float(z_cnt)
    z_final = np.asarray(state.z, dtype=np.float64)
    drift_dl = bregman_d_l(z_final, z_bar, z_floor=z_floor)
    sw_tail = tail_sw_num / np.maximum(tail_sw_den, 1.0)

    pred_val_1 = np.asarray(state.pred_val_1, dtype=np.float64) / float(p_cnt)
    pred_val_2 = np.asarray(state.pred_val_2, dtype=np.float64) / float(p_cnt)
    pred_test_1 = np.asarray(state.pred_test_1, dtype=np.float64) / float(p_cnt)
    pred_test_2 = np.asarray(state.pred_test_2, dtype=np.float64) / float(p_cnt)

    if config.likelihood == "ordinal":
        val_nll = float(-np.mean(np.log(np.maximum(pred_val_1[np.arange(ds.n_val), ds.val_y - 1], 1e-300))))
        test_nll = float(-np.mean(np.log(np.maximum(pred_test_1[np.arange(ds.n_test), ds.test_y - 1], 1e-300))))
    else:
        val_nll = float(-np.mean(np.log(np.maximum(pred_val_1, 1e-300))))
        test_nll = float(-np.mean(np.log(np.maximum(pred_test_1, 1e-300))))

    cold_th = unwhiten(jax.tree_util.tree_map(lambda x: x[:, R - 1], state.zeta), prior)
    n_floored = int(np.sum(z_bar <= z_floor))
    print(
        f"[{label}] DONE | N_cold={L_lad} R={R} T={T} lam/n={lam_target:.4f} | "
        f"val={val_nll:.5f} test={test_nll:.5f} | acc={np.mean(tail_ap_u):.3f}/{np.mean(tail_ap_v):.3f} | "
        f"sw_tail=[{sw_tail.min():.3f},{sw_tail.mean():.3f}] RT_tail={int(state.rt_tail)} | "
        f"drift_DL={drift_dl:.3e} min_zbar={z_bar.min():.3e} (fl={n_floored}) | wall={wall:.1f}s",
        flush=True,
    )
    out = {
        "method": label,
        "likelihood": config.likelihood,
        "rank": D,
        "n_cold": L_lad,
        "n_rungs": R,
        "n_iters": T,
        "n_inner": int(config.n_inner),
        "lam_over_n": lam_target,
        "gain": (gain_c, gain_beta, gain_b),
        "val_nll": val_nll,
        "test_nll": test_nll,
        "acc_u_tail": float(np.mean(tail_ap_u)) if tail_ap_u else float("nan"),
        "acc_v_tail": float(np.mean(tail_ap_v)) if tail_ap_v else float("nan"),
        "min_swap_tail": float(sw_tail.min()),
        "mean_swap_tail": float(sw_tail.mean()),
        "round_trips_tail": int(state.rt_tail),
        "drift_dl": drift_dl,
        "min_z_bar": float(z_bar.min()),
        "n_floored_zbar": n_floored,
        "taus_frozen": taus_np.tolist(),
        "wall_seconds": float(wall),
        "gpu_wall_seconds": float(gpu_wall_cum),
        "jit_seconds": jit_seconds,
        "z_bar": z_bar,
        "z_final": z_final,
        "online_trace": tracker.rows if tracker is not None else None,
        "saved_draws": (
            {
                "a": np.concatenate(saved_a, axis=0),
                "b": np.concatenate(saved_b, axis=0),
                "U": np.concatenate(saved_U, axis=0),
                "V": np.concatenate(saved_V, axis=0),
                "iter_id": np.concatenate(saved_iter, axis=0),
                "particle_id": np.concatenate(saved_pid, axis=0),
            }
            if (n_save_draws > 0 and saved_a) else None
        ),
        "final_cold_bank": (
            np.asarray(cold_th.a, dtype=np.float64),
            np.asarray(cold_th.b, dtype=np.float64),
            np.asarray(cold_th.U, dtype=np.float64),
            np.asarray(cold_th.V, dtype=np.float64),
        ),
    }
    if config.likelihood == "ordinal":
        out["P_val"] = pred_val_1
        out["P_test"] = pred_test_1
        if tracker is not None:
            pv_sh, pt_sh = tracker.get_short_preds()
            pv_ls, pt_ls = tracker.get_last_preds()
            out["P_val_short"] = pv_sh
            out["P_test_short"] = pt_sh
            out["P_val_last"] = pv_ls
            out["P_test_last"] = pt_ls
        else:
            z_cf = jax.tree_util.tree_map(lambda x: x[:, R - 1], state.zeta)
            pvl, ptl = _eval_cold_preds(z_cf)
            out["P_val_last"] = np.asarray(pvl, dtype=np.float64)
            out["P_test_last"] = np.asarray(ptl, dtype=np.float64)
    else:
        out["p_dens_val"] = pred_val_1
        out["cdf_pit_val"] = pred_val_2
        out["p_dens_test"] = pred_test_1
        out["cdf_pit_test"] = pred_test_2
    return out


# ---------------------------------------------------------------------------
# 3. Standalone Frozen-Q_z Certifier: `Bipartite-NRPT` (4 Ladders, tau_0 = 0.0)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BipartiteNRPTCertConfig:
    n_ladders: int = 4
    n_rungs: int = 96
    n_adapt_rounds: int = 5
    sweeps_per_adapt_round: int = 150
    n_equil_sweeps: int = 200
    n_keep: int = 1_500
    n_inner: int = 1
    l_lf: int = 3
    step_jitter: float = 0.15
    k_gauge: int = 4
    target_accept: float = 0.65
    eps_init: float = 0.70
    adapt_sigma: bool = True
    lam_over_n: float = 1.0
    z_floor: float = 1e-4
    likelihood: LikelihoodKind = "ordinal"
    fast_f32_grad: bool = False
    rung_block: int = 8
    chunk_size: int = 50
    seed: int = 0


def certify_movielens_bipartite_nrpt(
    ds: MovieLensDataset,
    prior: PriorSpec,
    d_blend: BipartiteOmega,
    z_bar: np.ndarray,
    config: BipartiteNRPTCertConfig,
    bias_ref: Optional[BiasReference] = None,
    cache_phi: bool = True,
    label: str = "Bipartite-NRPT-Cert",
) -> Dict[str, Any]:
    """Certify frozen Q_{z_bar} with K_lad independent DEO-NRPT ladders (tau_0 = 0.0, Bipartite inf-GHMC)."""
    t0 = time.perf_counter()
    tr, va, te = build_edges_for_prior(ds, prior)
    I, J, D = ds.I, ds.J, prior.rank
    K_lad = int(config.n_ladders)
    R = int(config.n_rungs)
    assert K_lad >= 2 and K_lad % 2 == 0
    assert R >= 4 and R % 2 == 0
    assert config.n_keep % config.chunk_size == 0
    use_cache = bool(cache_phi) and (config.likelihood == "ordinal") and (K_lad * R <= 180)

    inv_z_base = jnp.asarray(
        float(config.lam_over_n) / np.maximum(np.asarray(z_bar, dtype=np.float64), float(config.z_floor)),
        dtype=jnp.float64,
    )
    mover = _make_batched_ladder_mover(
        tr, prior, K_lad, R, n_inner=config.n_inner, l_lf=config.l_lf, step_jitter=config.step_jitter,
        likelihood=config.likelihood, fast_f32_grad=config.fast_f32_grad, use_barrier=False,
        rung_block=config.rung_block, bias_ref=bias_ref, cache_phi=use_cache,
    )

    probe_idx = jnp.asarray(ds.rhat_probe_idx, dtype=jnp.int32)
    n_pr = int(probe_idx.shape[0])
    probe_i, probe_j, probe_y = te.i_idx[probe_idx], te.j_idx[probe_idx], te.y_int[probe_idx]
    sb, g2 = float(prior.sigma_b), float(prior.gamma2)
    inv_s0 = 1.0 / float(prior.sigma0)

    def _cold_probe_diag(z_cold: OrdinalParams, veff_cold: jnp.ndarray) -> jnp.ndarray:
        """Return (K_lad, 1 + n_pr): [exact unnormalized log_q_z, held-out rating probabilities/densities]."""
        def one(z1, veff1):
            lpri = -0.5 * (jnp.sum(z1.a * z1.a) + jnp.sum(z1.b * z1.b) + jnp.sum(z1.U * z1.U) + jnp.sum(z1.V * z1.V))
            psi1 = veff1 - _bias_ref_log_ratio(z1, bias_ref)
            lq = psi1 + lpri
            m_pr = te.mu0 + sb * (z1.a[probe_i] + z1.b[probe_j]) + g2 * jnp.sum(z1.U[probe_i] * z1.V[probe_j], axis=-1)
            if config.likelihood == "ordinal":
                P_pr = ordinal_all_class_probs(
                    m_pr, sigma0=prior.sigma0, tau1=prior.tau1, tau2=prior.tau2, tau3=prior.tau3, tau4=prior.tau4
                )
                p_pr = P_pr[jnp.arange(n_pr), probe_y - 1]
            else:
                r_pr = (probe_y.astype(jnp.float64) - m_pr) * inv_s0
                p_pr = (INV_SQRT2PI * inv_s0) * jnp.exp(-0.5 * r_pr * r_pr)
            return jnp.concatenate([jnp.array([lq], dtype=jnp.float64), p_pr])

        return jax.vmap(one)(z_cold, veff_cold)

    u_grid = np.linspace(0.0, 1.0, R)
    taus_np = u_grid.copy() if (bias_ref is not None) else (u_grid ** 2.5)
    taus_np[0], taus_np[-1] = 0.0, 1.0
    taus_j = jnp.asarray(taus_np, dtype=jnp.float64)
    om_r = omega_from_d_blend(d_blend, taus_j, config.lam_over_n, bias_ref=bias_ref)

    key = jr.key(910_000 + int(config.seed) * 41 + R)
    key, k_init = jr.split(key)
    zeta = sample_reference_params(k_init, I, J, D, bias_ref=bias_ref, prefix=(K_lad, R))
    log_eu = jnp.full((R, I), math.log(config.eps_init), dtype=jnp.float64)
    log_ev = jnp.full((R, J), math.log(config.eps_init), dtype=jnp.float64)
    flag = jnp.broadcast_to(jnp.where(jnp.arange(R) >= R // 2, jnp.int32(1), jnp.int32(0))[None, :], (K_lad, R))

    @partial(jax.jit, static_argnames=("n_steps", "adapt_eps"))
    def run_adapt_or_eq(z0, leu0, lev0, fl0, tj, om, step_off, rng_k, n_steps: int, adapt_eps: bool):
        phi0 = _compute_phi_lr(z0, tr, prior, config.likelihood) if use_cache else jnp.zeros((1,), dtype=jnp.float64)
        z_a0 = jnp.zeros((R, I), dtype=jnp.float64)
        z_b0 = jnp.zeros((R, J), dtype=jnp.float64)

        def body(carry, loc_i):
            zc, phic, leu, lev, fl, s_m1a, s_m2a, s_m1b, s_m2b, s_m2u, s_m2v = carry
            step_i = step_off + loc_i
            k_m, k_sw = jr.split(jr.fold_in(rng_k, loc_i), 2)
            do_g = ((step_i + 1) % config.k_gauge) == 0
            parity = (step_i % 2).astype(jnp.int32)
            if use_cache:
                zm, psi_lr, apu_r, apv_r, phim = mover(
                    zc, inv_z_base, tj, om, jnp.exp(leu), jnp.exp(lev), do_g, k_m, phi_lr=phic
                )
                zn, _, fl_n, sw_p, sw_act, phin = _deo_swap_batched(zm, psi_lr, fl, tj, parity, k_sw, phi_lr=phim)
            else:
                zm, psi_lr, apu_r, apv_r = mover(zc, inv_z_base, tj, om, jnp.exp(leu), jnp.exp(lev), do_g, k_m)
                zn, _, fl_n, sw_p, sw_act = _deo_swap_batched(zm, psi_lr, fl, tj, parity, k_sw)
                phin = phic
            fl_n = fl_n.at[:, 0].set(jnp.int32(0)).at[:, R - 1].set(jnp.int32(1))
            if adapt_eps:
                eta = 0.08 / jnp.sqrt(1.0 + step_i.astype(jnp.float64) / 25.0)
                leu_n = jnp.clip(leu + eta * (apu_r - config.target_accept), math.log(1e-3), math.log(3.0))
                lev_n = jnp.clip(lev + eta * (apv_r - config.target_accept), math.log(1e-3), math.log(3.0))
            else:
                leu_n, lev_n = leu, lev
            return (
                zn, phin, leu_n, lev_n, fl_n,
                s_m1a + jnp.mean(zn.a, axis=0),
                s_m2a + jnp.mean(zn.a * zn.a, axis=0),
                s_m1b + jnp.mean(zn.b, axis=0),
                s_m2b + jnp.mean(zn.b * zn.b, axis=0),
                s_m2u + jnp.mean(zn.U * zn.U, axis=(0, 3)),
                s_m2v + jnp.mean(zn.V * zn.V, axis=(0, 3)),
            ), (sw_p, sw_act, jnp.mean(apu_r[R - 1]), jnp.mean(apv_r[R - 1]))

        (zf, _, leuf, levf, flf, sm1a, sm2a, sm1b, sm2b, sm2u, sm2v), (sws, acts, apuc, apvc) = jax.lax.scan(
            body, (z0, phi0, leu0, lev0, fl0, z_a0, z_a0, z_b0, z_b0, z_a0, z_b0), jnp.arange(n_steps, dtype=jnp.int32)
        )
        inv_s = 1.0 / float(n_steps)
        sw_r = jnp.sum(sws * acts, axis=0) / jnp.maximum(jnp.sum(acts, axis=0), 1.0)
        return (
            zf, leuf, levf, flf, sw_r, jnp.mean(apuc), jnp.mean(apvc),
            sm1a * inv_s, sm2a * inv_s, sm1b * inv_s, sm2b * inv_s, sm2u * inv_s, sm2v * inv_s,
        )

    step_cnt = 0
    for rd in range(config.n_adapt_rounds):
        key, kr = jr.split(key)
        zeta, log_eu, log_ev, flag, sw_j, apuc, apvc, m1a, m2a, m1b, m2b, m2u, m2v = run_adapt_or_eq(
            zeta, log_eu, log_ev, flag, taus_j, om_r, jnp.int32(step_cnt), kr, config.sweeps_per_adapt_round, True
        )
        jax.block_until_ready(sw_j)
        step_cnt += config.sweeps_per_adapt_round
        sw_np = np.asarray(sw_j, dtype=np.float64)
        if rd < config.n_adapt_rounds - 1:
            taus_np = _adapt_ladder_syed(taus_np, sw_np)
            taus_j = jnp.asarray(taus_np, dtype=jnp.float64)
            om0 = omega_from_d_blend(d_blend, taus_j, config.lam_over_n, bias_ref=bias_ref)
            if config.adapt_sigma and rd < config.n_adapt_rounds - 2:
                va_r = np.maximum(np.asarray(m2a) - np.asarray(m1a) ** 2, 1e-5)
                vb_r = np.maximum(np.asarray(m2b) - np.asarray(m1b) ** 2, 1e-5)
                if bias_ref is not None:
                    one_m = (1.0 - taus_np)[:, None]
                    vtau_a = 1.0 / (taus_np[:, None] + one_m / (np.asarray(bias_ref.s_a)[None, :] ** 2))
                    vtau_b = 1.0 / (taus_np[:, None] + one_m / (np.asarray(bias_ref.s_b)[None, :] ** 2))
                    va_r = va_r / vtau_a
                    vb_r = vb_r / vtau_b
                om0_a = np.asarray(om0.a, dtype=np.float64)
                om0_b = np.asarray(om0.b, dtype=np.float64)
                oma = np.clip(np.sqrt(0.5 * va_r + 0.5 * (om0_a ** 2)), 0.35 * om0_a, 3.0 * om0_a)
                omb = np.clip(np.sqrt(0.5 * vb_r + 0.5 * (om0_b ** 2)), 0.35 * om0_b, 3.0 * om0_b)
                oma[0], omb[0] = 1.0, 1.0
                om_r = BipartiteOmega(
                    a=jnp.asarray(oma, dtype=jnp.float64), b=jnp.asarray(omb, dtype=jnp.float64),
                    u=om0.u, v=om0.v,
                )
            else:
                om_r = om0
        print(
            f"  [{label}] adapt {rd + 1}/{config.n_adapt_rounds} | "
            f"sw=[{sw_np.min():.3f},{sw_np.mean():.3f},{sw_np.max():.3f}] | "
            f"acc={float(apuc):.3f}/{float(apvc):.3f} | t={time.perf_counter() - t0:.1f}s",
            flush=True,
        )

    # Frozen equilibration
    key, keq = jr.split(key)
    zeta, _, _, flag, _, _, _, _, _, _, _, _, _ = run_adapt_or_eq(
        zeta, log_eu, log_ev, flag, taus_j, om_r, jnp.int32(step_cnt), keq, config.n_equil_sweeps, False
    )
    jax.block_until_ready(flag)
    step_cnt += config.n_equil_sweeps
    t_adapt = time.perf_counter() - t0

    eu_f, ev_f = jnp.exp(log_eu), jnp.exp(log_ev)

    class _CertAcc(NamedTuple):
        zeta: OrdinalParams
        flag: jnp.ndarray
        rt_per_lad: jnp.ndarray        # (K_lad,) int64
        sum_phi: jnp.ndarray           # (K_lad, n_train)
        sum_val_1: jnp.ndarray         # (K_lad, n_val, 5) or (K_lad, n_val)
        sum_val_2: jnp.ndarray         # (K_lad, n_val)
        sum_test_1: jnp.ndarray
        sum_test_2: jnp.ndarray
        sw_num: jnp.ndarray            # (R - 1,)
        sw_den: jnp.ndarray            # (R - 1,)

    @jax.jit
    def run_prod_chunk(acc0: _CertAcc, step_off: jnp.ndarray, rng_k: jax.Array):
        phi0 = _compute_phi_lr(acc0.zeta, tr, prior, config.likelihood) if use_cache else jnp.zeros((1,), dtype=jnp.float64)

        def body(carry, loc_i):
            a, phic = carry
            step_i = step_off + loc_i
            k_m, k_sw = jr.split(jr.fold_in(rng_k, loc_i), 2)
            do_g = ((step_i + 1) % config.k_gauge) == 0
            parity = (step_i % 2).astype(jnp.int32)
            if use_cache:
                zm, psi_lr, apu_r, apv_r, phim = mover(
                    a.zeta, inv_z_base, taus_j, om_r, eu_f, ev_f, do_g, k_m, phi_lr=phic
                )
                zn, psi_n, fl_n, sw_p, sw_act, phin = _deo_swap_batched(zm, psi_lr, a.flag, taus_j, parity, k_sw, phi_lr=phim)
                z_cold = jax.tree_util.tree_map(lambda x: x[:, R - 1], zn)
                phi_k = phin[:, R - 1]
            else:
                zm, psi_lr, apu_r, apv_r = mover(a.zeta, inv_z_base, taus_j, om_r, eu_f, ev_f, do_g, k_m)
                zn, psi_n, fl_n, sw_p, sw_act = _deo_swap_batched(zm, psi_lr, a.flag, taus_j, parity, k_sw)
                phin = phic
                z_cold = jax.tree_util.tree_map(lambda x: x[:, R - 1], zn)
                phi_k = jax.vmap(
                    lambda z1: _feature_from_scores(_latent_scores_zeta(z1, tr, prior), tr, prior.sigma0, config.likelihood)
                )(z_cold)
            rt_inc = jnp.where(fl_n[:, R - 1] == 0, jnp.int64(1), jnp.int64(0))
            fl_n = fl_n.at[:, 0].set(jnp.int32(0)).at[:, R - 1].set(jnp.int32(1))
            diag_k = _cold_probe_diag(z_cold, psi_n[:, R - 1])

            def eval_one(z1):
                z1_b = jax.tree_util.tree_map(lambda x: x[None], z1)
                v1, v2 = _eval_pred_batch(z1_b, va, prior, config.likelihood)
                t1, t2 = _eval_pred_batch(z1_b, te, prior, config.likelihood)
                return v1, v2, t1, t2

            def _scan_k(_, z1):
                return None, eval_one(z1)

            _, (v1_k, v2_k, t1_k, t2_k) = jax.lax.scan(_scan_k, None, z_cold)
            a_n = _CertAcc(
                zeta=zn, flag=fl_n, rt_per_lad=a.rt_per_lad + rt_inc,
                sum_phi=a.sum_phi + phi_k,
                sum_val_1=a.sum_val_1 + v1_k, sum_val_2=a.sum_val_2 + v2_k,
                sum_test_1=a.sum_test_1 + t1_k, sum_test_2=a.sum_test_2 + t2_k,
                sw_num=a.sw_num + sw_p * sw_act, sw_den=a.sw_den + sw_act,
            )
            return (a_n, phin), (diag_k, jnp.mean(apu_r[R - 1]), jnp.mean(apv_r[R - 1]))

        (af, _), (dc, apuc, apvc) = jax.lax.scan(body, (acc0, phi0), jnp.arange(config.chunk_size, dtype=jnp.int32))
        return af, dc, jnp.mean(apuc), jnp.mean(apvc)

    pv_s = (K_lad, va.n, 5) if config.likelihood == "ordinal" else (K_lad, va.n)
    pt_s = (K_lad, te.n, 5) if config.likelihood == "ordinal" else (K_lad, te.n)
    acc = _CertAcc(
        zeta=zeta, flag=flag, rt_per_lad=jnp.zeros((K_lad,), dtype=jnp.int64),
        sum_phi=jnp.zeros((K_lad, tr.n), dtype=jnp.float64),
        sum_val_1=jnp.zeros(pv_s, dtype=jnp.float64),
        sum_val_2=jnp.zeros((K_lad, va.n), dtype=jnp.float64),
        sum_test_1=jnp.zeros(pt_s, dtype=jnp.float64),
        sum_test_2=jnp.zeros((K_lad, te.n), dtype=jnp.float64),
        sw_num=jnp.zeros((R - 1,), dtype=jnp.float64),
        sw_den=jnp.zeros((R - 1,), dtype=jnp.float64),
    )

    diag_chunks = []
    apu_list, apv_list = [], []
    n_chunks = config.n_keep // config.chunk_size
    for ch_i in range(n_chunks):
        key, k_ch = jr.split(key)
        acc, dc, apuc, apvc = run_prod_chunk(acc, jnp.int32(step_cnt + ch_i * config.chunk_size), k_ch)
        jax.block_until_ready(apuc)
        diag_chunks.append(np.asarray(dc, dtype=jnp.float64))  # (chunk, K_lad, 33)
        apu_list.append(float(apuc)); apv_list.append(float(apvc))
        done_sw = (ch_i + 1) * config.chunk_size
        if done_sw % 400 == 0 or done_sw == config.n_keep:
            sw_cur = np.asarray(acc.sw_num / jnp.maximum(acc.sw_den, 1.0), dtype=np.float64)
            rts_cur = [int(x) for x in np.asarray(acc.rt_per_lad)]
            fl_cur = np.asarray(acc.flag)
            max_r0 = [int(np.max(np.where(fl_cur[k] == 0)[0])) for k in range(K_lad)]
            print(
                f"  [{label}] prod {done_sw:4d}/{config.n_keep} | sw=[{sw_cur.min():.3f},{sw_cur.mean():.3f}] | "
                f"RTs={rts_cur} (tot={sum(rts_cur)}) max_r0={max_r0} | acc={float(apuc):.3f}/{float(apvc):.3f} | "
                f"t={time.perf_counter() - t0:.1f}s",
                flush=True,
            )

    wall = time.perf_counter() - t0
    diag_chains = np.concatenate(diag_chunks, axis=0).transpose(1, 0, 2)  # (K_lad, n_keep, 33)
    mu_chains = np.asarray(acc.sum_phi, dtype=np.float64) / float(config.n_keep)
    sw_rates = np.asarray(acc.sw_num / jnp.maximum(acc.sw_den, 1.0), dtype=np.float64)
    rt_list = [int(x) for x in np.asarray(acc.rt_per_lad)]
    total_rts = int(sum(rt_list))

    extra = {
        "n_rungs": R,
        "n_keep": int(config.n_keep),
        "total_draws": int(K_lad * config.n_keep),
        "taus": taus_np.tolist(),
        "min_swap_rate": float(sw_rates.min()),
        "mean_swap_rate": float(sw_rates.mean()),
        "round_trips_per_ladder": rt_list,
        "total_round_trips": total_rts,
        "acc_u_cold": float(np.mean(apu_list)),
        "acc_v_cold": float(np.mean(apv_list)),
        "adapt_seconds": float(t_adapt),
        "log_q_mean": float(np.mean(diag_chains[:, :, 0])),
        "log_q_std": float(np.std(diag_chains[:, :, 0])),
    }

    if config.likelihood == "ordinal":
        P_val_k = np.asarray(acc.sum_val_1, dtype=np.float64) / float(config.n_keep)
        P_test_k = np.asarray(acc.sum_test_1, dtype=np.float64) / float(config.n_keep)
        res = summarize_certification(
            ds, z_bar, config.z_floor, mu_chains, P_val_k, P_test_k, diag_chains,
            label=label, wall_seconds=wall, extra=extra,
        )
    else:
        # Compute identical gap & R-hat summaries for Gaussian likelihood
        z_eff = np.maximum(np.asarray(z_bar, dtype=np.float64), float(config.z_floor))
        half = K_lad // 2
        mu_A, mu_B = np.mean(mu_chains[:half], axis=0), np.mean(mu_chains[half:], axis=0)
        mu_hat = 0.5 * (mu_A + mu_B)
        g_plug = bregman_d_l(mu_hat, z_eff, 1e-300)
        g_split = 2.0 * g_plug - 0.5 * (bregman_d_l(mu_A, z_eff, 1e-300) + bregman_d_l(mu_B, z_eff, 1e-300))
        g_quad = float(0.5 * np.mean((mu_A / z_eff - 1.0) * (mu_B / z_eff - 1.0)))
        mu_sum = np.sum(mu_chains, axis=0)
        jk = np.array([bregman_d_l((mu_sum - mu_chains[k]) / float(K_lad - 1), z_eff, 1e-300) for k in range(K_lad)])
        g_jk = float(math.sqrt(((K_lad - 1.0) / float(K_lad)) * np.sum((jk - np.mean(jk)) ** 2)))
        rhat_lq, ess_lq = rank_split_rhat_and_ess(diag_chains[:, :, 0])
        pr_rh, pr_es = [], []
        for pi in range(1, 33):
            rh, es = rank_split_rhat_and_ess(diag_chains[:, :, pi])
            if math.isfinite(rh): pr_rh.append(rh)
            if math.isfinite(es): pr_es.append(es)
        p_val_k = np.asarray(acc.sum_val_1, dtype=np.float64) / float(config.n_keep)
        f_val_k = np.asarray(acc.sum_val_2, dtype=np.float64) / float(config.n_keep)
        p_test_k = np.asarray(acc.sum_test_1, dtype=np.float64) / float(config.n_keep)
        f_test_k = np.asarray(acc.sum_test_2, dtype=np.float64) / float(config.n_keep)
        p_val, f_val = np.mean(p_val_k, axis=0), np.mean(f_val_k, axis=0)
        p_test, f_test = np.mean(p_test_k, axis=0), np.mean(f_test_k, axis=0)
        res = {
            "label": label, "n_chains": K_lad, "z_floor": float(config.z_floor),
            "gap_plug": g_plug, "gap_split": g_split, "gap_quad": g_quad, "gap_jk_se": g_jk,
            "rhat_logq": rhat_lq, "ess_logq": ess_lq,
            "max_rhat_probe32": float(max(pr_rh)), "med_rhat_probe32": float(np.median(pr_rh)),
            "med_ess_probe32": float(np.median(pr_es)),
            "val_nll": float(-np.mean(np.log(np.maximum(p_val, 1e-300)))),
            "test_nll": float(-np.mean(np.log(np.maximum(p_test, 1e-300)))),
            "panel_A_test_nll": float(-np.mean(np.log(np.maximum(np.mean(p_test_k[:half], axis=0), 1e-300)))),
            "panel_B_test_nll": float(-np.mean(np.log(np.maximum(np.mean(p_test_k[half:], axis=0), 1e-300)))),
            "p_dens_val": p_val, "cdf_pit_val": f_val, "p_dens_test": p_test, "cdf_pit_test": f_test,
            "wall_seconds": float(wall), **extra,
        }

    res["certified"] = bool((res["rhat_logq"] < 1.05) and (total_rts >= 10))
    print(
        f"[{label}] DONE | certified={res['certified']} (Rhat_lq={res['rhat_logq']:.4f}, "
        f"maxR32={res['max_rhat_probe32']:.4f}, RTs={total_rts}, sw=[{extra['min_swap_rate']:.2f},{extra['mean_swap_rate']:.2f}]) | "
        f"G_plug={res['gap_plug']:.3e} G_split={res['gap_split']:.3e} (SE={res['gap_jk_se']:.2e}) | "
        f"frozen test NLL={res['test_nll']:.5f} | wall={wall:.1f}s",
        flush=True,
    )
    return res


# ---------------------------------------------------------------------------
# 4. Exact Gibbs Baselines for Arbitrary Cutpoints (Ordinal) & Gaussian PMF
# ---------------------------------------------------------------------------


def run_exact_gibbs_baseline(
    ds: MovieLensDataset,
    prior: PriorSpec,
    likelihood: LikelihoodKind = "ordinal",
    n_chains: int = 4,
    n_burnin: int = 1_000,
    n_sweeps: int = 2_000,
    thin: int = 4,
    edge_chunks: int = 8,
    save_n_draws: int = 32,
    seed: int = 0,
    label: str = "Bayes-Exact",
) -> Dict[str, Any]:
    """Exact Gibbs sampler for either Calibrated Ordinal Probit (Albert-Chib) or Gaussian PMF."""
    t0 = time.perf_counter()
    tr, va, te = build_edges_for_prior(ds, prior)
    I, J, D = ds.I, ds.J, prior.rank
    assert n_sweeps % thin == 0
    n_keep = n_sweeps // thin
    i_pad, j_pad, pad = _prepare_chunked_edges(tr, edge_chunks)
    ch_len = i_pad.shape[1]
    lam0_diag = jnp.concatenate([
        jnp.array([prior.inv_sb2], dtype=jnp.float64),
        jnp.full((D,), prior.inv_g2, dtype=jnp.float64),
    ])
    inv_s2 = jnp.float64(1.0 / (prior.sigma0 ** 2))
    y_tr_pad = jnp.concatenate([tr.y_int.astype(jnp.float64), jnp.zeros((pad,), dtype=jnp.float64)]).reshape((edge_chunks, ch_len))

    def _one_sweep(th: OrdinalParams, key: jax.Array) -> OrdinalParams:
        k_y, k_u, k_v = jr.split(key, 3)
        if likelihood == "ordinal":
            m_cur = latent_scores(th, tr)
            ys = sample_truncnorm_exact_f64(
                k_y, m_cur, jnp.float64(prior.sigma0), tr.tau_lo, tr.tau_hi, tr.is_c1, tr.is_c5
            )
            ys_pad = jnp.concatenate([ys, jnp.zeros((pad,), dtype=jnp.float64)]).reshape((edge_chunks, ch_len))
        else:
            ys_pad = y_tr_pad

        Vf = jnp.concatenate([jnp.ones((J, 1), dtype=jnp.float64), th.V], axis=1)
        a_n, U_n = _albert_chib_block_update(Vf, th.b, ys_pad, i_pad, j_pad, I, inv_s2, lam0_diag, tr.mu0, k_u)
        Uf = jnp.concatenate([jnp.ones((I, 1), dtype=jnp.float64), U_n], axis=1)
        b_n, V_n = _albert_chib_block_update(Uf, a_n, ys_pad, j_pad, i_pad, J, inv_s2, lam0_diag, tr.mu0, k_v)
        return OrdinalParams(a=a_n, b=b_n, U=U_n, V=V_n)

    @partial(jax.jit, static_argnames=("n_steps",))
    def run_steps(th0: OrdinalParams, key: jax.Array, n_steps: int) -> OrdinalParams:
        def body(th, i):
            return _one_sweep(th, jr.fold_in(key, i)), None

        th_f, _ = jax.lax.scan(body, th0, jnp.arange(n_steps))
        return th_f

    @jax.jit
    def thin_and_eval(th0: OrdinalParams, key: jax.Array):
        th_f = run_steps(th0, key, thin)
        zb = jax.tree_util.tree_map(lambda x: x[None], whiten(th_f, prior))
        v1, v2 = _eval_pred_batch(zb, va, prior, likelihood)
        t1, t2 = _eval_pred_batch(zb, te, prior, likelihood)
        return th_f, v1, v2, t1, t2

    pv_s = (ds.n_val, 5) if likelihood == "ordinal" else (ds.n_val,)
    pt_s = (ds.n_test, 5) if likelihood == "ordinal" else (ds.n_test,)
    v1_sum = np.zeros(pv_s, dtype=np.float64)
    v2_sum = np.zeros((ds.n_val,), dtype=np.float64)
    t1_sum = np.zeros(pt_s, dtype=np.float64)
    t2_sum = np.zeros((ds.n_test,), dtype=np.float64)
    saved_draws = []
    d_per_ch = max(1, save_n_draws // n_chains)
    save_stride = max(1, n_keep // d_per_ch)

    root_k = jr.key(250_000 + int(seed) * 97 + D * 13)
    for ch in range(n_chains):
        k_i, k_b, k_p = jr.split(jr.fold_in(root_k, ch), 3)
        th = sample_prior(k_i, I, J, prior)
        for bi in range(n_burnin // 200):
            th = run_steps(th, jr.fold_in(k_b, bi), 200)
        rem = n_burnin % 200
        if rem > 0:
            th = run_steps(th, jr.fold_in(k_b, 999), rem)
        jax.block_until_ready(th.a)
        for ki in range(n_keep):
            th, v1, v2, t1, t2 = thin_and_eval(th, jr.fold_in(k_p, ki))
            v1_sum += np.asarray(v1, dtype=np.float64)
            v2_sum += np.asarray(v2, dtype=np.float64)
            t1_sum += np.asarray(t1, dtype=np.float64)
            t2_sum += np.asarray(t2, dtype=np.float64)
            if (ki % save_stride == 0) and (len(saved_draws) < save_n_draws):
                saved_draws.append((
                    np.asarray(th.a, dtype=np.float64),
                    np.asarray(th.b, dtype=np.float64),
                    np.asarray(th.U, dtype=np.float64),
                    np.asarray(th.V, dtype=np.float64),
                ))

    tot = float(n_chains * n_keep)
    v1_m, v2_m = v1_sum / tot, v2_sum / tot
    t1_m, t2_m = t1_sum / tot, t2_sum / tot
    wall = time.perf_counter() - t0
    if likelihood == "ordinal":
        val_nll = float(-np.mean(np.log(np.maximum(v1_m[np.arange(ds.n_val), ds.val_y - 1], 1e-300))))
        test_nll = float(-np.mean(np.log(np.maximum(t1_m[np.arange(ds.n_test), ds.test_y - 1], 1e-300))))
    else:
        val_nll = float(-np.mean(np.log(np.maximum(v1_m, 1e-300))))
        test_nll = float(-np.mean(np.log(np.maximum(t1_m, 1e-300))))

    print(f"[{label}] DONE (D={D}, {likelihood}) | val={val_nll:.5f} test={test_nll:.5f} | wall={wall:.1f}s", flush=True)
    out = {
        "method": label, "likelihood": likelihood, "rank": D, "val_nll": val_nll, "test_nll": test_nll,
        "wall_seconds": float(wall), "saved_draws": saved_draws,
    }
    if likelihood == "ordinal":
        out["P_val"] = v1_m
        out["P_test"] = t1_m
    else:
        out["p_dens_val"] = v1_m
        out["cdf_pit_val"] = v2_m
        out["p_dens_test"] = t1_m
        out["cdf_pit_test"] = t2_m
    return out


# ---------------------------------------------------------------------------
# 5. Untempered `R = 1` Ablation: `run_movielens_efp_bipartite_inf_ghmc`
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MovieLensEFPGHMCConfig:
    n_particles: int = 8
    n_iters: int = 10_000
    n_inner: int = 1
    l_lf: int = 3
    step_jitter: float = 0.15
    k_gauge: int = 4
    target_accept: float = 0.65
    eps_init: float = 0.70
    adapt_sigma: bool = True
    lam_over_n: float = 1.0
    lam_ramp_start: float = 0.20
    lam_ramp_frac: float = 0.10
    adapt_frac: float = 0.40
    t_ramp_steps: Optional[int] = None
    t_adapt_steps: Optional[int] = None
    short_window: int = 500
    checkpoint_steps: Tuple[int, ...] = ()
    record_online_trace: bool = False
    n_save_tail_draws: int = 0
    z_floor: float = 1e-4
    z0_n_prior_draws: int = 64
    gain_c: float = 2.0
    gain_beta: float = 1.0
    gain_b: float = 500.0
    likelihood: LikelihoodKind = "ordinal"
    fast_f32_grad: bool = False
    use_barrier: bool = False
    particle_block: int = 8
    pred_stride: int = 5
    chunk_size: int = 100
    log_every: int = 2_000
    init_mode: Literal["prior", "bayes"] = "prior"
    seed: int = 0


def run_movielens_efp_bipartite_inf_ghmc(
    ds: MovieLensDataset,
    prior: PriorSpec,
    d_blend: BipartiteOmega,
    config: MovieLensEFPGHMCConfig,
    bayes_init_draws: Optional[List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]] = None,
    label: str = "Bipartite-EFP-infGHMC",
) -> Dict[str, Any]:
    """Run untempered (R=1) Three-Phase Bipartite exact-prior-split `inf-GHMC` PrO-EFP."""
    t0 = time.perf_counter()
    tr, va, te = build_edges_for_prior(ds, prior)
    I, J, D = ds.I, ds.J, prior.rank
    N = int(config.n_particles)
    T = int(config.n_iters)
    chunk_size = int(config.chunk_size)
    assert T % chunk_size == 0

    if config.t_ramp_steps is not None:
        t_ramp = max(chunk_size, (int(config.t_ramp_steps) // chunk_size) * chunk_size)
    else:
        t_ramp = max(chunk_size, int(round(float(config.lam_ramp_frac) * T) // chunk_size) * chunk_size)
    if config.t_adapt_steps is not None:
        t_adapt = max(t_ramp + chunk_size, (int(config.t_adapt_steps) // chunk_size) * chunk_size)
    else:
        t_adapt = max(t_ramp + chunk_size, int(round(float(config.adapt_frac) * T) // chunk_size) * chunk_size)
    t_adapt = min(t_adapt, max(t_ramp + chunk_size, ((2 * T) // 3 // chunk_size) * chunk_size))
    t_metric = t_ramp + max(chunk_size, ((t_adapt - t_ramp) * 3 // 5 // chunk_size) * chunk_size)
    tail_start = (2 * T) // 3
    ckpt_steps = tuple(sorted(set(int(c) for c in config.checkpoint_steps if 0 < int(c) <= T and int(c) % chunk_size == 0)))
    has_ckpts = len(ckpt_steps) > 0

    z_floor = float(config.z_floor)
    lam_target = float(config.lam_over_n)
    lam_start = float(config.lam_ramp_start) * lam_target
    gain_c, gain_beta, gain_b = float(config.gain_c), float(config.gain_beta), float(config.gain_b)
    target_acc = float(config.target_accept)

    blk = max(1, min(int(config.particle_block), N))
    n_blks = (N + blk - 1) // blk
    n_pad = n_blks * blk - N

    key = jr.key(830_000 + int(config.seed) * 101 + N * 19 + D * 7)
    key, k_z0, k_init = jr.split(key, 3)

    @jax.jit
    def _prior_z0(k_in: jax.Array) -> jnp.ndarray:
        def body(acc, idx):
            z1 = sample_std_normal_params(jr.fold_in(k_in, idx), I, J, D)
            m1 = _latent_scores_zeta(z1, tr, prior)
            return acc + _feature_from_scores(m1, tr, prior.sigma0, config.likelihood), None

        s, _ = jax.lax.scan(body, jnp.zeros((tr.n,), dtype=jnp.float64), jnp.arange(config.z0_n_prior_draws))
        return jnp.maximum(s / float(config.z0_n_prior_draws), z_floor)

    z0_prior = _prior_z0(k_z0)
    if config.init_mode == "bayes":
        if not bayes_init_draws:
            raise ValueError("bayes_init_draws required when init_mode='bayes'")
        idx_n = np.arange(N) % len(bayes_init_draws)
        th_init = OrdinalParams(
            a=jnp.asarray(np.stack([bayes_init_draws[i][0] for i in idx_n], axis=0), dtype=jnp.float64),
            b=jnp.asarray(np.stack([bayes_init_draws[i][1] for i in idx_n], axis=0), dtype=jnp.float64),
            U=jnp.asarray(np.stack([bayes_init_draws[i][2] for i in idx_n], axis=0), dtype=jnp.float64),
            V=jnp.asarray(np.stack([bayes_init_draws[i][3] for i in idx_n], axis=0), dtype=jnp.float64),
        )
        zeta0 = whiten(th_init, prior)
        n_b0 = min(32, len(bayes_init_draws))
        th_b0 = OrdinalParams(
            a=jnp.asarray(np.stack([bayes_init_draws[i][0] for i in range(n_b0)], axis=0), dtype=jnp.float64),
            b=jnp.asarray(np.stack([bayes_init_draws[i][1] for i in range(n_b0)], axis=0), dtype=jnp.float64),
            U=jnp.asarray(np.stack([bayes_init_draws[i][2] for i in range(n_b0)], axis=0), dtype=jnp.float64),
            V=jnp.asarray(np.stack([bayes_init_draws[i][3] for i in range(n_b0)], axis=0), dtype=jnp.float64),
        )
        zb0 = jax.jit(lambda bs: jnp.mean(jax.vmap(
            lambda th1: _feature_from_scores(latent_scores(th1, tr), tr, prior.sigma0, config.likelihood)
        )(bs), axis=0))(th_b0)
        z0 = jnp.maximum(0.5 * zb0 + 0.5 * z0_prior, z_floor)
    else:
        z0 = z0_prior
        zeta0 = sample_std_normal_params(k_init, I, J, D, prefix=(N,))
    om1 = jax.tree_util.tree_map(lambda x: x[0], omega_from_d_blend(d_blend, jnp.array([1.0]), lam_target))

    def _move_one(z1, inv_z_base, om, eu, ev, do_g, k1):
        _, m0, phi0 = _eval_psi_and_phi_zeta(z1, inv_z_base, tr, prior, config.likelihood)

        def in_body(c, idx):
            zc, mc, phic, au, av = c
            zn, mn, phin, _, apu, apv = bipartite_inf_ghmc_step(
                zc, mc, phic, inv_z_base, jnp.float64(1.0), om, eu, ev, tr, prior, jr.fold_in(k1, idx),
                likelihood=config.likelihood, l_lf=config.l_lf, step_jitter=config.step_jitter,
                fast_f32_grad=config.fast_f32_grad, use_barrier=config.use_barrier,
            )
            return (zn, mn, phin, au + apu, av + apv), None

        (zf, _, phif, aus, avs), _ = jax.lax.scan(
            in_body,
            (z1, m0, phi0, jnp.zeros((I,), dtype=jnp.float64), jnp.zeros((J,), dtype=jnp.float64)),
            jnp.arange(config.n_inner, dtype=jnp.int32),
        )
        zf = jax.lax.cond(
            do_g,
            lambda args: _apply_gauge_whitened(args[0], prior, args[1]),
            lambda args: args[0],
            (zf, jr.fold_in(k1, 99991)),
        )
        return zf, phif, aus / float(config.n_inner), avs / float(config.n_inner)

    def _move_bank(bank, inv_z_base, om, eu, ev, do_g, k_all):
        ks = jr.split(k_all, N)
        if n_pad > 0:
            bank_p = jax.tree_util.tree_map(lambda a: jnp.concatenate([a, a[:n_pad]], axis=0), bank)
            ks_p = jnp.concatenate([ks, ks[:n_pad]], axis=0)
        else:
            bank_p, ks_p = bank, ks
        b_blks = jax.tree_util.tree_map(lambda a: a.reshape((n_blks, blk) + a.shape[1:]), bank_p)
        k_blks = ks_p.reshape((n_blks, blk) + ks_p.shape[1:])

        def blk_body(_, inp):
            bb, kb = inp
            zn, phin, apu, apv = jax.vmap(lambda z1, k1: _move_one(z1, inv_z_base, om, eu, ev, do_g, k1))(bb, kb)
            return None, (zn, phin, apu, apv)

        _, (zn_b, phin_b, apu_b, apv_b) = jax.lax.scan(blk_body, None, (b_blks, k_blks))
        bank_n = jax.tree_util.tree_map(lambda a: a.reshape((n_blks * blk,) + a.shape[2:])[:N], zn_b)
        phi_n = phin_b.reshape((n_blks * blk, tr.n))[:N]
        apu_n = apu_b.reshape((n_blks * blk, I))[:N]
        apv_n = apv_b.reshape((n_blks * blk, J))[:N]
        return bank_n, jnp.mean(phi_n, axis=0), jnp.mean(apu_n, axis=0), jnp.mean(apv_n, axis=0)

    class _Carry(NamedTuple):
        bank: OrdinalParams
        z: jnp.ndarray
        log_eu: jnp.ndarray
        log_ev: jnp.ndarray
        z_tail_sum: jnp.ndarray
        z_tail_cnt: jnp.ndarray
        pred_val_1: jnp.ndarray
        pred_val_2: jnp.ndarray
        pred_test_1: jnp.ndarray
        pred_test_2: jnp.ndarray
        pred_cnt: jnp.ndarray
        step_t: jnp.ndarray

    pv_s = (va.n, 5) if config.likelihood == "ordinal" else (va.n,)
    pt_s = (te.n, 5) if config.likelihood == "ordinal" else (te.n,)
    rec_trace = bool(config.record_online_trace or has_ckpts) and (config.likelihood == "ordinal")

    @jax.jit
    def run_chunk(c0: _Carry, om: BipartiteOmega, rng_k: jax.Array):
        def body(carry_in, loc_i):
            if has_ckpts and rec_trace:
                st, z_ch_sum, pv_ch, pt_ch, ch_pcnt = carry_in
            elif has_ckpts:
                st, z_ch_sum = carry_in
                pv_ch = pt_ch = ch_pcnt = None
            elif rec_trace:
                st, pv_ch, pt_ch, ch_pcnt = carry_in
                z_ch_sum = None
            else:
                st = carry_in
                z_ch_sum = pv_ch = pt_ch = ch_pcnt = None
            t = st.step_t
            t_f = t.astype(jnp.float64)
            frac = jnp.minimum(1.0, (t_f + 1.0) / float(max(t_ramp, 1)))
            lam_t = lam_start + (lam_target - lam_start) * frac
            inv_z_base = lam_t / jnp.maximum(st.z, z_floor)
            do_g = ((t + 1) % config.k_gauge) == 0

            bank_n, mu_hat, apu, apv = _move_bank(
                st.bank, inv_z_base, om, jnp.exp(st.log_eu), jnp.exp(st.log_ev), do_g, jr.fold_in(rng_k, loc_i)
            )
            gamma_t = jnp.minimum(1.0, gain_c / jnp.power(t_f + gain_b, gain_beta))
            z_next = (1.0 - gamma_t) * st.z + gamma_t * mu_hat

            eta = 0.08 / jnp.sqrt(1.0 + jnp.maximum(0.0, t_f - float(t_ramp)) / 25.0)
            in_ad = t < t_adapt
            leu_n = jnp.where(in_ad, jnp.clip(st.log_eu + eta * (apu - target_acc), math.log(1e-3), math.log(3.0)), st.log_eu)
            lev_n = jnp.where(in_ad, jnp.clip(st.log_ev + eta * (apv - target_acc), math.log(1e-3), math.log(3.0)), st.log_ev)

            t_next = t + jnp.int64(1)
            in_tail = t_next > tail_start
            z_ts_n = jnp.where(in_tail, st.z_tail_sum + z_next, st.z_tail_sum)
            z_tc_n = st.z_tail_cnt + jnp.where(in_tail, jnp.int64(1), jnp.int64(0))
            do_stride = (t_next % config.pred_stride) == 0
            do_pred = in_tail & do_stride

            if rec_trace:
                def _add_p_rec(args):
                    pv1, pv2, pt1, pt2, pvc, ptc, bn = args
                    nv1, nv2 = _eval_pred_batch(bn, va, prior, config.likelihood)
                    nt1, nt2 = _eval_pred_batch(bn, te, prior, config.likelihood)
                    return (
                        jnp.where(in_tail, pv1 + nv1, pv1),
                        jnp.where(in_tail, pv2 + nv2, pv2),
                        jnp.where(in_tail, pt1 + nt1, pt1),
                        jnp.where(in_tail, pt2 + nt2, pt2),
                        pvc + nv1,
                        ptc + nt1,
                    )

                pv1_n, pv2_n, pt1_n, pt2_n, pvc_n, ptc_n = jax.lax.cond(
                    do_stride,
                    _add_p_rec,
                    lambda a: (a[0], a[1], a[2], a[3], a[4], a[5]),
                    (st.pred_val_1, st.pred_val_2, st.pred_test_1, st.pred_test_2, pv_ch, pt_ch, bank_n),
                )
                ch_pcnt_n = ch_pcnt + jnp.where(do_stride, jnp.int64(1), jnp.int64(0))
            else:
                def _add_p(args):
                    pv1, pv2, pt1, pt2, bn = args
                    nv1, nv2 = _eval_pred_batch(bn, va, prior, config.likelihood)
                    nt1, nt2 = _eval_pred_batch(bn, te, prior, config.likelihood)
                    return pv1 + nv1, pv2 + nv2, pt1 + nt1, pt2 + nt2

                pv1_n, pv2_n, pt1_n, pt2_n = jax.lax.cond(
                    do_pred, _add_p, lambda a: (a[0], a[1], a[2], a[3]),
                    (st.pred_val_1, st.pred_val_2, st.pred_test_1, st.pred_test_2, bank_n),
                )
                pvc_n, ptc_n, ch_pcnt_n = pv_ch, pt_ch, ch_pcnt
            pcnt_n = st.pred_cnt + jnp.where(do_pred, jnp.int64(1), jnp.int64(0))

            m1_a = jnp.mean(bank_n.a, axis=0)
            m2_a = jnp.mean(bank_n.a * bank_n.a, axis=0)
            m1_b = jnp.mean(bank_n.b, axis=0)
            m2_b = jnp.mean(bank_n.b * bank_n.b, axis=0)
            m2_u = jnp.mean(bank_n.U * bank_n.U, axis=(0, 2))
            m2_v = jnp.mean(bank_n.V * bank_n.V, axis=(0, 2))

            st_n = _Carry(
                bank=bank_n, z=z_next, log_eu=leu_n, log_ev=lev_n,
                z_tail_sum=z_ts_n, z_tail_cnt=z_tc_n,
                pred_val_1=pv1_n, pred_val_2=pv2_n, pred_test_1=pt1_n, pred_test_2=pt2_n,
                pred_cnt=pcnt_n, step_t=t_next,
            )
            out_s = (jnp.mean(apu), jnp.mean(apv), m1_a, m2_a, m1_b, m2_b, m2_u, m2_v)
            if has_ckpts and rec_trace:
                return (st_n, z_ch_sum + z_next, pvc_n, ptc_n, ch_pcnt_n), out_s
            if has_ckpts:
                return (st_n, z_ch_sum + z_next), out_s
            if rec_trace:
                return (st_n, pvc_n, ptc_n, ch_pcnt_n), out_s
            return st_n, out_s

        if has_ckpts and rec_trace:
            (st_f, z_ch_f, pvc_f, ptc_f, ch_pcnt_f), (apu_h, apv_h, m1a, m2a, m1b, m2b, m2u, m2v) = jax.lax.scan(
                body,
                (
                    c0,
                    jnp.zeros((tr.n,), dtype=jnp.float64),
                    jnp.zeros(pv_s, dtype=jnp.float64),
                    jnp.zeros(pt_s, dtype=jnp.float64),
                    jnp.int64(0),
                ),
                jnp.arange(chunk_size, dtype=jnp.int64),
            )
            denom = jnp.maximum(ch_pcnt_f, jnp.int64(1)).astype(jnp.float64)
            return (
                st_f, jnp.mean(apu_h), jnp.mean(apv_h),
                jnp.mean(m1a, axis=0), jnp.mean(m2a, axis=0),
                jnp.mean(m1b, axis=0), jnp.mean(m2b, axis=0),
                jnp.mean(m2u, axis=0), jnp.mean(m2v, axis=0),
                z_ch_f / float(chunk_size),
                pvc_f / denom,
                ptc_f / denom,
            )
        if has_ckpts:
            (st_f, z_ch_f), (apu_h, apv_h, m1a, m2a, m1b, m2b, m2u, m2v) = jax.lax.scan(
                body, (c0, jnp.zeros((tr.n,), dtype=jnp.float64)), jnp.arange(chunk_size, dtype=jnp.int64)
            )
            return (
                st_f, jnp.mean(apu_h), jnp.mean(apv_h),
                jnp.mean(m1a, axis=0), jnp.mean(m2a, axis=0),
                jnp.mean(m1b, axis=0), jnp.mean(m2b, axis=0),
                jnp.mean(m2u, axis=0), jnp.mean(m2v, axis=0),
                z_ch_f / float(chunk_size),
            )
        if rec_trace:
            (st_f, pvc_f, ptc_f, ch_pcnt_f), (apu_h, apv_h, m1a, m2a, m1b, m2b, m2u, m2v) = jax.lax.scan(
                body,
                (c0, jnp.zeros(pv_s, dtype=jnp.float64), jnp.zeros(pt_s, dtype=jnp.float64), jnp.int64(0)),
                jnp.arange(chunk_size, dtype=jnp.int64),
            )
            denom = jnp.maximum(ch_pcnt_f, jnp.int64(1)).astype(jnp.float64)
            return (
                st_f, jnp.mean(apu_h), jnp.mean(apv_h),
                jnp.mean(m1a, axis=0), jnp.mean(m2a, axis=0),
                jnp.mean(m1b, axis=0), jnp.mean(m2b, axis=0),
                jnp.mean(m2u, axis=0), jnp.mean(m2v, axis=0),
                pvc_f / denom,
                ptc_f / denom,
            )
        st_f, (apu_h, apv_h, m1a, m2a, m1b, m2b, m2u, m2v) = jax.lax.scan(
            body, c0, jnp.arange(chunk_size, dtype=jnp.int64)
        )
        return (
            st_f, jnp.mean(apu_h), jnp.mean(apv_h),
            jnp.mean(m1a, axis=0), jnp.mean(m2a, axis=0),
            jnp.mean(m1b, axis=0), jnp.mean(m2b, axis=0),
            jnp.mean(m2u, axis=0), jnp.mean(m2v, axis=0),
        )

    state = _Carry(
        bank=zeta0, z=z0,
        log_eu=jnp.full((I,), math.log(config.eps_init), dtype=jnp.float64),
        log_ev=jnp.full((J,), math.log(config.eps_init), dtype=jnp.float64),
        z_tail_sum=jnp.zeros((tr.n,), dtype=jnp.float64), z_tail_cnt=jnp.int64(0),
        pred_val_1=jnp.zeros(pv_s, dtype=jnp.float64), pred_val_2=jnp.zeros((va.n,), dtype=jnp.float64),
        pred_test_1=jnp.zeros(pt_s, dtype=jnp.float64), pred_test_2=jnp.zeros((te.n,), dtype=jnp.float64),
        pred_cnt=jnp.int64(0), step_t=jnp.int64(0),
    )

    from pro_efp.movielens.eval import OnlineOrdinalTraceTracker

    @jax.jit
    def _eval_bank_preds_ghmc(bn: OrdinalParams):
        pv1, _ = _eval_pred_batch(bn, va, prior, config.likelihood)
        pt1, _ = _eval_pred_batch(bn, te, prior, config.likelihood)
        return pv1, pt1

    tracker = (
        OnlineOrdinalTraceTracker(
            ds.test_y, T, chunk_size, short_window=int(config.short_window), extra_steps=ckpt_steps
        )
        if rec_trace else None
    )

    ckpt_accs: Dict[int, Dict[str, Any]] = {}
    checkpoints_out: Dict[int, Dict[str, Any]] = {}
    for c_st in ckpt_steps:
        ckpt_accs[c_st] = {
            "start": (2 * c_st) // 3,
            "z_sum": np.zeros((tr.n,), dtype=np.float64),
            "pv_sum": np.zeros(pv_s, dtype=np.float64),
            "pt_sum": np.zeros(pt_s, dtype=np.float64),
            "cnt": 0,
        }

    n_save_draws = max(0, int(config.n_save_tail_draws))
    saved_a: List[np.ndarray] = []
    saved_b: List[np.ndarray] = []
    saved_U: List[np.ndarray] = []
    saved_V: List[np.ndarray] = []
    saved_iter: List[np.ndarray] = []
    saved_pid: List[np.ndarray] = []
    tail_chunk_steps = [c * chunk_size for c in range(1, T // chunk_size + 1) if c * chunk_size > tail_start]
    if n_save_draws > 0 and tail_chunk_steps:
        n_snaps = min(len(tail_chunk_steps), max(1, math.ceil(n_save_draws / max(1, N))))
        draw_save_steps = set(int(tail_chunk_steps[i]) for i in np.linspace(0, len(tail_chunk_steps) - 1, n_snaps, dtype=int))
    else:
        draw_save_steps = set()

    # Pre-compile BEFORE starting pure GPU timer
    t_jit0 = time.perf_counter()
    compiled_chunk = run_chunk.lower(state, om1, key).compile()
    jit_seconds = float(time.perf_counter() - t_jit0)
    if tracker is not None:
        _, pt0 = _eval_bank_preds_ghmc(state.bank)
        tracker.record_init(np.asarray(pt0, dtype=np.float64))

    m1a_acc = np.zeros((I,), dtype=np.float64); m2a_acc = np.zeros((I,), dtype=np.float64)
    m1b_acc = np.zeros((J,), dtype=np.float64); m2b_acc = np.zeros((J,), dtype=np.float64)
    m2u_acc = np.zeros((I,), dtype=np.float64); m2v_acc = np.zeros((J,), dtype=np.float64)
    m_cnt = 0
    metric_done = False
    tail_apu, tail_apv = [], []
    gpu_wall_cum = 0.0

    for _ in range(T // chunk_size):
        key, k_ch = jr.split(key)
        t_c0 = time.perf_counter()
        if has_ckpts and rec_trace:
            state, apu_c, apv_c, m1a, m2a, m1b, m2b, m2u, m2v, z_ch_j, pv_ch_j, pt_ch_j = compiled_chunk(state, om1, k_ch)
        elif has_ckpts:
            state, apu_c, apv_c, m1a, m2a, m1b, m2b, m2u, m2v, z_ch_j = compiled_chunk(state, om1, k_ch)
            pv_ch_j = pt_ch_j = None
        elif rec_trace:
            state, apu_c, apv_c, m1a, m2a, m1b, m2b, m2u, m2v, pv_ch_j, pt_ch_j = compiled_chunk(state, om1, k_ch)
            z_ch_j = None
        else:
            state, apu_c, apv_c, m1a, m2a, m1b, m2b, m2u, m2v = compiled_chunk(state, om1, k_ch)
            z_ch_j = pv_ch_j = pt_ch_j = None
        jax.block_until_ready(apu_c)
        gpu_wall_cum += time.perf_counter() - t_c0
        cur = int(state.step_t)

        if tracker is not None and pv_ch_j is not None and pt_ch_j is not None:
            pv_np = np.asarray(pv_ch_j, dtype=np.float64)
            pt_np = np.asarray(pt_ch_j, dtype=np.float64)
            pvl_np = ptl_np = None
            if (cur in tracker.milestones) or (cur == T) or (cur in ckpt_steps):
                pvl, ptl = _eval_bank_preds_ghmc(state.bank)
                pvl_np = np.asarray(pvl, dtype=np.float64)
                ptl_np = np.asarray(ptl, dtype=np.float64)
            tracker.update(cur, gpu_wall_cum, pv_np, pt_np, P_val_last=pvl_np, P_test_last=ptl_np)
        else:
            pv_np = pt_np = None

        if has_ckpts and z_ch_j is not None:
            z_ch_np = np.asarray(z_ch_j, dtype=np.float64)
            for c_st, ca in ckpt_accs.items():
                if ca["start"] < cur <= c_st:
                    ca["z_sum"] += z_ch_np
                    if pv_np is not None and pt_np is not None:
                        ca["pv_sum"] += pv_np
                        ca["pt_sum"] += pt_np
                    ca["cnt"] += 1
                if cur == c_st and ca["cnt"] > 0:
                    cnt_c = float(ca["cnt"])
                    zb_c = ca["z_sum"] / cnt_c
                    zf_c = np.asarray(state.z, dtype=np.float64)
                    pv_c = ca["pv_sum"] / cnt_c
                    pt_c = ca["pt_sum"] / cnt_c
                    pv_sh_c, pt_sh_c = tracker.get_short_preds() if tracker is not None else (pv_c, pt_c)
                    pv_ls_c, pt_ls_c = tracker.get_last_preds() if tracker is not None else (pv_c, pt_c)
                    bk_c = unwhiten(state.bank, prior)
                    checkpoints_out[c_st] = {
                        "step": c_st,
                        "gpu_wall_seconds": float(gpu_wall_cum),
                        "wall_seconds": float(time.perf_counter() - t0),
                        "val_nll": float(-np.mean(np.log(np.maximum(pv_c[np.arange(ds.n_val), ds.val_y - 1], 1e-300)))),
                        "test_nll": float(-np.mean(np.log(np.maximum(pt_c[np.arange(ds.n_test), ds.test_y - 1], 1e-300)))),
                        "drift_dl": float(bregman_d_l(zf_c, zb_c, z_floor=z_floor)),
                        "z_bar": zb_c,
                        "z_final": zf_c.copy(),
                        "P_val": pv_c,
                        "P_test": pt_c,
                        "P_val_short": pv_sh_c,
                        "P_test_short": pt_sh_c,
                        "P_val_last": pv_ls_c,
                        "P_test_last": pt_ls_c,
                        "final_bank": (
                            np.asarray(bk_c.a, dtype=np.float64),
                            np.asarray(bk_c.b, dtype=np.float64),
                            np.asarray(bk_c.U, dtype=np.float64),
                            np.asarray(bk_c.V, dtype=np.float64),
                        ),
                    }

        if cur in draw_save_steps:
            th_c = unwhiten(state.bank, prior)
            saved_a.append(np.asarray(th_c.a, dtype=np.float32))
            saved_b.append(np.asarray(th_c.b, dtype=np.float32))
            saved_U.append(np.asarray(th_c.U, dtype=np.float32))
            saved_V.append(np.asarray(th_c.V, dtype=np.float32))
            saved_iter.append(np.full((N,), cur, dtype=np.int64))
            saved_pid.append(np.arange(N, dtype=np.int64))
        if t_ramp < cur <= t_metric:
            m1a_acc += np.asarray(m1a); m2a_acc += np.asarray(m2a)
            m1b_acc += np.asarray(m1b); m2b_acc += np.asarray(m2b)
            m2u_acc += np.asarray(m2u); m2v_acc += np.asarray(m2v)
            m_cnt += 1
        if config.adapt_sigma and (not metric_done) and cur >= t_metric and m_cnt > 0:
            va_e = np.maximum(m2a_acc / m_cnt - (m1a_acc / m_cnt) ** 2, 1e-5)
            vb_e = np.maximum(m2b_acc / m_cnt - (m1b_acc / m_cnt) ** 2, 1e-5)
            om0_a = np.asarray(om1.a, dtype=jnp.float64)
            om0_b = np.asarray(om1.b, dtype=jnp.float64)
            oma = np.clip(np.sqrt(0.5 * va_e + 0.5 * (om0_a ** 2)), 0.35 * om0_a, 3.0 * om0_a)
            omb = np.clip(np.sqrt(0.5 * vb_e + 0.5 * (om0_b ** 2)), 0.35 * om0_b, 3.0 * om0_b)
            om1 = BipartiteOmega(
                a=jnp.asarray(oma, dtype=jnp.float64),
                b=jnp.asarray(omb, dtype=jnp.float64),
                u=om1.u,
                v=om1.v,
            )
            metric_done = True
        if cur > tail_start:
            tail_apu.append(float(apu_c)); tail_apv.append(float(apv_c))
        if cur % config.log_every == 0 or cur == T:
            print(
                f"  [{label}] step={cur:6d}/{T} | acc={float(apu_c):.3f}/{float(apv_c):.3f} | "
                f"min_z={float(jnp.min(state.z)):.3e} | t={time.perf_counter() - t0:.1f}s",
                flush=True,
            )

    wall = time.perf_counter() - t0
    z_cnt = max(1, int(state.z_tail_cnt))
    p_cnt = max(1, int(state.pred_cnt))
    z_bar = np.asarray(state.z_tail_sum, dtype=np.float64) / float(z_cnt)
    z_final = np.asarray(state.z, dtype=np.float64)
    drift_dl = bregman_d_l(z_final, z_bar, z_floor=z_floor)
    pv1 = np.asarray(state.pred_val_1, dtype=np.float64) / float(p_cnt)
    pv2 = np.asarray(state.pred_val_2, dtype=np.float64) / float(p_cnt)
    pt1 = np.asarray(state.pred_test_1, dtype=np.float64) / float(p_cnt)
    pt2 = np.asarray(state.pred_test_2, dtype=np.float64) / float(p_cnt)

    if config.likelihood == "ordinal":
        val_nll = float(-np.mean(np.log(np.maximum(pv1[np.arange(ds.n_val), ds.val_y - 1], 1e-300))))
        test_nll = float(-np.mean(np.log(np.maximum(pt1[np.arange(ds.n_test), ds.test_y - 1], 1e-300))))
    else:
        val_nll = float(-np.mean(np.log(np.maximum(pv1, 1e-300))))
        test_nll = float(-np.mean(np.log(np.maximum(pt1, 1e-300))))

    bk_th = unwhiten(state.bank, prior)
    n_floored = int(np.sum(z_bar <= z_floor))
    print(
        f"[{label}] DONE | N={N} T={T} lam/n={lam_target:.4f} | val={val_nll:.5f} test={test_nll:.5f} | "
        f"acc={np.mean(tail_apu):.3f}/{np.mean(tail_apv):.3f} | drift_DL={drift_dl:.3e} | wall={wall:.1f}s",
        flush=True,
    )
    out = {
        "method": label, "likelihood": config.likelihood, "rank": D, "N": N, "T": T,
        "n_inner": int(config.n_inner),
        "lam_over_n": lam_target, "gain": (gain_c, gain_beta, gain_b),
        "t_ramp": int(t_ramp), "t_adapt": int(t_adapt),
        "val_nll": val_nll, "test_nll": test_nll,
        "acc_u_tail": float(np.mean(tail_apu)), "acc_v_tail": float(np.mean(tail_apv)),
        "drift_dl": drift_dl, "min_z_bar": float(z_bar.min()), "n_floored_zbar": n_floored,
        "wall_seconds": float(wall), "gpu_wall_seconds": float(gpu_wall_cum), "jit_seconds": jit_seconds,
        "z_bar": z_bar, "z_final": z_final,
        "online_trace": tracker.rows if (tracker is not None and config.record_online_trace) else None,
        "checkpoints": checkpoints_out if has_ckpts else None,
        "saved_draws": (
            {
                "a": np.concatenate(saved_a, axis=0),
                "b": np.concatenate(saved_b, axis=0),
                "U": np.concatenate(saved_U, axis=0),
                "V": np.concatenate(saved_V, axis=0),
                "iter_id": np.concatenate(saved_iter, axis=0),
                "particle_id": np.concatenate(saved_pid, axis=0),
            }
            if (n_save_draws > 0 and saved_a) else None
        ),
        "final_bank": (
            np.asarray(bk_th.a, dtype=np.float64), np.asarray(bk_th.b, dtype=np.float64),
            np.asarray(bk_th.U, dtype=np.float64), np.asarray(bk_th.V, dtype=np.float64),
        ),
    }
    if config.likelihood == "ordinal":
        out["P_val"] = pv1
        out["P_test"] = pt1
        if tracker is not None:
            pv_sh, pt_sh = tracker.get_short_preds()
            pv_ls, pt_ls = tracker.get_last_preds()
            out["P_val_short"] = pv_sh
            out["P_test_short"] = pt_sh
            out["P_val_last"] = pv_ls
            out["P_test_last"] = pt_ls
        else:
            pvl, ptl = _eval_bank_preds_ghmc(state.bank)
            out["P_val_last"] = np.asarray(pvl, dtype=np.float64)
            out["P_test_last"] = np.asarray(ptl, dtype=np.float64)
    else:
        out["p_dens_val"] = pv1; out["cdf_pit_val"] = pv2
        out["p_dens_test"] = pt1; out["cdf_pit_test"] = pt2
    return out
