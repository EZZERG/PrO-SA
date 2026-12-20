"""MovieLens-1M Post-Hoc Dual Certifier (`v3`): CSR-Fused Exact Kernels, D8 Reference, NRPT-v3, & Waste-Free SMC.

Standalone post-hoc certification ONLY (does not modify any STRIDE / PP-MCMC / MFLD training solver).
Every transition kernel preserves exact Q_{z_bar, tau} invariance in IEEE float64.

Components implemented per `markdowns/movielens_certifier_spec.md`:
  1. Degree-bucketed padded-CSR layout (`BipartiteCSRData`) eliminating COO `segment_sum` inside loops.
  2. Kernel K1: CSR-fused exact-prior-split bipartite `inf-GHMC` with O(2)-invariant metric adaptation.
  3. Kernel K2: Exact vectorized collapsed `i-SIR` mode-jumping sweeps (K2a: 3D block; K2b: 1D random-line).
  4. Kernel K3: Zero-data exact 9D likelihood-invariant group sweep (GL(2) semidirect R^5, 7 sub-moves).
  5. O(2)-invariant D8-symmetrized full reference Pi_ref with exact linear-mixture auxiliary path
     q_tau(zeta, k) = alpha_k * exp(tau * psi(zeta)) * pi_0(zeta)^tau * p_k(zeta)^(1 - tau)
     so that q_0(zeta) = pi_ref(zeta) (normalized to 1), q_1(zeta) = exp(psi(zeta)) * pi_0(zeta) (exact Q_{z_bar}),
     17-way Gibbs on k | zeta is 100% exact, and conditional zeta | k is 100% factorized Gaussian.
  6. Architecture A: Upgraded `Bipartite-NRPT-v3` (with barrier probe + optional partial-tempering tau_min).
  7. Architecture B: `Waste-Free SMC` (`certify_movielens_smc`, adaptive ESS tempering, unbiased log Z_hat,
     cold stationary collection, and diverse-init final-bank audit).
  8. Leave-One-Population-Out Jackknife + Second-Order Delta gap estimators & strict pass/dagger criteria.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
import math
import time
from typing import Any, Dict, List, NamedTuple, Optional, Sequence, Tuple

import numpy as np

from pro_efp.movielens import configure_jax_movielens

configure_jax_movielens()

import jax
import jax.numpy as jnp
import jax.random as jr
from jax.scipy.special import erfc, logsumexp

from pro_efp.movielens.certify import _D_L, _adapt_ladder_syed, rank_split_rhat_and_ess
from pro_efp.movielens.data import MovieLensDataset
from pro_efp.movielens.eval import evaluate_predictions
from pro_efp.movielens.model import (
    INV_SQRT2,
    INV_SQRT2PI,
    DeviceEdges,
    OrdinalParams,
    PriorSpec,
    ordinal_all_class_probs,
)
from pro_efp.movielens.pt_efp import (
    BipartiteOmega,
    _latent_scores_zeta,
    build_edges_for_prior,
    omega_from_d_blend,
    sample_std_normal_params,
    unwhiten,
    whiten,
)

LOG_2PI = math.log(2.0 * math.pi)

# 16-element Dihedral group D_8 subset of O(2): 8 rotations + 8 reflections
_d8_list = []
for _m in range(8):
    _th = 2.0 * math.pi * _m / 8.0
    _c, _s = math.cos(_th), math.sin(_th)
    _d8_list.append([[_c, -_s], [_s, _c]])
for _m in range(8):
    _th = 2.0 * math.pi * _m / 8.0
    _c, _s = math.cos(_th), math.sin(_th)
    _d8_list.append([[_c, _s], [_s, -_c]])
D8_MATS = jnp.asarray(_d8_list, dtype=jnp.float64)  # (16, 2, 2)


# ---------------------------------------------------------------------------
# 1. Degree-Bucketed Padded-CSR Layout (`BipartiteCSRData`)
# ---------------------------------------------------------------------------


class CSRBucket(NamedTuple):
    """Static padded CSR block for a degree tier of users or movies."""

    node_ids: jnp.ndarray    # (B,) int32
    nbr_idx: jnp.ndarray     # (B, D_b) int32 (0 on padded slots)
    tau_lo: jnp.ndarray      # (B, D_b) float64
    tau_hi: jnp.ndarray      # (B, D_b) float64
    is_c1: jnp.ndarray       # (B, D_b) bool
    is_c5: jnp.ndarray       # (B, D_b) bool
    is_c15: jnp.ndarray      # (B, D_b) bool
    weight_w: jnp.ndarray    # (B, D_b) float64 (strictly 0.0 on padded slots)
    mask: jnp.ndarray        # (B, D_b) bool (False on padded slots)


class BipartiteCSRData(NamedTuple):
    """Dual degree-bucketed CSR views (user-major + movie-major) of the training edges."""

    I: int
    J: int
    n: int
    mu0: float
    user_buckets: Tuple[CSRBucket, ...]
    movie_buckets: Tuple[CSRBucket, ...]
    user_caps: Tuple[int, ...]
    movie_caps: Tuple[int, ...]
    # CPU metadata (plain numpy arrays stored outside JAX device pytree in separate helper if needed;
    # here we keep edge_ids as numpy tuples in CSRMeta so BipartiteCSRData is pure JAX-friendly).


class CSRMeta(NamedTuple):
    """CPU edge-index metadata for zero-scatter extraction of mu_hat (n,) from movie buckets."""

    n: int
    movie_edge_ids: Tuple[np.ndarray, ...]   # each (B_b, D_b) int32
    movie_masks: Tuple[np.ndarray, ...]      # each (B_b, D_b) bool


def _build_side_buckets(
    n_nodes: int,
    node_idx_np: np.ndarray,
    nbr_idx_np: np.ndarray,
    tau_lo_np: np.ndarray,
    tau_hi_np: np.ndarray,
    is_c1_np: np.ndarray,
    is_c5_np: np.ndarray,
    is_c15_np: np.ndarray,
    weight_w_np: np.ndarray,
    cap_tiers: Sequence[int],
) -> Tuple[Tuple[CSRBucket, ...], Tuple[int, ...], Tuple[np.ndarray, ...], Tuple[np.ndarray, ...]]:
    order = np.argsort(node_idx_np, kind="stable")
    counts = np.bincount(node_idx_np, minlength=n_nodes).astype(np.int32)
    indptr = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)

    max_deg = int(counts.max()) if n_nodes > 0 else 0
    if max_deg <= 16:
        tiers = [max(1, max_deg)]
    else:
        tiers = list(cap_tiers)
        if max_deg > tiers[-1]:
            tiers.append(max_deg)

    buckets: List[CSRBucket] = []
    caps: List[int] = []
    edge_ids_list: List[np.ndarray] = []
    masks_list: List[np.ndarray] = []

    assigned = np.zeros(n_nodes, dtype=bool)
    lo = -1
    for hi in tiers:
        sel = np.where((~assigned) & (counts > lo) & (counts <= hi))[0].astype(np.int32)
        if sel.size == 0:
            lo = hi
            continue
        assigned[sel] = True
        max_d_in_b = int(counts[sel].max())
        if max_d_in_b == 0:
            cap_eff = 1
        elif max_d_in_b <= 16:
            cap_eff = max_d_in_b
        else:
            cap_eff = min(int(hi), int(((max_d_in_b + 15) // 16) * 16))
            cap_eff = max(cap_eff, max_d_in_b)

        B = int(sel.size)
        nbr_b = np.zeros((B, cap_eff), dtype=np.int32)
        tlo_b = np.zeros((B, cap_eff), dtype=np.float64)
        thi_b = np.zeros((B, cap_eff), dtype=np.float64)
        c1_b = np.zeros((B, cap_eff), dtype=bool)
        c5_b = np.zeros((B, cap_eff), dtype=bool)
        c15_b = np.zeros((B, cap_eff), dtype=bool)
        w_b = np.zeros((B, cap_eff), dtype=np.float64)
        m_b = np.zeros((B, cap_eff), dtype=bool)
        eid_b = np.zeros((B, cap_eff), dtype=np.int32)

        for row_i, nid in enumerate(sel):
            s = int(indptr[nid])
            e = int(indptr[nid + 1])
            d = e - s
            if d == 0:
                continue
            eids = order[s:e]
            nbr_b[row_i, :d] = nbr_idx_np[eids]
            tlo_b[row_i, :d] = tau_lo_np[eids]
            thi_b[row_i, :d] = tau_hi_np[eids]
            c1_b[row_i, :d] = is_c1_np[eids]
            c5_b[row_i, :d] = is_c5_np[eids]
            c15_b[row_i, :d] = is_c15_np[eids]
            w_b[row_i, :d] = weight_w_np[eids]
            m_b[row_i, :d] = True
            eid_b[row_i, :d] = eids.astype(np.int32)

        buckets.append(
            CSRBucket(
                node_ids=jnp.asarray(sel, dtype=jnp.int32),
                nbr_idx=jnp.asarray(nbr_b, dtype=jnp.int32),
                tau_lo=jnp.asarray(tlo_b, dtype=jnp.float64),
                tau_hi=jnp.asarray(thi_b, dtype=jnp.float64),
                is_c1=jnp.asarray(c1_b),
                is_c5=jnp.asarray(c5_b),
                is_c15=jnp.asarray(c15_b),
                weight_w=jnp.asarray(w_b, dtype=jnp.float64),
                mask=jnp.asarray(m_b),
            )
        )
        caps.append(cap_eff)
        edge_ids_list.append(eid_b)
        masks_list.append(m_b)
        lo = hi

    assert bool(np.all(assigned)), "Every node must be assigned to a CSR bucket"
    return tuple(buckets), tuple(caps), tuple(edge_ids_list), tuple(masks_list)


def build_bipartite_csr(
    edges: DeviceEdges,
    weight_w: np.ndarray,
    user_cap_tiers: Sequence[int] = (32, 64, 128, 256, 512, 1024, 1536, 2048),
    movie_cap_tiers: Sequence[int] = (32, 64, 128, 256, 512, 1024, 1536, 2048, 3072),
) -> Tuple[BipartiteCSRData, CSRMeta]:
    """Precompute static user-major & movie-major padded CSR views of `edges` with fixed weights `w_e`."""
    i_np = np.asarray(edges.i_idx, dtype=np.int32)
    j_np = np.asarray(edges.j_idx, dtype=np.int32)
    tlo_np = np.asarray(edges.tau_lo, dtype=np.float64)
    thi_np = np.asarray(edges.tau_hi, dtype=np.float64)
    c1_np = np.asarray(edges.is_c1, dtype=bool)
    c5_np = np.asarray(edges.is_c5, dtype=bool)
    c15_np = np.asarray(edges.is_c15, dtype=bool)
    w_np = np.asarray(weight_w, dtype=np.float64)
    assert w_np.shape == (edges.n,)

    u_b, u_c, _, _ = _build_side_buckets(
        edges.I, i_np, j_np, tlo_np, thi_np, c1_np, c5_np, c15_np, w_np, user_cap_tiers
    )
    m_b, m_c, m_eids, m_masks = _build_side_buckets(
        edges.J, j_np, i_np, tlo_np, thi_np, c1_np, c5_np, c15_np, w_np, movie_cap_tiers
    )
    csr = BipartiteCSRData(
        I=int(edges.I),
        J=int(edges.J),
        n=int(edges.n),
        mu0=float(edges.mu0),
        user_buckets=u_b,
        movie_buckets=m_b,
        user_caps=u_c,
        movie_caps=m_c,
    )
    meta = CSRMeta(n=int(edges.n), movie_edge_ids=m_eids, movie_masks=m_masks)
    return csr, meta


def extract_mu_from_movie_buckets(
    phi_movie_buckets_np: Sequence[np.ndarray],
    meta: CSRMeta,
) -> np.ndarray:
    """Reassemble (..., n_train) feature expectations in original edge order from movie CSR buckets."""
    lead = phi_movie_buckets_np[0].shape[:-2]
    out = np.zeros(lead + (meta.n,), dtype=np.float64)
    for arr, eids, msk in zip(phi_movie_buckets_np, meta.movie_edge_ids, meta.movie_masks):
        out[..., eids[msk]] = arr[..., msk]
    return out


# ---------------------------------------------------------------------------
# Branch-Safe Float64 Ordinal Probit Helpers on Bucket Tensors
# ---------------------------------------------------------------------------


def _ordinal_prob_bucket(m: jnp.ndarray, b: CSRBucket, sigma0: float) -> jnp.ndarray:
    """Branch-safe IEEE float64 ordinal probit probability for bucket tensor m (..., B, D_b) or (B, K, D_b)."""
    inv_s0 = 1.0 / float(sigma0)
    # Broadcast bucket cutpoints cleanly over arbitrary leading dims or inserted K dim
    if m.ndim == 2:
        t_hi, t_lo, c1, c5, c15 = b.tau_hi, b.tau_lo, b.is_c1, b.is_c5, b.is_c15
    elif m.ndim == 3:
        # Shape (B, K, D_b)
        t_hi = b.tau_hi[:, None, :]
        t_lo = b.tau_lo[:, None, :]
        c1 = b.is_c1[:, None, :]
        c5 = b.is_c5[:, None, :]
        c15 = b.is_c15[:, None, :]
    else:
        raise ValueError(f"Unsupported bucket tensor rank: {m.ndim}")
    u_hi = (t_hi - m) * inv_s0
    u_lo = (t_lo - m) * inv_s0
    flip = ((u_lo > 0.0) & (~c1)) | c5
    arg1 = jnp.where(flip, u_lo, -u_hi) * INV_SQRT2
    arg2 = jnp.where(flip, u_hi, -u_lo) * INV_SQRT2
    e1 = erfc(arg1)
    e2 = jnp.where(c15, 0.0, erfc(arg2))
    return jnp.maximum(0.5 * (e1 - e2), 0.0)


def _edge_grad_weight_bucket_f64(
    m: jnp.ndarray, w_sc: jnp.ndarray, b: CSRBucket, sigma0: float
) -> jnp.ndarray:
    inv_s0 = 1.0 / float(sigma0)
    u_hi = (b.tau_hi - m) * inv_s0
    u_lo = (b.tau_lo - m) * inv_s0
    phi_hi = jnp.where(b.is_c5, 0.0, INV_SQRT2PI * jnp.exp(-0.5 * u_hi * u_hi))
    phi_lo = jnp.where(b.is_c1, 0.0, INV_SQRT2PI * jnp.exp(-0.5 * u_lo * u_lo))
    return -(w_sc * inv_s0) * (phi_hi - phi_lo)


def _edge_grad_weight_bucket_f32(
    m32: jnp.ndarray, w32: jnp.ndarray, b: CSRBucket, sigma0: float
) -> jnp.ndarray:
    inv_s0 = jnp.float32(1.0 / float(sigma0))
    u_hi = (b.tau_hi.astype(jnp.float32) - m32) * inv_s0
    u_lo = (b.tau_lo.astype(jnp.float32) - m32) * inv_s0
    c = jnp.float32(INV_SQRT2PI)
    phi_hi = jnp.where(b.is_c5, jnp.float32(0.0), c * jnp.exp(jnp.float32(-0.5) * u_hi * u_hi))
    phi_lo = jnp.where(b.is_c1, jnp.float32(0.0), c * jnp.exp(jnp.float32(-0.5) * u_lo * u_lo))
    return -(w32 * inv_s0) * (phi_hi - phi_lo)


def csr_eval_psi_and_phi(
    zeta: OrdinalParams,
    csr: BipartiteCSRData,
    prior: PriorSpec,
) -> Tuple[jnp.ndarray, Tuple[jnp.ndarray, ...]]:
    """Evaluate exact unscaled psi(zeta) = sum_e w_e phi_e(zeta) and masked movie-bucket phi tensors."""
    sb = float(prior.sigma_b)
    g2 = float(prior.gamma2)
    psi_tot = jnp.float64(0.0)
    phi_list: List[jnp.ndarray] = []
    for b in csr.movie_buckets:
        zb_b = zeta.b[b.node_ids]         # (B,)
        zV_b = zeta.V[b.node_ids]         # (B, D)
        za_n = zeta.a[b.nbr_idx]          # (B, D_b)
        zU_n = zeta.U[b.nbr_idx]          # (B, D_b, D)
        m = csr.mu0 + sb * (zb_b[:, None] + za_n) + g2 * jnp.sum(zV_b[:, None, :] * zU_n, axis=-1)
        phi = jnp.where(b.mask, _ordinal_prob_bucket(m, b, prior.sigma0), 0.0)
        psi_tot = psi_tot + jnp.sum(phi * b.weight_w)
        phi_list.append(phi)
    return psi_tot, tuple(phi_list)


def csr_eval_grad_psi(
    zeta: OrdinalParams,
    csr: BipartiteCSRData,
    prior: PriorSpec,
) -> OrdinalParams:
    """Exact float64 gradient of psi(zeta) via CSR buckets (for CSR-vs-COO verification)."""
    sb = float(prior.sigma_b)
    g2 = float(prior.gamma2)
    ga = jnp.zeros((csr.I,), dtype=jnp.float64)
    gU = jnp.zeros((csr.I, prior.rank), dtype=jnp.float64)
    for b in csr.user_buckets:
        za_b = zeta.a[b.node_ids]
        zU_b = zeta.U[b.node_ids]
        zb_n = zeta.b[b.nbr_idx]
        zV_n = zeta.V[b.nbr_idx]
        m = csr.mu0 + sb * (za_b[:, None] + zb_n) + g2 * jnp.sum(zU_b[:, None, :] * zV_n, axis=-1)
        dw = _edge_grad_weight_bucket_f64(m, b.weight_w, b, prior.sigma0)
        ga = ga.at[b.node_ids].set(sb * jnp.sum(dw, axis=-1))
        gU = gU.at[b.node_ids].set(g2 * jnp.sum(dw[:, :, None] * zV_n, axis=1))

    gb = jnp.zeros((csr.J,), dtype=jnp.float64)
    gV = jnp.zeros((csr.J, prior.rank), dtype=jnp.float64)
    for b in csr.movie_buckets:
        zb_b = zeta.b[b.node_ids]
        zV_b = zeta.V[b.node_ids]
        za_n = zeta.a[b.nbr_idx]
        zU_n = zeta.U[b.nbr_idx]
        m = csr.mu0 + sb * (zb_b[:, None] + za_n) + g2 * jnp.sum(zV_b[:, None, :] * zU_n, axis=-1)
        dw = _edge_grad_weight_bucket_f64(m, b.weight_w, b, prior.sigma0)
        gb = gb.at[b.node_ids].set(sb * jnp.sum(dw, axis=-1))
        gV = gV.at[b.node_ids].set(g2 * jnp.sum(dw[:, :, None] * zU_n, axis=1))

    return OrdinalParams(a=ga, b=gb, U=gU, V=gV)


# ---------------------------------------------------------------------------
# 2. O(2)-Invariant D8-Symmetrized Full Reference & Exact Auxiliary Path
# ---------------------------------------------------------------------------


class D8Reference(NamedTuple):
    """D_8-symmetrized full reference Pi_ref on whitened zeta = (a, b, U, V) with defensive tail."""

    mu_a: jnp.ndarray      # (I,)
    mu_b: jnp.ndarray      # (J,)
    mu_U: jnp.ndarray      # (I, 2)
    mu_V: jnp.ndarray      # (J, 2)
    s_a: jnp.ndarray       # (I,) std in [0.20, 1.25]
    s_b: jnp.ndarray       # (J,) std in [0.20, 1.25]
    s_U: jnp.ndarray       # (I,) isotropic std across D=2
    s_V: jnp.ndarray       # (J,) isotropic std across D=2
    eps_def: float = 0.02
    sigma_def: float = 1.25


class ConditionalBase(NamedTuple):
    """Factorized Gaussian base measure N(m, diag(sig^2)) in whitened coordinates."""

    m_a: jnp.ndarray       # (I,)
    sig_a: jnp.ndarray     # (I,)
    m_b: jnp.ndarray       # (J,)
    sig_b: jnp.ndarray     # (J,)
    m_U: jnp.ndarray       # (I, 2)
    sig_U: jnp.ndarray     # (I,) isotropic across D=2
    m_V: jnp.ndarray       # (J, 2)
    sig_V: jnp.ndarray     # (J,) isotropic across D=2


def _d8_alpha_log(eps_def: float) -> jnp.ndarray:
    e = float(eps_def)
    a_dih = math.log((1.0 - max(e, 0.0)) / 16.0)
    a_def = -math.inf if e <= 0.0 else math.log(e)
    return jnp.asarray([a_dih] * 16 + [a_def], dtype=jnp.float64)


def d8_log_components(
    zeta: OrdinalParams,
    ref: Optional[D8Reference],
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Compute exact (log_pi0, log_pk[17]) up to shared -(p_theta/2)*log(2*pi) constant.

    Because log_pi0 and every log_pk[k] omit the exact same -(p_theta/2)*log(2*pi) constant,
    log_tilde_q_0 integrates to 1 and log_tilde_q_1 integrates to Z(z_bar) with zero constant error!
    """
    norm2 = (
        jnp.sum(zeta.a * zeta.a)
        + jnp.sum(zeta.b * zeta.b)
        + jnp.sum(zeta.U * zeta.U)
        + jnp.sum(zeta.V * zeta.V)
    )
    log_pi0 = -0.5 * norm2
    if ref is None:
        return log_pi0, jnp.full((17,), log_pi0, dtype=jnp.float64)

    inv_sa2 = 1.0 / (ref.s_a * ref.s_a)
    inv_sb2 = 1.0 / (ref.s_b * ref.s_b)
    inv_sU2 = 1.0 / (ref.s_U * ref.s_U)
    inv_sV2 = 1.0 / (ref.s_V * ref.s_V)

    D = int(zeta.U.shape[-1])
    c_logdet = (
        jnp.sum(jnp.log(ref.s_a))
        + jnp.sum(jnp.log(ref.s_b))
        + float(D) * jnp.sum(jnp.log(ref.s_U))
        + float(D) * jnp.sum(jnp.log(ref.s_V))
    )

    da = zeta.a - ref.mu_a
    db = zeta.b - ref.mu_b
    q_ab = jnp.sum(da * da * inv_sa2) + jnp.sum(db * db * inv_sb2)
    q_UV_diag = (
        jnp.sum((jnp.sum(zeta.U * zeta.U, axis=-1) + jnp.sum(ref.mu_U * ref.mu_U, axis=-1)) * inv_sU2)
        + jnp.sum((jnp.sum(zeta.V * zeta.V, axis=-1) + jnp.sum(ref.mu_V * ref.mu_V, axis=-1)) * inv_sV2)
    )
    # Exact O(I + J) 2x2 cross-trace trick: tr((mu^T D^-1 zeta)^T Q_m)
    M_U = (ref.mu_U * inv_sU2[:, None]).T @ zeta.U
    M_V = (ref.mu_V * inv_sV2[:, None]).T @ zeta.V
    M = M_U + M_V  # (2, 2)
    cross_m = jnp.einsum("ab,mab->m", M, D8_MATS)  # (16,)

    log_p_dih = -c_logdet - 0.5 * (q_ab + q_UV_diag) + cross_m  # (16,)

    p_theta = float((zeta.a.shape[0] + zeta.b.shape[0]) * (1 + D))
    s_def = float(ref.sigma_def)
    log_p_def = -p_theta * math.log(s_def) - 0.5 * norm2 / (s_def * s_def)

    log_pk = jnp.concatenate([log_p_dih, jnp.array([log_p_def], dtype=jnp.float64)])
    return log_pi0, log_pk


def d8_marginal_log_target(
    psi_unsc: jnp.ndarray,
    log_pi0: jnp.ndarray,
    log_pk: jnp.ndarray,
    tau: jnp.ndarray,
    ref: Optional[D8Reference],
) -> jnp.ndarray:
    """Exact collapsed marginal log target:
        log q_tilde_tau(zeta) = tau * (psi(zeta) + log pi_0(zeta))
                                + logsumexp_k(log alpha_k + (1 - tau) * log p_k(zeta)).
    At tau = 0: equals log pi_ref(zeta) (normalized to 1).
    At tau = 1: equals psi(zeta) + log pi_0(zeta) (exact Q_{z_bar} with normalizing constant Z(z_bar)).
    """
    if ref is None:
        return tau * psi_unsc + log_pi0
    alpha_log = _d8_alpha_log(ref.eps_def)
    tau_arr = jnp.asarray(tau, dtype=jnp.float64)
    tau_e = tau_arr[..., None] if tau_arr.ndim > 0 else tau_arr
    l_ref = logsumexp(alpha_log + (1.0 - tau_e) * log_pk, axis=-1)
    return tau_arr * (psi_unsc + log_pi0) + l_ref


def d8_sample_ref(
    key: jax.Array,
    ref: D8Reference,
    prefix: Tuple[int, ...] = (),
) -> OrdinalParams:
    """Exact i.i.d. draw from D_8-symmetrized reference Pi_ref."""
    I = int(ref.mu_a.shape[0])
    J = int(ref.mu_b.shape[0])
    D = int(ref.mu_U.shape[1])
    k_u, k_m, k_z = jr.split(key, 3)
    z = sample_std_normal_params(k_z, I, J, D, prefix=prefix)
    is_def = jr.uniform(k_u, shape=prefix, dtype=jnp.float64) < float(ref.eps_def)
    m_idx = jr.randint(k_m, shape=prefix, minval=0, maxval=16)
    Q = D8_MATS[m_idx]  # prefix + (2, 2)

    # Rotate mu_U, mu_V by Q
    muU_rot = jnp.einsum("id,...de->...ie", ref.mu_U, Q)
    muV_rot = jnp.einsum("jd,...de->...je", ref.mu_V, Q)

    a_dih = ref.mu_a + ref.s_a * z.a
    b_dih = ref.mu_b + ref.s_b * z.b
    U_dih = muU_rot + ref.s_U[:, None] * z.U
    V_dih = muV_rot + ref.s_V[:, None] * z.V

    s_def = float(ref.sigma_def)
    if len(prefix) == 0:
        return OrdinalParams(
            a=jnp.where(is_def, s_def * z.a, a_dih),
            b=jnp.where(is_def, s_def * z.b, b_dih),
            U=jnp.where(is_def, s_def * z.U, U_dih),
            V=jnp.where(is_def, s_def * z.V, V_dih),
        )
    m1 = is_def[..., None]
    m2 = is_def[..., None, None]
    return OrdinalParams(
        a=jnp.where(m1, s_def * z.a, a_dih),
        b=jnp.where(m1, s_def * z.b, b_dih),
        U=jnp.where(m2, s_def * z.U, U_dih),
        V=jnp.where(m2, s_def * z.V, V_dih),
    )


def d8_gibbs_aux(
    key: jax.Array,
    log_pk: jnp.ndarray,
    tau: jnp.ndarray,
    ref: Optional[D8Reference],
) -> jnp.ndarray:
    """Exact 17-way categorical Gibbs draw k ~ P_tau(k | zeta) proportional to alpha_k * p_k(zeta)^(1 - tau)."""
    if ref is None:
        return jnp.int32(16)
    alpha_log = _d8_alpha_log(ref.eps_def)
    logits = alpha_log + (1.0 - tau) * log_pk
    # Gumbel-max in float64 for clean numerical precision
    u = jr.uniform(key, shape=(17,), minval=1e-15, maxval=1.0 - 1e-15, dtype=jnp.float64)
    gumbel = -jnp.log(-jnp.log(u))
    return jnp.argmax(logits + gumbel).astype(jnp.int32)


def d8_conditional_base(
    tau: jnp.ndarray,
    k_aux: jnp.ndarray,
    ref: Optional[D8Reference],
    I: int,
    J: int,
    D: int = 2,
) -> ConditionalBase:
    """Exact conditional Gaussian base pi_0^tau * p_k^(1 - tau) given tau and auxiliary k_aux in 0..16."""
    za0 = jnp.zeros((I,), dtype=jnp.float64)
    zb0 = jnp.zeros((J,), dtype=jnp.float64)
    zU0 = jnp.zeros((I, D), dtype=jnp.float64)
    zV0 = jnp.zeros((J, D), dtype=jnp.float64)
    oa1 = jnp.ones((I,), dtype=jnp.float64)
    ob1 = jnp.ones((J,), dtype=jnp.float64)
    if ref is None:
        return ConditionalBase(za0, oa1, zb0, ob1, zU0, oa1, zV0, ob1)

    one_m = 1.0 - tau
    is_def = (k_aux == 16)
    Q_m = D8_MATS[jnp.minimum(k_aux, 15)]

    inv_sa2 = 1.0 / (ref.s_a * ref.s_a)
    inv_sb2 = 1.0 / (ref.s_b * ref.s_b)
    inv_sU2 = 1.0 / (ref.s_U * ref.s_U)
    inv_sV2 = 1.0 / (ref.s_V * ref.s_V)

    va_d = 1.0 / (tau + one_m * inv_sa2)
    vb_d = 1.0 / (tau + one_m * inv_sb2)
    vU_d = 1.0 / (tau + one_m * inv_sU2)
    vV_d = 1.0 / (tau + one_m * inv_sV2)

    ma_d = va_d * (one_m * inv_sa2) * ref.mu_a
    mb_d = vb_d * (one_m * inv_sb2) * ref.mu_b
    mU_d = (vU_d * (one_m * inv_sU2))[:, None] * (ref.mu_U @ Q_m)
    mV_d = (vV_d * (one_m * inv_sV2))[:, None] * (ref.mu_V @ Q_m)

    v_def = 1.0 / (tau + one_m / (float(ref.sigma_def) ** 2))
    s_def_t = jnp.sqrt(v_def)

    return ConditionalBase(
        m_a=jnp.where(is_def, za0, ma_d),
        sig_a=jnp.where(is_def, jnp.full((I,), s_def_t, dtype=jnp.float64), jnp.sqrt(va_d)),
        m_b=jnp.where(is_def, zb0, mb_d),
        sig_b=jnp.where(is_def, jnp.full((J,), s_def_t, dtype=jnp.float64), jnp.sqrt(vb_d)),
        m_U=jnp.where(is_def, zU0, mU_d),
        sig_U=jnp.where(is_def, jnp.full((I,), s_def_t, dtype=jnp.float64), jnp.sqrt(vU_d)),
        m_V=jnp.where(is_def, zV0, mV_d),
        sig_V=jnp.where(is_def, jnp.full((J,), s_def_t, dtype=jnp.float64), jnp.sqrt(vV_d)),
    )


def _procrustes_o2(ref_mat: jnp.ndarray, cur_mat: jnp.ndarray) -> jnp.ndarray:
    """Exact 2x2 orthogonal Procrustes Q = argmax_{Q in O(2)} tr((ref_mat @ Q)^T cur_mat)."""
    A = ref_mat.T @ cur_mat  # (2, 2)
    normA = jnp.sqrt(jnp.sum(A * A))
    A_safe = jnp.where(normA > 1e-12, A, jnp.eye(2, dtype=jnp.float64))
    U_s, _, Vt_s = jnp.linalg.svd(A_safe)
    Q = U_s @ Vt_s
    return jnp.where(normA > 1e-12, Q, jnp.eye(2, dtype=jnp.float64))


def build_bias_reference(
    theta_map: OrdinalParams,
    d_blend: BipartiteOmega,
    prior: PriorSpec,
    lam_over_n: float,
    s_mult: float = 1.35,
    s_min: float = 0.15,
    s_max: float = 1.00,
    eps_def: float = 0.0,
    sigma_def: float = 1.25,
) -> D8Reference:
    """Build a factor-unbiased single-Gaussian Bias-Reference Pi_ref (a, b centered at Phase-0 MAP;
    U, V ~ N(0, I_2); eps_def=0.0 so there is ZERO defensive-component k=16 trap at small tau!).
    Strictly O(2)-invariant (all 16 D_8 components coincide) with ZERO mode bias across the multimodal
    rank-2 factor landscape of Q_{z_bar}!
    """
    zm = whiten(theta_map, prior)
    sc = float(lam_over_n)
    sa = jnp.clip(float(s_mult) / jnp.sqrt(1.0 + sc * d_blend.a), float(s_min), float(s_max))
    sb = jnp.clip(float(s_mult) / jnp.sqrt(1.0 + sc * d_blend.b), float(s_min), float(s_max))
    return D8Reference(
        mu_a=zm.a,
        mu_b=zm.b,
        mu_U=jnp.zeros_like(zm.U),
        mu_V=jnp.zeros_like(zm.V),
        s_a=sa,
        s_b=sb,
        s_U=jnp.ones((zm.U.shape[0],), dtype=jnp.float64),
        s_V=jnp.ones((zm.V.shape[0],), dtype=jnp.float64),
        eps_def=float(eps_def),
        sigma_def=float(sigma_def),
    )


def build_d8_reference_from_map(
    theta_map: OrdinalParams,
    d_blend: BipartiteOmega,
    prior: PriorSpec,
    lam_over_n: float,
    s_mult: float = 1.5,
    s_min: float = 0.20,
    s_max: float = 1.25,
    eps_def: float = 0.02,
    sigma_def: float = 1.25,
) -> D8Reference:
    """Build D_8-symmetrized reference directly from Phase-0 training MAP & blended Fisher curvature."""
    zm = whiten(theta_map, prior)
    sc = float(lam_over_n)
    sa = jnp.clip(float(s_mult) / jnp.sqrt(1.0 + sc * d_blend.a), float(s_min), float(s_max))
    sb = jnp.clip(float(s_mult) / jnp.sqrt(1.0 + sc * d_blend.b), float(s_min), float(s_max))
    sU = jnp.clip(float(s_mult) / jnp.sqrt(1.0 + sc * d_blend.u), float(s_min), float(s_max))
    sV = jnp.clip(float(s_mult) / jnp.sqrt(1.0 + sc * d_blend.v), float(s_min), float(s_max))
    return D8Reference(
        mu_a=zm.a, mu_b=zm.b, mu_U=zm.U, mu_V=zm.V,
        s_a=sa, s_b=sb, s_U=sU, s_V=sV,
        eps_def=float(eps_def), sigma_def=float(sigma_def),
    )


def omega_from_d_blend_v3(
    d_blend: BipartiteOmega,
    taus: jnp.ndarray,
    lam_over_n: float,
    ref: Optional[D8Reference] = None,
) -> BipartiteOmega:
    """Initial per-rung frequencies omega_r in standardized base coordinates x = (zeta - m_tau) / sig_tau."""
    sc = taus * float(lam_over_n)  # (R,)
    if ref is None:
        va_r = jnp.ones((taus.shape[0], d_blend.a.shape[0]), dtype=jnp.float64)
        vb_r = jnp.ones((taus.shape[0], d_blend.b.shape[0]), dtype=jnp.float64)
        vU_r = jnp.ones((taus.shape[0], d_blend.u.shape[0]), dtype=jnp.float64)
        vV_r = jnp.ones((taus.shape[0], d_blend.v.shape[0]), dtype=jnp.float64)
    else:
        one_m = (1.0 - taus)[:, None]
        va_r = 1.0 / (taus[:, None] + one_m / (ref.s_a[None, :] ** 2))
        vb_r = 1.0 / (taus[:, None] + one_m / (ref.s_b[None, :] ** 2))
        vU_r = 1.0 / (taus[:, None] + one_m / (ref.s_U[None, :] ** 2))
        vV_r = 1.0 / (taus[:, None] + one_m / (ref.s_V[None, :] ** 2))
    return BipartiteOmega(
        a=1.0 / jnp.sqrt(1.0 + sc[:, None] * va_r * d_blend.a[None, :]),
        b=1.0 / jnp.sqrt(1.0 + sc[:, None] * vb_r * d_blend.b[None, :]),
        u=1.0 / jnp.sqrt(1.0 + sc[:, None] * vU_r * d_blend.u[None, :]),
        v=1.0 / jnp.sqrt(1.0 + sc[:, None] * vV_r * d_blend.v[None, :]),
    )


# ---------------------------------------------------------------------------
# 3. Kernel K1: CSR-Fused Exact-Prior-Split Bipartite `inf-GHMC`
# ---------------------------------------------------------------------------


def csr_bipartite_inf_ghmc_step(
    zeta: OrdinalParams,
    csr: BipartiteCSRData,
    prior: PriorSpec,
    tau: jnp.ndarray,
    base: ConditionalBase,
    omega: BipartiteOmega,
    eps_u: jnp.ndarray,          # (I,)
    eps_v: jnp.ndarray,          # (J,)
    key: jax.Array,
    *,
    l_lf: int = 3,
    step_jitter: float = 0.15,
    fast_f32_grad: bool = False,
) -> Tuple[OrdinalParams, jnp.ndarray, Tuple[jnp.ndarray, ...], jnp.ndarray, jnp.ndarray]:
    """CSR-fused exact-prior-split bipartite (D+1)-D `inf-GHMC` targeting
        exp(tau * psi(zeta)) * N(zeta; base.m, base.sig^2).

    Zero `jax.ops.segment_sum` scatter-adds; gathers neighbor factors once per bucket;
    strict IEEE float64 Horowitz MH per user & movie.
    Returns: (zeta_new, psi_unscaled_new, phi_movie_buckets, ap_u (I,), ap_v (J,)).
    """
    I, J = csr.I, csr.J
    sb = float(prior.sigma_b)
    g2 = float(prior.gamma2)
    sb32 = jnp.float32(sb)
    g2_32 = jnp.float32(g2)
    k_u, k_v = jr.split(key, 2)

    # ---------------- Half-Sweep 1: Users (a_i, U_i) | (b, V) ----------------
    k_ju, k_pa, k_pU, k_accu = jr.split(k_u, 4)
    if step_jitter > 0.0:
        eu = eps_u * jr.uniform(k_ju, shape=(I,), minval=1.0 - step_jitter, maxval=1.0 + step_jitter, dtype=jnp.float64)
    else:
        eu = eps_u
    pa_all = jr.normal(k_pa, shape=zeta.a.shape, dtype=jnp.float64)
    pU_all = jr.normal(k_pU, shape=zeta.U.shape, dtype=jnp.float64)
    u_acc_all = jr.uniform(k_accu, shape=(I,), dtype=jnp.float64)

    za_mid = zeta.a
    zU_mid = zeta.U
    ap_u = jnp.zeros((I,), dtype=jnp.float64)

    for b in csr.user_buckets:
        nid = b.node_ids
        za0 = zeta.a[nid]
        zU0 = zeta.U[nid]
        ma_b = base.m_a[nid]
        sa_b = base.sig_a[nid]
        mU_b = base.m_U[nid]
        sU_b = base.sig_U[nid]
        om_a_b = omega.a[nid]
        om_u_b = omega.u[nid]
        eu_b = eu[nid]
        half_eu_b = 0.5 * eu_b

        cs_a, sn_a = jnp.cos(om_a_b * eu_b), jnp.sin(om_a_b * eu_b)
        ang_u = om_u_b * eu_b
        cs_u, sn_u = jnp.cos(ang_u)[:, None], jnp.sin(ang_u)[:, None]
        om_a_kick = om_a_b * sa_b
        om_u_kick = (om_u_b * sU_b)[:, None]

        # Gather neighbor movie states ONCE for the entire bucket
        b_const = csr.mu0 + sb * zeta.b[b.nbr_idx]     # (B, D_b)
        zV_nbr = zeta.V[b.nbr_idx]                     # (B, D_b, D)
        w_sc = tau * b.weight_w                        # (B, D_b), 0 on padded

        m0 = b_const + sb * za0[:, None] + g2 * jnp.sum(zU0[:, None, :] * zV_nbr, axis=-1)
        phi0 = _ordinal_prob_bucket(m0, b, prior.sigma0)
        psi0 = jnp.sum(phi0 * w_sc, axis=-1)

        xa0 = (za0 - ma_b) / sa_b
        xU0 = (zU0 - mU_b) / sU_b[:, None]
        pa0 = pa_all[nid]
        pU0 = pU_all[nid]
        H0 = 0.5 * (xa0 * xa0 + jnp.sum(xU0 * xU0, axis=-1) + pa0 * pa0 + jnp.sum(pU0 * pU0, axis=-1)) - psi0

        if fast_f32_grad:
            b_const32 = b_const.astype(jnp.float32)
            zV32 = zV_nbr.astype(jnp.float32)
            w32 = w_sc.astype(jnp.float32)

            def _grad_u(za_c, zU_c, m_opt):
                if m_opt is not None:
                    m32 = m_opt.astype(jnp.float32)
                else:
                    m32 = (
                        b_const32
                        + sb32 * za_c.astype(jnp.float32)[:, None]
                        + g2_32 * jnp.sum(zU_c.astype(jnp.float32)[:, None, :] * zV32, axis=-1)
                    )
                dw32 = _edge_grad_weight_bucket_f32(m32, w32, b, prior.sigma0)
                ga = (sb32 * jnp.sum(dw32, axis=-1)).astype(jnp.float64)
                gU = (g2_32 * jnp.sum(dw32[:, :, None] * zV32, axis=1)).astype(jnp.float64)
                return ga, gU
        else:
            def _grad_u(za_c, zU_c, m_opt):
                m_c = (
                    m_opt
                    if m_opt is not None
                    else (b_const + sb * za_c[:, None] + g2 * jnp.sum(zU_c[:, None, :] * zV_nbr, axis=-1))
                )
                dw = _edge_grad_weight_bucket_f64(m_c, w_sc, b, prior.sigma0)
                ga = sb * jnp.sum(dw, axis=-1)
                gU = g2 * jnp.sum(dw[:, :, None] * zV_nbr, axis=1)
                return ga, gU

        ga0, gU0 = _grad_u(za0, zU0, m0)
        pa = pa0 + half_eu_b * (om_a_kick * ga0)
        pU = pU0 + half_eu_b[:, None] * (om_u_kick * gU0)
        xa_c, xU_c = xa0, xU0

        for _ in range(l_lf - 1):
            xa_n = cs_a * xa_c + sn_a * pa
            pa = -sn_a * xa_c + cs_a * pa
            xU_n = cs_u * xU_c + sn_u * pU
            pU = -sn_u * xU_c + cs_u * pU
            za_n = ma_b + sa_b * xa_n
            zU_n = mU_b + sU_b[:, None] * xU_n
            gan, gUn = _grad_u(za_n, zU_n, None)
            pa = pa + eu_b * (om_a_kick * gan)
            pU = pU + eu_b[:, None] * (om_u_kick * gUn)
            xa_c, xU_c = xa_n, xU_n

        xa_p = cs_a * xa_c + sn_a * pa
        pa_p = -sn_a * xa_c + cs_a * pa
        xU_p = cs_u * xU_c + sn_u * pU
        pU_p = -sn_u * xU_c + cs_u * pU
        za_p = ma_b + sa_b * xa_p
        zU_p = mU_b + sU_b[:, None] * xU_p

        m_p = b_const + sb * za_p[:, None] + g2 * jnp.sum(zU_p[:, None, :] * zV_nbr, axis=-1)
        phi_p = _ordinal_prob_bucket(m_p, b, prior.sigma0)
        ga_p, gU_p = _grad_u(za_p, zU_p, m_p)
        pa_p = pa_p + half_eu_b * (om_a_kick * ga_p)
        pU_p = pU_p + half_eu_b[:, None] * (om_u_kick * gU_p)

        psi_p = jnp.sum(phi_p * w_sc, axis=-1)
        Hp = 0.5 * (xa_p * xa_p + jnp.sum(xU_p * xU_p, axis=-1) + pa_p * pa_p + jnp.sum(pU_p * pU_p, axis=-1)) - psi_p
        log_a = H0 - Hp
        valid = jnp.isfinite(log_a) & jnp.isfinite(Hp) & jnp.isfinite(za_p) & jnp.all(jnp.isfinite(zU_p), axis=-1)
        ap_b = jnp.where(valid, jnp.minimum(1.0, jnp.exp(jnp.minimum(log_a, 0.0))), 0.0)
        acc_b = u_acc_all[nid] < ap_b

        za_mid = za_mid.at[nid].set(jnp.where(acc_b, za_p, za0))
        zU_mid = zU_mid.at[nid].set(jnp.where(acc_b[:, None], zU_p, zU0))
        ap_u = ap_u.at[nid].set(ap_b)

    # ---------------- Half-Sweep 2: Movies (b_j, V_j) | (za_mid, zU_mid) ----------------
    k_jv, k_pb, k_pV, k_accv = jr.split(k_v, 4)
    if step_jitter > 0.0:
        ev = eps_v * jr.uniform(k_jv, shape=(J,), minval=1.0 - step_jitter, maxval=1.0 + step_jitter, dtype=jnp.float64)
    else:
        ev = eps_v
    pb_all = jr.normal(k_pb, shape=zeta.b.shape, dtype=jnp.float64)
    pV_all = jr.normal(k_pV, shape=zeta.V.shape, dtype=jnp.float64)
    v_acc_all = jr.uniform(k_accv, shape=(J,), dtype=jnp.float64)

    zb_new = zeta.b
    zV_new = zeta.V
    ap_v = jnp.zeros((J,), dtype=jnp.float64)
    psi_unsc_tot = jnp.float64(0.0)
    phi_movie_list: List[jnp.ndarray] = []

    for b in csr.movie_buckets:
        nid = b.node_ids
        zb0 = zeta.b[nid]
        zV0 = zeta.V[nid]
        mb_b = base.m_b[nid]
        sb_b = base.sig_b[nid]
        mV_b = base.m_V[nid]
        sV_b = base.sig_V[nid]
        om_b_b = omega.b[nid]
        om_v_b = omega.v[nid]
        ev_b = ev[nid]
        half_ev_b = 0.5 * ev_b

        cs_b, sn_b = jnp.cos(om_b_b * ev_b), jnp.sin(om_b_b * ev_b)
        ang_v = om_v_b * ev_b
        cs_v, sn_v = jnp.cos(ang_v)[:, None], jnp.sin(ang_v)[:, None]
        om_b_kick = om_b_b * sb_b
        om_v_kick = (om_v_b * sV_b)[:, None]

        a_const = csr.mu0 + sb * za_mid[b.nbr_idx]     # (B, D_b)
        zU_nbr = zU_mid[b.nbr_idx]                     # (B, D_b, D)
        w_sc = tau * b.weight_w

        m0 = a_const + sb * zb0[:, None] + g2 * jnp.sum(zV0[:, None, :] * zU_nbr, axis=-1)
        phi0 = _ordinal_prob_bucket(m0, b, prior.sigma0)
        psi0 = jnp.sum(phi0 * w_sc, axis=-1)

        xb0 = (zb0 - mb_b) / sb_b
        xV0 = (zV0 - mV_b) / sV_b[:, None]
        pb0 = pb_all[nid]
        pV0 = pV_all[nid]
        H0 = 0.5 * (xb0 * xb0 + jnp.sum(xV0 * xV0, axis=-1) + pb0 * pb0 + jnp.sum(pV0 * pV0, axis=-1)) - psi0

        if fast_f32_grad:
            a_const32 = a_const.astype(jnp.float32)
            zU32 = zU_nbr.astype(jnp.float32)
            w32 = w_sc.astype(jnp.float32)

            def _grad_v(zb_c, zV_c, m_opt):
                if m_opt is not None:
                    m32 = m_opt.astype(jnp.float32)
                else:
                    m32 = (
                        a_const32
                        + sb32 * zb_c.astype(jnp.float32)[:, None]
                        + g2_32 * jnp.sum(zV_c.astype(jnp.float32)[:, None, :] * zU32, axis=-1)
                    )
                dw32 = _edge_grad_weight_bucket_f32(m32, w32, b, prior.sigma0)
                gb = (sb32 * jnp.sum(dw32, axis=-1)).astype(jnp.float64)
                gV = (g2_32 * jnp.sum(dw32[:, :, None] * zU32, axis=1)).astype(jnp.float64)
                return gb, gV
        else:
            def _grad_v(zb_c, zV_c, m_opt):
                m_c = (
                    m_opt
                    if m_opt is not None
                    else (a_const + sb * zb_c[:, None] + g2 * jnp.sum(zV_c[:, None, :] * zU_nbr, axis=-1))
                )
                dw = _edge_grad_weight_bucket_f64(m_c, w_sc, b, prior.sigma0)
                gb = sb * jnp.sum(dw, axis=-1)
                gV = g2 * jnp.sum(dw[:, :, None] * zU_nbr, axis=1)
                return gb, gV

        gb0, gV0 = _grad_v(zb0, zV0, m0)
        pb = pb0 + half_ev_b * (om_b_kick * gb0)
        pV = pV0 + half_ev_b[:, None] * (om_v_kick * gV0)
        xb_c, xV_c = xb0, xV0

        for _ in range(l_lf - 1):
            xb_n = cs_b * xb_c + sn_b * pb
            pb = -sn_b * xb_c + cs_b * pb
            xV_n = cs_v * xV_c + sn_v * pV
            pV = -sn_v * xV_c + cs_v * pV
            zb_n = mb_b + sb_b * xb_n
            zV_n = mV_b + sV_b[:, None] * xV_n
            gbn, gVn = _grad_v(zb_n, zV_n, None)
            pb = pb + ev_b * (om_b_kick * gbn)
            pV = pV + ev_b[:, None] * (om_v_kick * gVn)
            xb_c, xV_c = xb_n, xV_n

        xb_p = cs_b * xb_c + sn_b * pb
        pb_p = -sn_b * xb_c + cs_b * pb
        xV_p = cs_v * xV_c + sn_v * pV
        pV_p = -sn_v * xV_c + cs_v * pV
        zb_p = mb_b + sb_b * xb_p
        zV_p = mV_b + sV_b[:, None] * xV_p

        m_p = a_const + sb * zb_p[:, None] + g2 * jnp.sum(zV_p[:, None, :] * zU_nbr, axis=-1)
        phi_p = _ordinal_prob_bucket(m_p, b, prior.sigma0)
        gb_p, gV_p = _grad_v(zb_p, zV_p, m_p)
        pb_p = pb_p + half_ev_b * (om_b_kick * gb_p)
        pV_p = pV_p + half_ev_b[:, None] * (om_v_kick * gV_p)

        psi_p = jnp.sum(phi_p * w_sc, axis=-1)
        Hp = 0.5 * (xb_p * xb_p + jnp.sum(xV_p * xV_p, axis=-1) + pb_p * pb_p + jnp.sum(pV_p * pV_p, axis=-1)) - psi_p
        log_a = H0 - Hp
        valid = jnp.isfinite(log_a) & jnp.isfinite(Hp) & jnp.isfinite(zb_p) & jnp.all(jnp.isfinite(zV_p), axis=-1)
        ap_b = jnp.where(valid, jnp.minimum(1.0, jnp.exp(jnp.minimum(log_a, 0.0))), 0.0)
        acc_b = v_acc_all[nid] < ap_b

        zb_new = zb_new.at[nid].set(jnp.where(acc_b, zb_p, zb0))
        zV_new = zV_new.at[nid].set(jnp.where(acc_b[:, None], zV_p, zV0))
        ap_v = ap_v.at[nid].set(ap_b)

        phi_final = jnp.where(b.mask, jnp.where(acc_b[:, None], phi_p, phi0), 0.0)
        psi_unsc_tot = psi_unsc_tot + jnp.sum(phi_final * b.weight_w)
        phi_movie_list.append(phi_final)

    zeta_new = OrdinalParams(a=za_mid, b=zb_new, U=zU_mid, V=zV_new)
    return zeta_new, psi_unsc_tot, tuple(phi_movie_list), ap_u, ap_v


# ---------------------------------------------------------------------------
# 4. Kernel K2: Exact Vectorized Collapsed `i-SIR` (K2a: 3D Block, K2b: 1D Line)
# ---------------------------------------------------------------------------


def _sample_and_logq_3d_mixture(
    key: jax.Array,
    x0: jnp.ndarray,         # (B, 3) current state
    anch_mu: jnp.ndarray,    # (B, 3) state-independent aligned anchor (a_hat, u_hat_1, u_hat_2)
    anch_sig: jnp.ndarray,   # (B, 3) widened proposal std
    n_cand: int,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Draw K-1 i.i.d. candidates from 4-component defensive 3D Gaussian mixture q_i (state-independent!),
    prepend x0 as candidate 0, and evaluate exact float64 log q_i(x^(k)) for k = 0..K-1.

    Mixture weights: 0.35 N(0, I) + 0.35 N(anch, sig^2) + 0.15 N(anch_flip, sig^2) + 0.15 N(0, 2.2^2 I).
    """
    B = x0.shape[0]
    Km1 = int(n_cand) - 1
    k_c, k_e = jr.split(key, 2)

    # 4 component means (B, 4, 3) and stds (B, 4, 3)
    anch_flip = jnp.stack([anch_mu[:, 0], -anch_mu[:, 1], -anch_mu[:, 2]], axis=-1)
    zeros3 = jnp.zeros_like(anch_mu)
    ones3 = jnp.ones_like(anch_mu)
    means = jnp.stack([zeros3, anch_mu, anch_flip, zeros3], axis=1)          # (B, 4, 3)
    stds = jnp.stack([ones3, anch_sig, anch_sig, 2.2 * ones3], axis=1)       # (B, 4, 3)
    log_w = jnp.asarray([math.log(0.35), math.log(0.35), math.log(0.15), math.log(0.15)], dtype=jnp.float64)

    # Sample component index for each (b, k) in (B, Km1)
    u = jr.uniform(k_c, shape=(B, Km1), dtype=jnp.float64)
    comp = (u >= 0.35).astype(jnp.int32) + (u >= 0.70).astype(jnp.int32) + (u >= 0.85).astype(jnp.int32)
    eps = jr.normal(k_e, shape=(B, Km1, 3), dtype=jnp.float64)

    b_idx = jnp.arange(B, dtype=jnp.int32)[:, None]
    sel_m = means[b_idx, comp]   # (B, Km1, 3)
    sel_s = stds[b_idx, comp]    # (B, Km1, 3)
    x_prop = sel_m + sel_s * eps
    x_all = jnp.concatenate([x0[:, None, :], x_prop], axis=1)  # (B, K, 3)

    # Exact log q_i(x^(k)) via logsumexp over the 4 components
    # diff: (B, K, 4, 3)
    diff = (x_all[:, :, None, :] - means[:, None, :, :]) / stds[:, None, :, :]
    log_det = jnp.sum(jnp.log(stds), axis=-1)  # (B, 4)
    comp_lp = log_w[None, None, :] - 1.5 * LOG_2PI - log_det[:, None, :] - 0.5 * jnp.sum(diff * diff, axis=-1)
    log_q = logsumexp(comp_lp, axis=-1)  # (B, K)
    return x_all, log_q


def _sample_and_logq_1d_mixture(
    key: jax.Array,
    t0: jnp.ndarray,         # (B,) current 1D coordinate along u_i
    proj_anch: jnp.ndarray,  # (B,) u_i^T x_hat_i (state-independent!)
    n_cand: int,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Draw K-1 i.i.d. candidates from 3-component defensive 1D Gaussian mixture q_1D(t):
        0.50 N(0, 1.0^2) + 0.35 N(0, 2.5^2) + 0.15 N(u_i^T x_hat_i, 0.75^2).
    """
    B = t0.shape[0]
    Km1 = int(n_cand) - 1
    k_c, k_e = jr.split(key, 2)

    z0 = jnp.zeros((B,), dtype=jnp.float64)
    o1 = jnp.ones((B,), dtype=jnp.float64)
    means = jnp.stack([z0, z0, proj_anch], axis=1)              # (B, 3)
    stds = jnp.stack([1.0 * o1, 2.5 * o1, 0.75 * o1], axis=1)   # (B, 3)
    log_w = jnp.asarray([math.log(0.50), math.log(0.35), math.log(0.15)], dtype=jnp.float64)

    u = jr.uniform(k_c, shape=(B, Km1), dtype=jnp.float64)
    comp = (u >= 0.50).astype(jnp.int32) + (u >= 0.85).astype(jnp.int32)
    eps = jr.normal(k_e, shape=(B, Km1), dtype=jnp.float64)

    b_idx = jnp.arange(B, dtype=jnp.int32)[:, None]
    t_prop = means[b_idx, comp] + stds[b_idx, comp] * eps
    t_all = jnp.concatenate([t0[:, None], t_prop], axis=1)  # (B, K)

    diff = (t_all[:, :, None] - means[:, None, :]) / stds[:, None, :]  # (B, K, 3)
    comp_lp = log_w[None, None, :] - 0.5 * LOG_2PI - jnp.log(stds)[:, None, :] - 0.5 * diff * diff
    log_q = logsumexp(comp_lp, axis=-1)  # (B, K)
    return t_all, log_q


def _isir_3d_bucket_update(
    b: CSRBucket,
    x0: jnp.ndarray,          # (B, 3)
    base_m: jnp.ndarray,      # (B, 3)
    base_sig: jnp.ndarray,    # (B, 3)
    anch_mu: jnp.ndarray,     # (B, 3)
    anch_sig: jnp.ndarray,    # (B, 3)
    nbr_bias_const: jnp.ndarray,  # (B, D_b) = mu0 + sb * other_bias[nbr]
    nbr_fac: jnp.ndarray,     # (B, D_b, 2) = other_fac[nbr]
    tau: jnp.ndarray,
    prior: PriorSpec,
    key: jax.Array,
    *,
    n_cand: int = 32,
    k_chunk: int = 8,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Exact 3D block independence i-SIR update on one CSR bucket. Returns (x_new (B,3), jumped (B,))."""
    B = x0.shape[0]
    sb = float(prior.sigma_b)
    g2 = float(prior.gamma2)
    w_sc = tau * b.weight_w  # (B, D_b), 0 on padded
    k_q, k_cat = jr.split(key, 2)

    x_all, log_q = _sample_and_logq_3d_mixture(k_q, x0, anch_mu, anch_sig, n_cand=n_cand)  # (B, K, 3), (B, K)

    # Gaussian base log-density on all K candidates: (B, K)
    r_base = (x_all - base_m[:, None, :]) / base_sig[:, None, :]
    log_base = -0.5 * jnp.sum(r_base * r_base, axis=-1)

    # Scan candidate chunks of size k_chunk to bound peak VRAM [B, k_chunk, D_b]
    assert n_cand % k_chunk == 0
    n_kc = n_cand // k_chunk
    x_chunks = x_all.reshape((B, n_kc, k_chunk, 3)).transpose((1, 0, 2, 3))  # (n_kc, B, kc, 3)

    def _eval_kc(_, xc):
        # xc: (B, kc, 3)
        m = (
            nbr_bias_const[:, None, :]
            + sb * xc[:, :, 0:1]
            + g2 * jnp.einsum("bkd,bmd->bkm", xc[:, :, 1:], nbr_fac)
        )  # (B, kc, D_b)
        phi = _ordinal_prob_bucket(m, b, prior.sigma0)
        psi = jnp.sum(phi * w_sc[:, None, :], axis=-1)  # (B, kc)
        return None, psi

    _, psi_chunks = jax.lax.scan(_eval_kc, None, x_chunks)  # (n_kc, B, kc)
    psi_all = psi_chunks.transpose((1, 0, 2)).reshape((B, n_cand))

    log_w = log_base + psi_all - log_q
    log_w = jnp.where(jnp.isfinite(log_w), log_w, -1e300)
    u = jr.uniform(k_cat, shape=(B, n_cand), minval=1e-15, maxval=1.0 - 1e-15, dtype=jnp.float64)
    j_sel = jnp.argmax(log_w - jnp.log(-jnp.log(u)), axis=-1)  # (B,)
    x_new = x_all[jnp.arange(B, dtype=jnp.int32), j_sel]
    return x_new, (j_sel != 0).astype(jnp.float64)


def _isir_1d_line_bucket_update(
    b: CSRBucket,
    x0: jnp.ndarray,          # (B, 3)
    base_m: jnp.ndarray,      # (B, 3)
    base_sig: jnp.ndarray,    # (B, 3)
    anch_mu: jnp.ndarray,     # (B, 3)
    nbr_bias_const: jnp.ndarray,  # (B, D_b)
    nbr_fac: jnp.ndarray,     # (B, D_b, 2)
    tau: jnp.ndarray,
    prior: PriorSpec,
    key: jax.Array,
    *,
    n_cand: int = 32,
    k_chunk: int = 8,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Exact 1D random-direction line i-SIR update on one CSR bucket (affine-in-t optimization!)."""
    B = x0.shape[0]
    sb = float(prior.sigma_b)
    g2 = float(prior.gamma2)
    w_sc = tau * b.weight_w
    k_dir, k_q, k_cat = jr.split(key, 3)

    # Random unit direction u_i ~ Unif(S^2) independent of x0
    g_dir = jr.normal(k_dir, shape=(B, 3), dtype=jnp.float64)
    u_dir = g_dir / jnp.maximum(jnp.linalg.norm(g_dir, axis=-1, keepdims=True), 1e-15)

    t0 = jnp.sum(u_dir * x0, axis=-1)             # (B,)
    x_perp = x0 - t0[:, None] * u_dir             # (B, 3), invariant along line!
    proj_anch = jnp.sum(u_dir * anch_mu, axis=-1) # (B,)

    t_all, log_q = _sample_and_logq_1d_mixture(k_q, t0, proj_anch, n_cand=n_cand)  # (B, K)
    x_all = x_perp[:, None, :] + t_all[:, :, None] * u_dir[:, None, :]             # (B, K, 3)

    r_base = (x_all - base_m[:, None, :]) / base_sig[:, None, :]
    log_base = -0.5 * jnp.sum(r_base * r_base, axis=-1)  # (B, K)

    # Affine-in-t precomputation ONCE per edge: m(t) = m_base + t * alpha
    m_base = (
        nbr_bias_const
        + sb * x_perp[:, 0:1]
        + g2 * jnp.sum(x_perp[:, None, 1:] * nbr_fac, axis=-1)
    )  # (B, D_b)
    alpha = (
        sb * u_dir[:, 0:1]
        + g2 * jnp.sum(u_dir[:, None, 1:] * nbr_fac, axis=-1)
    )  # (B, D_b)

    assert n_cand % k_chunk == 0
    n_kc = n_cand // k_chunk
    t_chunks = t_all.reshape((B, n_kc, k_chunk)).transpose((1, 0, 2))  # (n_kc, B, kc)

    def _eval_kc(_, tc):
        m = m_base[:, None, :] + tc[:, :, None] * alpha[:, None, :]  # (B, kc, D_b)
        phi = _ordinal_prob_bucket(m, b, prior.sigma0)
        psi = jnp.sum(phi * w_sc[:, None, :], axis=-1)               # (B, kc)
        return None, psi

    _, psi_chunks = jax.lax.scan(_eval_kc, None, t_chunks)
    psi_all = psi_chunks.transpose((1, 0, 2)).reshape((B, n_cand))

    log_w = log_base + psi_all - log_q
    log_w = jnp.where(jnp.isfinite(log_w), log_w, -1e300)
    u = jr.uniform(k_cat, shape=(B, n_cand), minval=1e-15, maxval=1.0 - 1e-15, dtype=jnp.float64)
    j_sel = jnp.argmax(log_w - jnp.log(-jnp.log(u)), axis=-1)
    x_new = x_all[jnp.arange(B, dtype=jnp.int32), j_sel]
    return x_new, (j_sel != 0).astype(jnp.float64)


def _get_aligned_anchors_user(
    zeta_V: jnp.ndarray,
    tau: jnp.ndarray,
    k_aux: jnp.ndarray,
    ref: Optional[D8Reference],
    I: int,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """State-independent (depends ONLY on V and k_aux, never on (a, U)!) anchor (mu, sig) of shape (I, 3)."""
    if ref is None:
        return jnp.zeros((I, 3), dtype=jnp.float64), jnp.ones((I, 3), dtype=jnp.float64)
    Q_v = _procrustes_o2(ref.mu_V, zeta_V)
    Q_m = D8_MATS[jnp.minimum(k_aux, 15)]
    use_qm = (tau < 0.999999) & (k_aux < 16)
    Q_al = jnp.where(use_qm, Q_m, Q_v)
    mu_U_al = ref.mu_U @ Q_al
    anch_mu = jnp.concatenate([ref.mu_a[:, None], mu_U_al], axis=-1)
    sa_p = jnp.clip(1.5 * ref.s_a, 0.25, 1.50)
    sU_p = jnp.clip(1.5 * ref.s_U, 0.25, 1.50)
    anch_sig = jnp.stack([sa_p, sU_p, sU_p], axis=-1)
    return anch_mu, anch_sig


def _get_aligned_anchors_movie(
    zeta_U: jnp.ndarray,
    tau: jnp.ndarray,
    k_aux: jnp.ndarray,
    ref: Optional[D8Reference],
    J: int,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """State-independent (depends ONLY on U and k_aux, never on (b, V)!) anchor (mu, sig) of shape (J, 3)."""
    if ref is None:
        return jnp.zeros((J, 3), dtype=jnp.float64), jnp.ones((J, 3), dtype=jnp.float64)
    Q_u = _procrustes_o2(ref.mu_U, zeta_U)
    Q_m = D8_MATS[jnp.minimum(k_aux, 15)]
    use_qm = (tau < 0.999999) & (k_aux < 16)
    Q_al = jnp.where(use_qm, Q_m, Q_u)
    mu_V_al = ref.mu_V @ Q_al
    anch_mu = jnp.concatenate([ref.mu_b[:, None], mu_V_al], axis=-1)
    sb_p = jnp.clip(1.5 * ref.s_b, 0.25, 1.50)
    sV_p = jnp.clip(1.5 * ref.s_V, 0.25, 1.50)
    anch_sig = jnp.stack([sb_p, sV_p, sV_p], axis=-1)
    return anch_mu, anch_sig


def csr_isir_sweep(
    zeta: OrdinalParams,
    csr: BipartiteCSRData,
    prior: PriorSpec,
    tau: jnp.ndarray,
    base: ConditionalBase,
    key: jax.Array,
    *,
    mode: str = "hybrid",   # "3d" (K2a on all), "1d" (K2b on all), "hybrid" (K2a <= max_3d_cap, K2b > max_3d_cap), "both" (K2a <= max_3d_cap then K2b all)
    max_3d_cap: int = 256,
    n_cand: int = 32,
    k_chunk: int = 8,
    ref: Optional[D8Reference] = None,
    k_aux: jnp.ndarray = jnp.int32(16),
) -> Tuple[OrdinalParams, jnp.ndarray, jnp.ndarray]:
    """Exact bipartite collapsed i-SIR sweep (users then movies).

    Returns: (zeta_new, jump_rate_u_mean, jump_rate_v_mean).
    """
    sb = float(prior.sigma_b)
    k_u_all, k_v_all = jr.split(key, 2)

    # ---- Users | (b, V) ----
    anch_u_mu, anch_u_sig = _get_aligned_anchors_user(zeta.V, tau, k_aux, ref, csr.I)
    za_mid = zeta.a
    zU_mid = zeta.U
    jmp_u_sum = jnp.float64(0.0)
    jmp_u_cnt = 0.0

    for bi, (b, cap) in enumerate(zip(csr.user_buckets, csr.user_caps)):
        nid = b.node_ids
        x0 = jnp.concatenate([za_mid[nid, None], zU_mid[nid]], axis=-1)
        bm = jnp.concatenate([base.m_a[nid, None], base.m_U[nid]], axis=-1)
        bs = jnp.stack([base.sig_a[nid], base.sig_U[nid], base.sig_U[nid]], axis=-1)
        b_const = csr.mu0 + sb * zeta.b[b.nbr_idx]
        zV_nbr = zeta.V[b.nbr_idx]
        kb = jr.fold_in(k_u_all, bi)

        do_3d = (mode == "3d") or (mode in ("hybrid", "both") and cap <= max_3d_cap)
        do_1d = (mode == "1d") or (mode == "both") or (mode == "hybrid" and cap > max_3d_cap)

        x_cur = x0
        if do_3d:
            kb1, kb = jr.split(kb)
            x_cur, ju = _isir_3d_bucket_update(
                b, x_cur, bm, bs, anch_u_mu[nid], anch_u_sig[nid], b_const, zV_nbr,
                tau, prior, kb1, n_cand=n_cand, k_chunk=k_chunk,
            )
            jmp_u_sum = jmp_u_sum + jnp.sum(ju)
            jmp_u_cnt += float(nid.shape[0])
        if do_1d:
            x_cur, ju = _isir_1d_line_bucket_update(
                b, x_cur, bm, bs, anch_u_mu[nid], b_const, zV_nbr,
                tau, prior, kb, n_cand=n_cand, k_chunk=k_chunk,
            )
            jmp_u_sum = jmp_u_sum + jnp.sum(ju)
            jmp_u_cnt += float(nid.shape[0])

        za_mid = za_mid.at[nid].set(x_cur[:, 0])
        zU_mid = zU_mid.at[nid].set(x_cur[:, 1:])

    # ---- Movies | (za_mid, zU_mid) ----
    anch_v_mu, anch_v_sig = _get_aligned_anchors_movie(zU_mid, tau, k_aux, ref, csr.J)
    zb_new = zeta.b
    zV_new = zeta.V
    jmp_v_sum = jnp.float64(0.0)
    jmp_v_cnt = 0.0

    for bi, (b, cap) in enumerate(zip(csr.movie_buckets, csr.movie_caps)):
        nid = b.node_ids
        x0 = jnp.concatenate([zb_new[nid, None], zV_new[nid]], axis=-1)
        bm = jnp.concatenate([base.m_b[nid, None], base.m_V[nid]], axis=-1)
        bs = jnp.stack([base.sig_b[nid], base.sig_V[nid], base.sig_V[nid]], axis=-1)
        a_const = csr.mu0 + sb * za_mid[b.nbr_idx]
        zU_nbr = zU_mid[b.nbr_idx]
        kb = jr.fold_in(k_v_all, bi)

        do_3d = (mode == "3d") or (mode in ("hybrid", "both") and cap <= max_3d_cap)
        do_1d = (mode == "1d") or (mode == "both") or (mode == "hybrid" and cap > max_3d_cap)

        x_cur = x0
        if do_3d:
            kb1, kb = jr.split(kb)
            x_cur, jv = _isir_3d_bucket_update(
                b, x_cur, bm, bs, anch_v_mu[nid], anch_v_sig[nid], a_const, zU_nbr,
                tau, prior, kb1, n_cand=n_cand, k_chunk=k_chunk,
            )
            jmp_v_sum = jmp_v_sum + jnp.sum(jv)
            jmp_v_cnt += float(nid.shape[0])
        if do_1d:
            x_cur, jv = _isir_1d_line_bucket_update(
                b, x_cur, bm, bs, anch_v_mu[nid], a_const, zU_nbr,
                tau, prior, kb, n_cand=n_cand, k_chunk=k_chunk,
            )
            jmp_v_sum = jmp_v_sum + jnp.sum(jv)
            jmp_v_cnt += float(nid.shape[0])

        zb_new = zb_new.at[nid].set(x_cur[:, 0])
        zV_new = zV_new.at[nid].set(x_cur[:, 1:])

    return (
        OrdinalParams(a=za_mid, b=zb_new, U=zU_mid, V=zV_new),
        jmp_u_sum / max(jmp_u_cnt, 1.0),
        jmp_v_sum / max(jmp_v_cnt, 1.0),
    )


# ---------------------------------------------------------------------------
# 5. Kernel K3: Zero-Data Exact 9D Likelihood-Invariant Group Sweep (GL(2) x R^5)
# ---------------------------------------------------------------------------


def _unwhitened_base_params(
    base: ConditionalBase, prior: PriorSpec
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Convert whitened ConditionalBase into unwhitened (mu_a, lam_a, mu_b, lam_b, mu_U, lam_U, mu_V, lam_V)."""
    sb = float(prior.sigma_b)
    g = float(prior.gamma)
    inv_sb2 = 1.0 / (sb * sb)
    inv_g2 = 1.0 / (g * g)
    return (
        sb * base.m_a,
        inv_sb2 / (base.sig_a * base.sig_a),
        sb * base.m_b,
        inv_sb2 / (base.sig_b * base.sig_b),
        g * base.m_U,
        inv_g2 / (base.sig_U * base.sig_U),
        g * base.m_V,
        inv_g2 / (base.sig_V * base.sig_V),
    )


def k3_move1_bias_shift(
    th: OrdinalParams, mu_a, lam_a, mu_b, lam_b, key: jax.Array
) -> OrdinalParams:
    """Move 1: Exact 1D Gaussian Gibbs global bias shift a -> a + d, b -> b - d."""
    prec = jnp.sum(lam_a) + jnp.sum(lam_b)
    h = jnp.sum(lam_b * (th.b - mu_b)) - jnp.sum(lam_a * (th.a - mu_a))
    delta = (h / prec) + jr.normal(key, (), dtype=jnp.float64) / jnp.sqrt(prec)
    return OrdinalParams(a=th.a + delta, b=th.b - delta, U=th.U, V=th.V)


def k3_move2_u_to_b(
    th: OrdinalParams, mu_b, lam_b, mu_U, lam_U, key: jax.Array
) -> OrdinalParams:
    """Move 2: Exact 2D Gaussian Gibbs user-factor to movie-bias shift U -> U + 1 c^T, b -> b - V c."""
    D = th.U.shape[1]
    V_w = th.V * lam_b[:, None]
    Lam = jnp.sum(lam_U) * jnp.eye(D, dtype=jnp.float64) + th.V.T @ V_w
    h = th.V.T @ (lam_b * (th.b - mu_b)) - jnp.sum(lam_U[:, None] * (th.U - mu_U), axis=0)
    L = jnp.linalg.cholesky(Lam + 1e-12 * jnp.eye(D, dtype=jnp.float64))
    mean_c = jax.scipy.linalg.cho_solve((L, True), h)
    z = jr.normal(key, (D,), dtype=jnp.float64)
    # Solve L^T eps = z -> Cov(eps) = L^{-T} L^{-1} = Lam^{-1}
    eps = jax.scipy.linalg.solve_triangular(L.T, z, lower=False)
    c = mean_c + eps
    return OrdinalParams(a=th.a, b=th.b - th.V @ c, U=th.U + c[None, :], V=th.V)


def k3_move3_v_to_a(
    th: OrdinalParams, mu_a, lam_a, mu_V, lam_V, key: jax.Array
) -> OrdinalParams:
    """Move 3: Exact 2D Gaussian Gibbs movie-factor to user-bias shift V -> V + 1 d^T, a -> a - U d."""
    D = th.V.shape[1]
    U_w = th.U * lam_a[:, None]
    Lam = jnp.sum(lam_V) * jnp.eye(D, dtype=jnp.float64) + th.U.T @ U_w
    h = th.U.T @ (lam_a * (th.a - mu_a)) - jnp.sum(lam_V[:, None] * (th.V - mu_V), axis=0)
    L = jnp.linalg.cholesky(Lam + 1e-12 * jnp.eye(D, dtype=jnp.float64))
    mean_d = jax.scipy.linalg.cho_solve((L, True), h)
    z = jr.normal(key, (D,), dtype=jnp.float64)
    eps = jax.scipy.linalg.solve_triangular(L.T, z, lower=False)
    d = mean_d + eps
    return OrdinalParams(a=th.a - th.U @ d, b=th.b, U=th.U, V=th.V + d[None, :])


def k3_move4_upper_shear(
    th: OrdinalParams, mu_U, lam_U, mu_V, lam_V, key: jax.Array
) -> OrdinalParams:
    """Move 4: Exact 1D Gaussian Gibbs upper shear U[:,0] += u U[:,1], V[:,1] -= u V[:,0] (det = 1)."""
    u0, u1 = th.U[:, 0], th.U[:, 1]
    v0, v1 = th.V[:, 0], th.V[:, 1]
    prec = jnp.sum(lam_U * u1 * u1) + jnp.sum(lam_V * v0 * v0)
    h = jnp.sum(lam_V * v0 * (v1 - mu_V[:, 1])) - jnp.sum(lam_U * u1 * (u0 - mu_U[:, 0]))
    safe_prec = jnp.maximum(prec, 1e-30)
    u_draw = jnp.where(
        prec > 1e-24,
        (h / safe_prec) + jr.normal(key, (), dtype=jnp.float64) / jnp.sqrt(safe_prec),
        0.0,
    )
    U_new = jnp.stack([u0 + u_draw * u1, u1], axis=-1)
    V_new = jnp.stack([v0, v1 - u_draw * v0], axis=-1)
    return OrdinalParams(a=th.a, b=th.b, U=U_new, V=V_new)


def k3_move5_lower_shear(
    th: OrdinalParams, mu_U, lam_U, mu_V, lam_V, key: jax.Array
) -> OrdinalParams:
    """Move 5: Exact 1D Gaussian Gibbs lower shear U[:,1] += v U[:,0], V[:,0] -= v V[:,1] (det = 1)."""
    u0, u1 = th.U[:, 0], th.U[:, 1]
    v0, v1 = th.V[:, 0], th.V[:, 1]
    prec = jnp.sum(lam_U * u0 * u0) + jnp.sum(lam_V * v1 * v1)
    h = jnp.sum(lam_V * v1 * (v0 - mu_V[:, 0])) - jnp.sum(lam_U * u0 * (u1 - mu_U[:, 1]))
    safe_prec = jnp.maximum(prec, 1e-30)
    v_draw = jnp.where(
        prec > 1e-24,
        (h / safe_prec) + jr.normal(key, (), dtype=jnp.float64) / jnp.sqrt(safe_prec),
        0.0,
    )
    U_new = jnp.stack([u0, u1 + v_draw * u0], axis=-1)
    V_new = jnp.stack([v0 - v_draw * v1, v1], axis=-1)
    return OrdinalParams(a=th.a, b=th.b, U=U_new, V=V_new)


def k3_move6_hyperbolic_scale(
    th: OrdinalParams, mu_U, lam_U, mu_V, lam_V, key: jax.Array, n_mh: int = 8
) -> OrdinalParams:
    """Move 6: Exact hyperbolic per-axis scaling U[:,d] *= e^{s_d}, V[:,d] *= e^{-s_d}
    with exact Jacobian |(e^s)^I (e^{-s})^J| = exp((I - J) s) and orbit-invariant proposal scale!
    """
    I = float(th.U.shape[0])
    J = float(th.V.shape[0])
    imj = I - J
    D = th.U.shape[1]
    ks = jr.split(key, D)

    def _scale_one_axis(u_col, v_col, mu_u_c, mu_v_c, k_ax):
        alpha = jnp.sum(lam_U * u_col * u_col)
        beta = jnp.sum(lam_V * v_col * v_col)
        gam_u = jnp.sum(lam_U * u_col * mu_u_c)
        gam_v = jnp.sum(lam_V * v_col * mu_v_c)
        # Strictly orbit-invariant scale (alpha*beta is invariant under (e^s, e^-s)!)
        sig_s = jnp.minimum(0.25, 1.2 / jnp.sqrt(4.0 * jnp.sqrt(jnp.maximum(alpha * beta, 0.0)) + 1.0))

        def _log_g(s):
            es = jnp.exp(jnp.clip(s, -20.0, 20.0))
            ems = jnp.exp(jnp.clip(-s, -20.0, 20.0))
            return imj * s - 0.5 * (alpha * es * es - 2.0 * gam_u * es + beta * ems * ems - 2.0 * gam_v * ems)

        def mh_body(carry, idx):
            s_c, lg_c = carry
            k_p, k_u = jr.split(jr.fold_in(k_ax, idx))
            s_p = s_c + sig_s * jr.normal(k_p, (), dtype=jnp.float64)
            lg_p = _log_g(s_p)
            log_a = lg_p - lg_c
            ap = jnp.where(jnp.isfinite(log_a), jnp.minimum(1.0, jnp.exp(jnp.minimum(log_a, 0.0))), 0.0)
            acc = jr.uniform(k_u, (), dtype=jnp.float64) < ap
            return (jnp.where(acc, s_p, s_c), jnp.where(acc, lg_p, lg_c)), None

        (s_f, _), _ = jax.lax.scan(mh_body, (jnp.float64(0.0), _log_g(jnp.float64(0.0))), jnp.arange(n_mh))
        return u_col * jnp.exp(s_f), v_col * jnp.exp(-s_f)

    u_cols, v_cols = [], []
    for d in range(D):
        uc, vc = _scale_one_axis(th.U[:, d], th.V[:, d], mu_U[:, d], mu_V[:, d], ks[d])
        u_cols.append(uc)
        v_cols.append(vc)
    return OrdinalParams(a=th.a, b=th.b, U=jnp.stack(u_cols, axis=-1), V=jnp.stack(v_cols, axis=-1))


def k3_move7_orthogonal(
    th: OrdinalParams,
    mu_U,
    lam_U,
    mu_V,
    lam_V,
    key: jax.Array,
    *,
    isotropic_zero_mean: jnp.ndarray | bool = True,
) -> OrdinalParams:
    """Move 7: Exact O(2) orthogonal move (Haar O(2) accepted w.p. 1 when base is isotropic zero-mean;
    symmetric local SO(2) rotation MH on (-pi/8, pi/8) when base has non-zero anchor at tau < 1).
    """
    k_th, k_sg, k_acc = jr.split(key, 3)
    # Full Haar O(2) draw
    ang_haar = jr.uniform(k_th, (), minval=0.0, maxval=2.0 * math.pi, dtype=jnp.float64)
    sg_haar = jnp.where(jr.uniform(k_sg, (), dtype=jnp.float64) < 0.5, 1.0, -1.0)
    c_h, s_h = jnp.cos(ang_haar), jnp.sin(ang_haar)
    Q_haar = jnp.array([[c_h, -sg_haar * s_h], [s_h, sg_haar * c_h]], dtype=jnp.float64)

    # Local symmetric SO(2) draw on (-pi/8, pi/8) for non-zero-mean conditional base
    ang_loc = (ang_haar / (2.0 * math.pi) - 0.5) * (math.pi / 4.0)  # Unif(-pi/8, pi/8)
    c_l, s_l = jnp.cos(ang_loc), jnp.sin(ang_loc)
    Q_loc = jnp.array([[c_l, -s_l], [s_l, c_l]], dtype=jnp.float64)

    Q = jnp.where(isotropic_zero_mean, Q_haar, Q_loc)
    U_p = th.U @ Q
    V_p = th.V @ Q

    # Exact MH log-ratio (0 identically when isotropic_zero_mean is True!)
    # sum_i lam_i (U_i Q) . mu_i = sum_{a,b} (U^T diag(lam) mu)_{a,b} Q_{a,b}
    M = (th.U * lam_U[:, None]).T @ mu_U + (th.V * lam_V[:, None]).T @ mu_V
    log_a = jnp.where(isotropic_zero_mean, 0.0, jnp.sum(M * Q) - jnp.trace(M))
    ap = jnp.where(jnp.isfinite(log_a), jnp.minimum(1.0, jnp.exp(jnp.minimum(log_a, 0.0))), 0.0)
    acc = jr.uniform(k_acc, (), dtype=jnp.float64) < ap
    return OrdinalParams(a=th.a, b=th.b, U=jnp.where(acc, U_p, th.U), V=jnp.where(acc, V_p, th.V))


def k3_marginal_d8_jump(zeta: OrdinalParams, key: jax.Array) -> OrdinalParams:
    """Exact marginal D_8 symmetry move (U, V) -> (U R, V R) for R ~ Unif(D_8),
    accepted with probability 1 for ALL tau in [0, 1] under D_8-symmetrized Pi_ref!
    """
    m = jr.randint(key, (), minval=0, maxval=16)
    R = D8_MATS[m]
    return OrdinalParams(a=zeta.a, b=zeta.b, U=zeta.U @ R, V=zeta.V @ R)


def gl2_r5_group_sweep(
    zeta: OrdinalParams,
    prior: PriorSpec,
    base: ConditionalBase,
    key: jax.Array,
    *,
    isotropic_zero_mean: jnp.ndarray | bool = True,
    n_scale_mh: int = 8,
) -> OrdinalParams:
    """Full 9D exact likelihood-invariant group sweep (Moves 1--7) in whitened coordinates.
    Touches ZERO training edges (< 0.05 ms). Preserves exact conditional target given `base`!
    """
    k1, k2, k3, k4, k5, k6, k7 = jr.split(key, 7)
    mu_a, lam_a, mu_b, lam_b, mu_U, lam_U, mu_V, lam_V = _unwhitened_base_params(base, prior)
    th = unwhiten(zeta, prior)
    th = k3_move1_bias_shift(th, mu_a, lam_a, mu_b, lam_b, k1)
    th = k3_move2_u_to_b(th, mu_b, lam_b, mu_U, lam_U, k2)
    th = k3_move3_v_to_a(th, mu_a, lam_a, mu_V, lam_V, k3)
    th = k3_move4_upper_shear(th, mu_U, lam_U, mu_V, lam_V, k4)
    th = k3_move5_lower_shear(th, mu_U, lam_U, mu_V, lam_V, k5)
    th = k3_move6_hyperbolic_scale(th, mu_U, lam_U, mu_V, lam_V, k6, n_mh=n_scale_mh)
    th = k3_move7_orthogonal(th, mu_U, lam_U, mu_V, lam_V, k7, isotropic_zero_mean=isotropic_zero_mean)
    return whiten(th, prior)


# ---------------------------------------------------------------------------
# 6. Composite Exact Single-Particle Transition (Marginal Invariant to q_tilde_tau)
# ---------------------------------------------------------------------------


def composite_v3_transition(
    zeta: OrdinalParams,
    csr: BipartiteCSRData,
    prior: PriorSpec,
    tau: jnp.ndarray,
    omega: BipartiteOmega,
    eps_u: jnp.ndarray,
    eps_v: jnp.ndarray,
    key: jax.Array,
    *,
    ref: Optional[D8Reference] = None,
    l_lf: int = 3,
    step_jitter: float = 0.15,
    fast_f32_grad: bool = False,
    do_isir: bool = False,
    isir_mode: str = "hybrid",
    isir_max_3d_cap: int = 256,
    isir_n_cand: int = 32,
    isir_k_chunk: int = 8,
    do_k3: bool = True,
) -> Tuple[OrdinalParams, jnp.ndarray, Tuple[jnp.ndarray, ...], jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Exact marginal transition invariant to q_tilde_tau(zeta):
      1. Exact 17-way Gibbs draw k_aux ~ P_tau(k | zeta)
      2. Conditional Gaussian base `base = d8_conditional_base(tau, k_aux, ref)`
      3. Kernel K1 (CSR-fused inf-GHMC)
      4. Optional Kernel K2 (collapsed 3D/1D i-SIR)
      5. Optional Kernel K3 (9D GL(2) x R^5 group sweep + marginal D_8 jump)
    Returns:
      (zeta_new, psi_unsc, phi_movie_buckets, log_pi0, log_pk, ap_u, ap_v, jmp_u, jmp_v)
    """
    k_aux_k, k_k1, k_k2, k_k3, k_d8 = jr.split(key, 5)
    _, log_pk0 = d8_log_components(zeta, ref)
    k_aux = d8_gibbs_aux(k_aux_k, log_pk0, tau, ref)
    base = d8_conditional_base(tau, k_aux, ref, csr.I, csr.J, prior.rank)
    iso_zero = (ref is None) | (tau >= 0.999999) | (k_aux == 16)

    zn, psi_u, phi_m, ap_u, ap_v = csr_bipartite_inf_ghmc_step(
        zeta, csr, prior, tau, base, omega, eps_u, eps_v, k_k1,
        l_lf=l_lf, step_jitter=step_jitter, fast_f32_grad=fast_f32_grad,
    )
    if do_isir:
        zn, jmp_u, jmp_v = csr_isir_sweep(
            zn, csr, prior, tau, base, k_k2,
            mode=isir_mode, max_3d_cap=isir_max_3d_cap,
            n_cand=isir_n_cand, k_chunk=isir_k_chunk, ref=ref, k_aux=k_aux,
        )
        psi_u, phi_m = csr_eval_psi_and_phi(zn, csr, prior)
    else:
        jmp_u = jnp.float64(0.0)
        jmp_v = jnp.float64(0.0)

    if do_k3:
        zn = gl2_r5_group_sweep(zn, prior, base, k_k3, isotropic_zero_mean=iso_zero)
        if ref is not None:
            zn = k3_marginal_d8_jump(zn, k_d8)
    # Note: K3 and D_8 jump are strictly score-invariant so psi_u and phi_m remain exact!
    log_pi0_n, log_pk_n = d8_log_components(zn, ref)
    return zn, psi_u, phi_m, log_pi0_n, log_pk_n, ap_u, ap_v, jmp_u, jmp_v


# ---------------------------------------------------------------------------
# 7. Training-Only Cold Pilot for Building D8Reference on Target Q_{z_bar}
# ---------------------------------------------------------------------------


def _find_qz_map_newton(z_init: OrdinalParams, sbd, prior: PriorSpec, n_steps: int = 40) -> OrdinalParams:
    """Fast ~1s alternating damped diagonal-Newton ascent on psi_{z_bar}(z) + log pi_0(z)
    (strictly training-only, touches zero val/test edges).
    """
    sb = float(prior.sigma_b)
    g2 = float(prior.gamma2)
    s0 = float(prior.sigma0)
    inv_sqrt2pi = 1.0 / math.sqrt(2.0 * math.pi)

    def step(z, _):
        # User half-step
        m = sbd.mu0 + sb * (z.a[sbd.u_i] + z.b[sbd.u_j]) + g2 * jnp.sum(z.U[sbd.u_i] * z.V[sbd.u_j], axis=-1)
        u_hi = (sbd.u_thi - m) / s0
        u_lo = (sbd.u_tlo - m) / s0
        n_hi = jnp.where(sbd.u_c5, 0.0, jnp.exp(-0.5 * u_hi * u_hi) * inv_sqrt2pi)
        n_lo = jnp.where(sbd.u_c1, 0.0, jnp.exp(-0.5 * u_lo * u_lo) * inv_sqrt2pi)
        dphi = (n_lo - n_hi) / s0
        d2phi = (u_lo * n_lo - u_hi * n_hi) / (s0 * s0)
        g_e = sbd.u_w * dphi
        c_e = jnp.maximum(-sbd.u_w * d2phi, 0.0) + 0.05 * sbd.u_w * jnp.abs(dphi)
        ga = sb * jax.ops.segment_sum(g_e, sbd.u_i, sbd.I, indices_are_sorted=True) - z.a
        ha = 1.0 + (sb * sb) * jax.ops.segment_sum(c_e, sbd.u_i, sbd.I, indices_are_sorted=True)
        V_e = z.V[sbd.u_j]
        gU = g2 * jax.ops.segment_sum(g_e[:, None] * V_e, sbd.u_i, sbd.I, indices_are_sorted=True) - z.U
        hU = 1.0 + (g2 * g2) * jax.ops.segment_sum(c_e[:, None] * (V_e * V_e), sbd.u_i, sbd.I, indices_are_sorted=True)
        za = z.a + jnp.clip(0.6 * ga / ha, -0.5, 0.5)
        zU = z.U + jnp.clip(0.6 * gU / hU, -0.5, 0.5)

        # Movie half-step
        m = sbd.mu0 + sb * (za[sbd.v_i] + z.b[sbd.v_j]) + g2 * jnp.sum(zU[sbd.v_i] * z.V[sbd.v_j], axis=-1)
        u_hi = (sbd.v_thi - m) / s0
        u_lo = (sbd.v_tlo - m) / s0
        n_hi = jnp.where(sbd.v_c5, 0.0, jnp.exp(-0.5 * u_hi * u_hi) * inv_sqrt2pi)
        n_lo = jnp.where(sbd.v_c1, 0.0, jnp.exp(-0.5 * u_lo * u_lo) * inv_sqrt2pi)
        dphi = (n_lo - n_hi) / s0
        d2phi = (u_lo * n_lo - u_hi * n_hi) / (s0 * s0)
        g_e = sbd.v_w * dphi
        c_e = jnp.maximum(-sbd.v_w * d2phi, 0.0) + 0.05 * sbd.v_w * jnp.abs(dphi)
        gb = sb * jax.ops.segment_sum(g_e, sbd.v_j, sbd.J, indices_are_sorted=True) - z.b
        hb = 1.0 + (sb * sb) * jax.ops.segment_sum(c_e, sbd.v_j, sbd.J, indices_are_sorted=True)
        U_e = zU[sbd.v_i]
        gV = g2 * jax.ops.segment_sum(g_e[:, None] * U_e, sbd.v_j, sbd.J, indices_are_sorted=True) - z.V
        hV = 1.0 + (g2 * g2) * jax.ops.segment_sum(c_e[:, None] * (U_e * U_e), sbd.v_j, sbd.J, indices_are_sorted=True)
        zb = z.b + jnp.clip(0.6 * gb / hb, -0.5, 0.5)
        zV = z.V + jnp.clip(0.6 * gV / hV, -0.5, 0.5)
        return OrdinalParams(za, zb, zU, zV), None

    zf, _ = jax.lax.scan(step, z_init, None, length=n_steps)
    return zf


def _eval_exact_diag_hessian(z: OrdinalParams, sbd, prior: PriorSpec) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Exact diagonal negative curvature H_ii = -d^2/dz_i^2 (psi_{z_bar}(z) + log pi_0(z)) at z."""
    sb = float(prior.sigma_b)
    g2 = float(prior.gamma2)
    s0 = float(prior.sigma0)
    inv_sqrt2pi = 1.0 / math.sqrt(2.0 * math.pi)
    m = sbd.mu0 + sb * (z.a[sbd.u_i] + z.b[sbd.u_j]) + g2 * jnp.sum(z.U[sbd.u_i] * z.V[sbd.u_j], axis=-1)
    u_hi = (sbd.u_thi - m) / s0
    u_lo = (sbd.u_tlo - m) / s0
    n_hi = jnp.where(sbd.u_c5, 0.0, jnp.exp(-0.5 * u_hi * u_hi) * inv_sqrt2pi)
    n_lo = jnp.where(sbd.u_c1, 0.0, jnp.exp(-0.5 * u_lo * u_lo) * inv_sqrt2pi)
    d2phi = (u_lo * n_lo - u_hi * n_hi) / (s0 * s0)
    c_e = jnp.maximum(-sbd.u_w * d2phi, 0.0)
    H_a = 1.0 + (sb * sb) * jax.ops.segment_sum(c_e, sbd.u_i, sbd.I, indices_are_sorted=True)
    H_b = 1.0 + (sb * sb) * jax.ops.segment_sum(c_e[sbd.u_to_v], sbd.v_j, sbd.J, indices_are_sorted=True)
    v2 = 0.5 * jnp.sum(z.V[sbd.u_j] ** 2, axis=-1)
    u2 = 0.5 * jnp.sum(z.U[sbd.v_i] ** 2, axis=-1)
    H_U = 1.0 + (g2 * g2) * jax.ops.segment_sum(c_e * v2, sbd.u_i, sbd.I, indices_are_sorted=True)
    H_V = 1.0 + (g2 * g2) * jax.ops.segment_sum(c_e[sbd.u_to_v] * u2, sbd.v_j, sbd.J, indices_are_sorted=True)
    return H_a, H_b, H_U, H_V


def fit_d8_reference_pilot(
    ds: MovieLensDataset,
    prior: PriorSpec,
    theta_map: OrdinalParams,
    d_blend: BipartiteOmega,
    z_bar: np.ndarray,
    lam_over_n: float,
    *,
    z_floor: float = 1e-4,
    n_chains: int = 8,
    n_burnin: int = 80,
    n_keep: int = 80,
    s_mult: float = 1.15,
    alpha_geom: float = 0.65,
    s_min: float = 0.02,
    s_max: float = 1.25,
    eps_def: float = 0.02,
    sigma_def: float = 1.25,
    fast_f32_grad: bool = True,
    seed: int = 0,
) -> D8Reference:
    """Fit a training-only Jeffreys-optimal D_8-symmetrized reference Pi_ref on target Q_{z_bar}:
      1. Fast ~1s damped diagonal-Newton ascent from Phase-0 MAP to the Q_{z_bar} mode z_qmap.
      2. Short ~15s single-gauge K1-only cold pilot (NO K3 gauge diffusion, preventing 9D GL(2) x R^5
         blur of the diagonal reference!) around z_qmap to measure single-gauge mean m1 and marginal std s_marg.
      3. Exact w_e-weighted diagonal Hessian at m1 giving conditional std s_cond = H_ii^{-1/2}.
      4. Jeffreys-optimal interpolation s = clip(s_mult * s_marg^alpha * s_cond^(1-alpha), s_min, s_max),
         symmetrized over D_8 with defensive heavy tail (eps_def, sigma_def).
    Strictly touches zero val/test data.
    """
    t0 = time.perf_counter()
    from pro_efp.movielens.certify_v3_fast import (
        build_sorted_bipartite_data,
        fast_composite_v3_transition,
        fast_eval_psi_and_phi_u,
    )
    tr, _, _ = build_edges_for_prior(ds, prior)
    w_e = float(lam_over_n) / np.maximum(np.asarray(z_bar, dtype=np.float64), float(z_floor))
    sbd = build_sorted_bipartite_data(tr, w_e, max_3d_deg=256)

    I, J, D = ds.I, ds.J, prior.rank
    K = int(n_chains)
    z_map = whiten(theta_map, prior)
    z_qmap = jax.jit(lambda z: _find_qz_map_newton(z, sbd, prior, 40))(z_map)
    Ha0, Hb0, HU0, HV0 = jax.jit(lambda z: _eval_exact_diag_hessian(z, sbd, prior))(z_qmap)
    sc0_a, sc0_b, sc0_U, sc0_V = 1.0 / jnp.sqrt(Ha0), 1.0 / jnp.sqrt(Hb0), 1.0 / jnp.sqrt(HU0), 1.0 / jnp.sqrt(HV0)

    om1 = jax.tree_util.tree_map(lambda x: x[0], omega_from_d_blend_v3(d_blend, jnp.array([1.0]), lam_over_n, ref=None))

    key = jr.key(960_000 + int(seed) * 53)
    key, k0, k1, k2 = jr.split(key, 4)
    eps0 = sample_std_normal_params(k0, I, J, D, prefix=(K,))
    z0 = OrdinalParams(
        a=z_qmap.a[None, :] + 0.5 * sc0_a[None, :] * eps0.a,
        b=z_qmap.b[None, :] + 0.5 * sc0_b[None, :] * eps0.b,
        U=z_qmap.U[None, :, :] + 0.5 * sc0_U[None, :, None] * eps0.U,
        V=z_qmap.V[None, :, :] + 0.5 * sc0_V[None, :, None] * eps0.V,
    )
    _, phi0 = jax.jit(lambda z: jax.vmap(lambda z1: fast_eval_psi_and_phi_u(z1, sbd, prior))(z))(z0)
    leu0 = jnp.full((I,), math.log(0.70), dtype=jnp.float64)
    lev0 = jnp.full((J,), math.log(0.70), dtype=jnp.float64)

    @partial(jax.jit, static_argnames=("n_steps", "adapt"))
    def _run_pilot(zc0, phic0, leu, lev, off, rk, n_steps: int, adapt: bool):
        def _one(z1, p1, eu, ev, k1_):
            zn, pn, _, _, _, apu, apv, _, _ = fast_composite_v3_transition(
                z1, p1, sbd, prior, jnp.float64(1.0), om1, eu, ev, k1_,
                ref=None, l_lf=3, step_jitter=0.15, fast_f32_grad=fast_f32_grad,
                do_isir=False, do_k3=False,
            )
            return zn, pn, apu, apv

        def body(carry, loc_i):
            zc, phic, leu_c, lev_c, s1a, s2a, s1b, s2b, s1U, s2U, s1V, s2V = carry
            t = off + loc_i
            ks = jr.split(jr.fold_in(rk, loc_i), K)
            zn, pn, apu, apv = jax.vmap(
                lambda z1, p1, k1_: _one(z1, p1, jnp.exp(leu_c), jnp.exp(lev_c), k1_)
            )(zc, phic, ks)
            if adapt:
                eta = 0.15 / jnp.sqrt(1.0 + t.astype(jnp.float64) / 20.0)
                leu_c = jnp.clip(leu_c + eta * (jnp.mean(apu, axis=0) - 0.65), math.log(1e-3), math.log(3.0))
                lev_c = jnp.clip(lev_c + eta * (jnp.mean(apv, axis=0) - 0.65), math.log(1e-3), math.log(3.0))
            return (
                zn, pn, leu_c, lev_c,
                s1a + jnp.mean(zn.a, axis=0), s2a + jnp.mean(zn.a * zn.a, axis=0),
                s1b + jnp.mean(zn.b, axis=0), s2b + jnp.mean(zn.b * zn.b, axis=0),
                s1U + jnp.mean(zn.U, axis=0), s2U + jnp.mean(zn.U * zn.U, axis=0),
                s1V + jnp.mean(zn.V, axis=0), s2V + jnp.mean(zn.V * zn.V, axis=0),
            ), None

        za_z = jnp.zeros((I,), dtype=jnp.float64)
        zb_z = jnp.zeros((J,), dtype=jnp.float64)
        zU_z = jnp.zeros((I, D), dtype=jnp.float64)
        zV_z = jnp.zeros((J, D), dtype=jnp.float64)
        (zf, phif, leuf, levf, s1a, s2a, s1b, s2b, s1U, s2U, s1V, s2V), _ = jax.lax.scan(
            body, (zc0, phic0, leu, lev, za_z, za_z, zb_z, zb_z, zU_z, zU_z, zV_z, zV_z), jnp.arange(n_steps, dtype=jnp.int32)
        )
        inv_s = 1.0 / float(n_steps)
        return (
            zf, phif, leuf, levf,
            s1a * inv_s, s2a * inv_s, s1b * inv_s, s2b * inv_s,
            s1U * inv_s, s2U * inv_s, s1V * inv_s, s2V * inv_s,
        )

    zc, phic, leu, lev, *_ = _run_pilot(z0, phi0, leu0, lev0, jnp.int32(0), k1, n_burnin, True)
    _, _, _, _, m1a, m2a, m1b, m2b, m1U, m2U, m1V, m2V = _run_pilot(zc, phic, leu, lev, jnp.int32(n_burnin), k2, n_keep, False)
    jax.block_until_ready(m1a)

    sm_a = jnp.sqrt(jnp.maximum(m2a - m1a * m1a, 1e-6))
    sm_b = jnp.sqrt(jnp.maximum(m2b - m1b * m1b, 1e-6))
    sm_U = jnp.sqrt(0.5 * jnp.sum(jnp.maximum(m2U - m1U * m1U, 1e-6), axis=-1))
    sm_V = jnp.sqrt(0.5 * jnp.sum(jnp.maximum(m2V - m1V * m1V, 1e-6), axis=-1))

    Ha_m, Hb_m, HU_m, HV_m = jax.jit(lambda z: _eval_exact_diag_hessian(z, sbd, prior))(OrdinalParams(m1a, m1b, m1U, m1V))
    sc_a, sc_b, sc_U, sc_V = 1.0 / jnp.sqrt(Ha_m), 1.0 / jnp.sqrt(Hb_m), 1.0 / jnp.sqrt(HU_m), 1.0 / jnp.sqrt(HV_m)

    ag = float(alpha_geom)
    sa = jnp.clip(float(s_mult) * (sm_a ** ag) * (sc_a ** (1.0 - ag)), float(s_min), float(s_max))
    sb = jnp.clip(float(s_mult) * (sm_b ** ag) * (sc_b ** (1.0 - ag)), float(s_min), float(s_max))
    sU = jnp.clip(float(s_mult) * (sm_U ** ag) * (sc_U ** (1.0 - ag)), float(s_min), float(s_max))
    sV = jnp.clip(float(s_mult) * (sm_V ** ag) * (sc_V ** (1.0 - ag)), float(s_min), float(s_max))

    print(
        f"  [D8RefPilot] lam/n={lam_over_n:.4f} | mean(s_a,s_b,s_U,s_V)="
        f"({float(jnp.mean(sa)):.3f},{float(jnp.mean(sb)):.3f},{float(jnp.mean(sU)):.3f},{float(jnp.mean(sV)):.3f}) "
        f"| wall={time.perf_counter()-t0:.1f}s",
        flush=True,
    )
    return D8Reference(
        mu_a=m1a, mu_b=m1b, mu_U=m1U, mu_V=m1V,
        s_a=sa, s_b=sb, s_U=sU, s_V=sV,
        eps_def=float(eps_def), sigma_def=float(sigma_def),
    )


# ---------------------------------------------------------------------------
# 8. Gap Estimators (LOO Jackknife + Delta Method + Legacy) & Strict Pass Criteria
# ---------------------------------------------------------------------------


def _clean_eval_scalars(ev: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "nll": float(ev["nll"]),
        "nll_pol": float(ev["nll_polarizing"]),
        "nll_con": float(ev["nll_consensus"]),
        "rps": float(ev["rps"]),
        "rps_pol": float(ev["rps_polarizing"]),
        "rps_con": float(ev["rps_consensus"]),
        "brier": float(ev["brier"]),
        "acc": float(ev["acc"]),
        "rmse": float(ev["rmse"]),
        "ece_rpit": float(ev["pit_all"]["ece_rpit"]),
        "ece_rpit_pol": float(ev["pit_polarizing"]["ece_rpit"]),
        "ece_rpit_con": float(ev["pit_consensus"]["ece_rpit"]),
        "cov50_all": float(ev["pit_all"]["cov50"]),
        "cov80_all": float(ev["pit_all"]["cov80"]),
        "cov80_pol": float(ev["pit_polarizing"]["cov80"]),
        "cov80_con": float(ev["pit_consensus"]["cov80"]),
        "n_gt_5_nats": int(ev["n_gt_5_nats"]),
        "n_gt_8_nats": int(ev["n_gt_8_nats"]),
        "n_gt_10_nats": int(ev["n_gt_10_nats"]),
        "max_nll": float(ev["max_nll"]),
        "p999_nll": float(ev["p999_nll"]),
    }


def summarize_certification_v3(
    ds: MovieLensDataset,
    z_bar: np.ndarray,
    z_floor: float,
    mu_pops: np.ndarray,           # (L, n_train) float64
    P_val_pops: np.ndarray,        # (L, n_val, 5) float64
    P_test_pops: np.ndarray,       # (L, n_test, 5) float64
    diag_pops: np.ndarray,         # (L, S, 2 + n_pr + n_surp): [psi_unsc, log_q, probe32..., surprise32...]
    *,
    n_probe: int = 32,
    n_surprise: int = 32,
    arch: str = "nrpt_v3",
    label: str = "Cert-v3",
    wall_seconds: float = 0.0,
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Compute Leave-One-Population-Out Jackknife, Second-Order Delta-method, legacy Split/Quad gaps,
    rank-normalized split-Rhat (on psi, log_q, 32 held-out probes, 32 lowest-z surprise edges),
    and strict certified_no_dagger status per Section 5 of movielens_certifier_spec.md.
    """
    L = int(mu_pops.shape[0])
    n = int(mu_pops.shape[1])
    assert L >= 2
    z_eff = np.maximum(np.asarray(z_bar, dtype=np.float64), float(z_floor))

    mu_bar = np.mean(mu_pops, axis=0)
    gap_plug = _D_L(mu_bar, z_eff)

    # 1. Leave-One-Population-Out Jackknife (primary unbiased estimator)
    mu_sum = np.sum(mu_pops, axis=0)
    theta_loo = np.empty(L, dtype=np.float64)
    for l in range(L):
        mu_loo = (mu_sum - mu_pops[l]) / float(L - 1)
        theta_loo[l] = _D_L(mu_loo, z_eff)
    theta_loo_mean = float(np.mean(theta_loo))
    gap_jk = float(L * gap_plug - (L - 1.0) * theta_loo_mean)
    gap_jk_se = float(math.sqrt(((L - 1.0) / float(L)) * np.sum((theta_loo - theta_loo_mean) ** 2)))

    # 2. Second-order Delta-method bias diagnostic
    ss_e = np.sum((mu_pops - mu_bar[None, :]) ** 2, axis=0)
    b_delta = float(np.sum(ss_e / (np.maximum(mu_bar, 1e-6) ** 2)) / (2.0 * float(n) * float(L) * float(L - 1)))
    gap_delta = float(gap_plug - b_delta)

    # 3. Legacy 2-panel half-split & quadratic (for side-by-side comparison with v2)
    half = L // 2
    mu_A = np.mean(mu_pops[:half], axis=0)
    mu_B = np.mean(mu_pops[half:], axis=0)
    gap_split = float(2.0 * gap_plug - 0.5 * (_D_L(mu_A, z_eff) + _D_L(mu_B, z_eff)))
    gap_quad = float(0.5 * np.mean((mu_A / z_eff - 1.0) * (mu_B / z_eff - 1.0)))

    # Diagnostics: R-hat & ESS on psi, log_q, probe32, surprise32
    rhat_psi, ess_psi = rank_split_rhat_and_ess(diag_pops[:, :, 0])
    rhat_logq, ess_logq = rank_split_rhat_and_ess(diag_pops[:, :, 1])

    def _rhat_range(c0: int, c1: int) -> Tuple[float, float, float]:
        rhs, esss = [], []
        for ci in range(c0, min(c1, diag_pops.shape[2])):
            rh, es = rank_split_rhat_and_ess(diag_pops[:, :, ci])
            if math.isfinite(rh):
                rhs.append(rh)
            if math.isfinite(es):
                esss.append(es)
        return (
            float(max(rhs)) if rhs else float("nan"),
            float(np.median(rhs)) if rhs else float("nan"),
            float(np.median(esss)) if esss else float("nan"),
        )

    max_rh_pr, med_rh_pr, med_ess_pr = _rhat_range(2, 2 + n_probe)
    max_rh_su, med_rh_su, med_ess_su = _rhat_range(2 + n_probe, 2 + n_probe + n_surprise)

    P_val = np.mean(P_val_pops, axis=0)
    P_test = np.mean(P_test_pops, axis=0)
    val_eval_full = evaluate_predictions(P_val, ds.val_y, ds.val_j, ds.polarizing_movie_mask, ds.consensus_movie_mask)
    test_eval_full = evaluate_predictions(P_test, ds.test_y, ds.test_j, ds.polarizing_movie_mask, ds.consensus_movie_mask)
    P_test_A = np.mean(P_test_pops[:half], axis=0)
    P_test_B = np.mean(P_test_pops[half:], axis=0)
    panel_A_nll = float(-np.mean(np.log(np.maximum(P_test_A[np.arange(ds.n_test), ds.test_y - 1], 1e-300))))
    panel_B_nll = float(-np.mean(np.log(np.maximum(P_test_B[np.arange(ds.n_test), ds.test_y - 1], 1e-300))))
    panel_AB_test_tv = float(np.mean(0.5 * np.sum(np.abs(P_test_A - P_test_B), axis=-1)))
    panel_AB_dl = float(_D_L(mu_A, np.maximum(mu_B, float(z_floor))))

    # Top-edge concentration summary of g_e
    d_edge = np.log(np.maximum(mu_bar, 1e-300)) - np.log(z_eff)
    g_edge = np.expm1(d_edge) - d_edge
    g_ord = np.sort(g_edge)[::-1]
    g_tot = max(float(np.sum(g_edge)), 1e-300)
    frac_01 = float(np.sum(g_ord[: max(1, int(round(0.001 * n)))]) / g_tot)
    frac_1 = float(np.sum(g_ord[: max(1, int(round(0.01 * n)))]) / g_tot)

    out: Dict[str, Any] = {
        "label": label,
        "arch": arch,
        "n_populations": L,
        "z_floor": float(z_floor),
        "gap_plug": gap_plug,
        "gap_jk": gap_jk,
        "gap_jk_se": gap_jk_se,
        "gap_delta": gap_delta,
        "bias_delta": b_delta,
        "gap_split": gap_split,
        "gap_quad": gap_quad,
        "gap_top_0p1pct_frac": frac_01,
        "gap_top_1pct_frac": frac_1,
        "rhat_psi": rhat_psi,
        "ess_psi": ess_psi,
        "rhat_logq": rhat_logq,
        "ess_logq": ess_logq,
        "max_rhat_probe32": max_rh_pr,
        "med_rhat_probe32": med_rh_pr,
        "med_ess_probe32": med_ess_pr,
        "max_rhat_surprise32": max_rh_su,
        "med_rhat_surprise32": med_rh_su,
        "med_ess_surprise32": med_ess_su,
        "psi_mean": float(np.mean(diag_pops[:, :, 0])),
        "psi_std": float(np.std(diag_pops[:, :, 0])),
        "log_q_mean": float(np.mean(diag_pops[:, :, 1])),
        "log_q_std": float(np.std(diag_pops[:, :, 1])),
        "val_nll": float(val_eval_full["nll"]),
        "test_nll": float(test_eval_full["nll"]),
        "panel_A_test_nll": panel_A_nll,
        "panel_B_test_nll": panel_B_nll,
        "panel_A_log_q": float(np.mean(diag_pops[:half, :, 1])),
        "panel_B_log_q": float(np.mean(diag_pops[half:, :, 1])),
        "panel_A_gap_plug": float(_D_L(mu_A, z_eff)),
        "panel_B_gap_plug": float(_D_L(mu_B, z_eff)),
        "panel_AB_test_tv": panel_AB_test_tv,
        "panel_AB_dl": panel_AB_dl,
        "val_eval": _clean_eval_scalars(val_eval_full),
        "test_eval": _clean_eval_scalars(test_eval_full),
        "wall_seconds": float(wall_seconds),
        "mu_hat": mu_bar,
        "mu_pops": mu_pops,
        "P_val": P_val,
        "P_test": P_test,
    }
    if extra:
        out.update(extra)

    # Strict pass/dagger criterion (Section 5.3)
    base_ok = (rhat_logq <= 1.05) and (max_rh_pr <= 1.15)
    if arch == "nrpt_v3":
        rt_ok = int(out.get("total_round_trips", 0)) >= 5
        out["certified_no_dagger"] = bool(base_ok and rt_ok)
    else:
        cross_rh = float(out.get("cross_init_rhat_logq", float("nan")))
        if math.isfinite(cross_rh):
            out["certified_no_dagger"] = bool(base_ok and (cross_rh <= 1.05))
        else:
            sd_lz = float(out.get("sd_logZ", float("inf")))
            out["certified_no_dagger"] = bool(base_ok and (sd_lz < 1.5))
    return out


# ---------------------------------------------------------------------------
# Shared Probe & Prediction Helpers
# ---------------------------------------------------------------------------


def _make_probe_and_pred_fns(ds: MovieLensDataset, prior: PriorSpec, z_bar: np.ndarray):
    tr, va, te = build_edges_for_prior(ds, prior)
    # 32 fixed held-out validation probes (strictly no test leakage in tuning/diagnostics)
    # Using deterministic subset of validation edges matching ds.rhat_probe_idx % n_val
    probe_idx = jnp.asarray(np.asarray(ds.rhat_probe_idx, dtype=np.int32) % ds.n_val, dtype=jnp.int32)
    n_pr = int(probe_idx.shape[0])
    pr_i, pr_j, pr_y = va.i_idx[probe_idx], va.j_idx[probe_idx], va.y_int[probe_idx]

    # 32 lowest-z_bar surprise training edges
    surp_idx_np = np.argsort(np.asarray(z_bar, dtype=np.float64))[: min(32, ds.n_train)].astype(np.int32)
    n_su = int(surp_idx_np.shape[0])
    su_idx = jnp.asarray(surp_idx_np, dtype=jnp.int32)
    su_i, su_j, su_y = tr.i_idx[su_idx], tr.j_idx[su_idx], tr.y_int[su_idx]

    sb, g2 = float(prior.sigma_b), float(prior.gamma2)

    def diag_one(z1: OrdinalParams, psi_u: jnp.ndarray, log_pi0: jnp.ndarray) -> jnp.ndarray:
        lq = psi_u + log_pi0
        m_pr = va.mu0 + sb * (z1.a[pr_i] + z1.b[pr_j]) + g2 * jnp.sum(z1.U[pr_i] * z1.V[pr_j], axis=-1)
        P_pr = ordinal_all_class_probs(
            m_pr, sigma0=prior.sigma0, tau1=prior.tau1, tau2=prior.tau2, tau3=prior.tau3, tau4=prior.tau4
        )
        p_pr = P_pr[jnp.arange(n_pr), pr_y - 1]

        m_su = tr.mu0 + sb * (z1.a[su_i] + z1.b[su_j]) + g2 * jnp.sum(z1.U[su_i] * z1.V[su_j], axis=-1)
        P_su = ordinal_all_class_probs(
            m_su, sigma0=prior.sigma0, tau1=prior.tau1, tau2=prior.tau2, tau3=prior.tau3, tau4=prior.tau4
        )
        p_su = P_su[jnp.arange(n_su), su_y - 1]
        return jnp.concatenate([jnp.array([psi_u, lq], dtype=jnp.float64), p_pr, p_su])

    def pred_one(z1: OrdinalParams, edges: DeviceEdges) -> jnp.ndarray:
        m = _latent_scores_zeta(z1, edges, prior)
        return ordinal_all_class_probs(
            m, sigma0=prior.sigma0, tau1=prior.tau1, tau2=prior.tau2, tau3=prior.tau3, tau4=prior.tau4
        )

    return tr, va, te, diag_one, pred_one, n_pr, n_su


def _adapt_ladder_erfc(taus_np: np.ndarray, sw_np: np.ndarray, damping: float = 0.75) -> np.ndarray:
    """Equalize local Gaussian thermodynamic barrier dLambda_k = sqrt(pi) * erfcinv(swap_k)
    across intervals, avoiding saturation when swap_k << 0.05 on coarse probe ladders.
    """
    from scipy.special import erfcinv as scipy_erfcinv

    R = len(taus_np)
    sw_c = np.clip(np.asarray(sw_np, dtype=np.float64), 1e-12, 1.0 - 1e-6)
    d_lam = np.maximum(np.sqrt(math.pi) * scipy_erfcinv(sw_c), 1e-4)
    cum = np.concatenate([[0.0], np.cumsum(d_lam)])
    tot = float(cum[-1])
    if not np.isfinite(tot) or tot <= 1e-12:
        return taus_np.copy()
    targets = np.linspace(0.0, tot, R)
    new_taus = np.interp(targets, cum, taus_np)
    out = (1.0 - damping) * taus_np + damping * new_taus
    out[0] = float(taus_np[0])
    out[-1] = 1.0
    # Guarantee strict monotonicity
    for i in range(1, R - 1):
        out[i] = max(out[i], out[i - 1] + 1e-6)
    for i in range(R - 2, 0, -1):
        out[i] = min(out[i], out[i + 1] - 1e-6)
    return out


def _adapt_omega_aligned(
    om0: BipartiteOmega,
    ref: Optional[D8Reference],
    taus_np: np.ndarray,
    m1a: np.ndarray, m2a: np.ndarray,
    m1b: np.ndarray, m2b: np.ndarray,
    m1U: np.ndarray, m2U: np.ndarray,
    m1V: np.ndarray, m2V: np.ndarray,
) -> BipartiteOmega:
    """Update per-rung omega_r for BOTH biases and O(2)-aligned factors (in standardized base coords!)."""
    va_e = np.maximum(m2a - m1a * m1a, 1e-5)
    vb_e = np.maximum(m2b - m1b * m1b, 1e-5)
    vU_e = 0.5 * np.sum(np.maximum(m2U - m1U * m1U, 1e-5), axis=-1)
    vV_e = 0.5 * np.sum(np.maximum(m2V - m1V * m1V, 1e-5), axis=-1)

    if ref is not None:
        one_m = (1.0 - taus_np)[:, None]
        vta = 1.0 / (taus_np[:, None] + one_m / (np.asarray(ref.s_a)[None, :] ** 2))
        vtb = 1.0 / (taus_np[:, None] + one_m / (np.asarray(ref.s_b)[None, :] ** 2))
        vtU = 1.0 / (taus_np[:, None] + one_m / (np.asarray(ref.s_U)[None, :] ** 2))
        vtV = 1.0 / (taus_np[:, None] + one_m / (np.asarray(ref.s_V)[None, :] ** 2))
        va_e = va_e / vta
        vb_e = vb_e / vtb
        vU_e = vU_e / vtU
        vV_e = vV_e / vtV

    o0a = np.asarray(om0.a, dtype=np.float64)
    o0b = np.asarray(om0.b, dtype=np.float64)
    o0u = np.asarray(om0.u, dtype=np.float64)
    o0v = np.asarray(om0.v, dtype=np.float64)

    oma = np.clip(np.sqrt(0.75 * va_e + 0.25 * o0a * o0a), 0.35 * o0a, 3.5 * o0a)
    omb = np.clip(np.sqrt(0.75 * vb_e + 0.25 * o0b * o0b), 0.35 * o0b, 3.5 * o0b)
    omu = np.clip(np.sqrt(0.75 * vU_e + 0.25 * o0u * o0u), 0.35 * o0u, 3.5 * o0u)
    omv = np.clip(np.sqrt(0.75 * vV_e + 0.25 * o0v * o0v), 0.35 * o0v, 3.5 * o0v)

    if taus_np[0] == 0.0:
        oma[0] = 1.0; omb[0] = 1.0; omu[0] = 1.0; omv[0] = 1.0
    return BipartiteOmega(
        a=jnp.asarray(oma, dtype=jnp.float64),
        b=jnp.asarray(omb, dtype=jnp.float64),
        u=jnp.asarray(omu, dtype=jnp.float64),
        v=jnp.asarray(omv, dtype=jnp.float64),
    )


# ---------------------------------------------------------------------------
# 9. Architecture A: Upgraded `Bipartite-NRPT-v3` + Barrier Probe
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class NRPTv3Config:
    n_ladders: int = 8
    n_rungs: int = 48
    tau_min: float = 0.0             # 0.0 = full D8 Pi_ref; >0 (e.g. 0.20) = partial-tempering fallback
    n_adapt_rounds: int = 4
    sweeps_per_adapt_round: int = 80
    n_equil_sweeps: int = 120
    n_keep: int = 600
    n_inner: int = 2                 # 2 inner sweeps per PT cycle for ballistic DEO transport!
    l_lf: int = 3
    step_jitter: float = 0.15
    isir_mode: str = "hybrid"        # K2a on <=256, K2b on >256
    isir_max_3d_cap: int = 256
    isir_n_cand: int = 32
    isir_k_chunk: int = 8
    isir_stride: int = 1             # run K2 every `isir_stride` PT steps (2 -> 1.55x faster when n_inner=1!)
    target_accept: float = 0.65
    eps_init: float = 0.70
    adapt_sigma: bool = True
    lam_over_n: float = 1.0
    z_floor: float = 1e-4
    fast_f32_grad: bool = True
    replica_chunk: int = 8
    pred_stride: int = 4
    chunk_size: int = 50
    seed: int = 0


def _deo_swap_v3(
    zeta: OrdinalParams,         # (L, R, ...)
    psi_lr: jnp.ndarray,         # (L, R)
    lpi0_lr: jnp.ndarray,        # (L, R)
    lpk_lr: jnp.ndarray,         # (L, R, 17)
    flag: jnp.ndarray,           # (L, R)
    taus: jnp.ndarray,           # (R,)
    parity: jnp.ndarray,         # int32 scalar 0 or 1
    key: jax.Array,
    ref: Optional[D8Reference],
):
    """Exact 4-term marginal DEO swap using collapsed log q_tilde_tau(zeta)."""
    L, R = psi_lr.shape
    t_l = taus[:-1][None, :]     # (1, R-1)
    t_r = taus[1:][None, :]      # (1, R-1)

    lq_l_at_l = d8_marginal_log_target(psi_lr[:, :-1], lpi0_lr[:, :-1], lpk_lr[:, :-1], t_l, ref)
    lq_r_at_r = d8_marginal_log_target(psi_lr[:, 1:],  lpi0_lr[:, 1:],  lpk_lr[:, 1:],  t_r, ref)
    lq_l_at_r = d8_marginal_log_target(psi_lr[:, :-1], lpi0_lr[:, :-1], lpk_lr[:, :-1], t_r, ref)
    lq_r_at_l = d8_marginal_log_target(psi_lr[:, 1:],  lpi0_lr[:, 1:],  lpk_lr[:, 1:],  t_l, ref)

    log_a = (lq_l_at_r + lq_r_at_l) - (lq_l_at_l + lq_r_at_r)
    ap_all = jnp.where(jnp.isfinite(log_a), jnp.minimum(1.0, jnp.exp(jnp.minimum(log_a, 0.0))), 0.0)
    u = jr.uniform(key, shape=(L, R - 1), dtype=jnp.float64)
    pair_active = ((jnp.arange(R - 1) % 2) == parity)[None, :]
    do_swap = pair_active & (u < ap_all)

    base_p = jnp.broadcast_to(jnp.arange(R, dtype=jnp.int32)[None, :], (L, R))
    f_col = jnp.zeros((L, 1), dtype=bool)
    sw_l = jnp.concatenate([do_swap, f_col], axis=1)
    sw_r = jnp.concatenate([f_col, do_swap], axis=1)
    perm = jnp.where(sw_l, base_p + 1, jnp.where(sw_r, base_p - 1, base_p))

    l_idx = jnp.arange(L, dtype=jnp.int32)[:, None]
    z_n = jax.tree_util.tree_map(lambda a: a[l_idx, perm], zeta)
    psi_n = psi_lr[l_idx, perm]
    lpi0_n = lpi0_lr[l_idx, perm]
    lpk_n = lpk_lr[l_idx, perm]
    fl_n = flag[l_idx, perm]
    return (
        z_n, psi_n, lpi0_n, lpk_n, fl_n,
        jnp.mean(jnp.where(pair_active, ap_all, 0.0), axis=0),
        jnp.broadcast_to(pair_active[0].astype(jnp.float64), (R - 1,)),
    )


def _make_nrpt_v3_mover(
    sbd,
    prior: PriorSpec,
    L_lad: int,
    R: int,
    *,
    tau_min: float,
    n_inner: int,
    l_lf: int,
    step_jitter: float,
    fast_f32_grad: bool,
    isir_mode: str,
    isir_max_3d_cap: int,
    isir_n_cand: int,
    isir_k_chunk: int,
    replica_chunk: int,
    ref: Optional[D8Reference],
):
    """Build chunked vmap+scan mover for (L_lad, R) replicas running `n_inner` fast sorted-edge composite sweeps."""
    from pro_efp.movielens.certify_v3_fast import fast_composite_v3_transition, fast_eval_psi_and_phi_u

    has_iid_r0 = (tau_min <= 0.0)
    r_start = 1 if has_iid_r0 else 0
    n_active = L_lad * (R - r_start)
    blk = math.gcd(n_active, max(1, min(n_active, int(replica_chunk))))
    n_blks = n_active // blk

    def move(zeta_lr, taus, om_r, eu_r, ev_r, key, do_isir_step=True):
        k_r0, k_act = jr.split(key, 2)

        # Rung 0 exact i.i.d. draw from Pi_ref when tau_min == 0
        if has_iid_r0:
            if ref is not None:
                z_r0 = d8_sample_ref(k_r0, ref, prefix=(L_lad,))
            else:
                z_r0 = sample_std_normal_params(k_r0, sbd.I, sbd.J, prior.rank, prefix=(L_lad,))

            def _eval_r0(z1):
                p1, _ = fast_eval_psi_and_phi_u(z1, sbd, prior)
                l0, lpk = d8_log_components(z1, ref)
                return p1, l0, lpk

            psi_r0, lpi0_r0, lpk_r0 = jax.vmap(_eval_r0)(z_r0)

        # Active rungs r = r_start..R-1 flattened across (L_lad, R - r_start)
        R_act = R - r_start
        z_act = jax.tree_util.tree_map(lambda a: a[:, r_start:].reshape((n_active,) + a.shape[2:]), zeta_lr)
        t_act = jnp.tile(taus[r_start:], (L_lad,))
        om_act = jax.tree_util.tree_map(lambda a: jnp.tile(a[r_start:], (L_lad,) + (1,) * (a.ndim - 1)), om_r)
        eu_act = jnp.tile(eu_r[r_start:], (L_lad, 1))
        ev_act = jnp.tile(ev_r[r_start:], (L_lad, 1))
        ks_act = jr.split(k_act, n_active)

        def _move_one(z1, t1, om1, eu1, ev1, k1):
            # Evaluate phi_u ONCE at start of n_inner cycle and carry through all inner sweeps + DA-iSIR!
            z_c = z1
            _, phi_c = fast_eval_psi_and_phi_u(z_c, sbd, prior)
            apu_s = jnp.zeros((sbd.I,), dtype=jnp.float64)
            apv_s = jnp.zeros((sbd.J,), dtype=jnp.float64)
            ju_last = jnp.float64(0.0)
            jv_last = jnp.float64(0.0)
            for si in range(n_inner):
                is_last = (si == n_inner - 1)
                ks = jr.fold_in(k1, si)
                if is_last:
                    if isinstance(do_isir_step, bool):
                        z_c, phi_c, psi_u, l0, lpk, apu, apv, ju, jv = fast_composite_v3_transition(
                            z_c, phi_c, sbd, prior, t1, om1, eu1, ev1, ks,
                            ref=ref, l_lf=l_lf, step_jitter=step_jitter, fast_f32_grad=fast_f32_grad,
                            do_isir=do_isir_step, isir_mode=isir_mode,
                            isir_n_cand=isir_n_cand, isir_k_chunk=isir_k_chunk, do_k3=True,
                        )
                    else:
                        z_c, phi_c, psi_u, l0, lpk, apu, apv, ju, jv = jax.lax.cond(
                            do_isir_step,
                            lambda a: fast_composite_v3_transition(
                                a[0], a[1], sbd, prior, t1, om1, eu1, ev1, ks,
                                ref=ref, l_lf=l_lf, step_jitter=step_jitter, fast_f32_grad=fast_f32_grad,
                                do_isir=True, isir_mode=isir_mode,
                                isir_n_cand=isir_n_cand, isir_k_chunk=isir_k_chunk, do_k3=True,
                            ),
                            lambda a: fast_composite_v3_transition(
                                a[0], a[1], sbd, prior, t1, om1, eu1, ev1, ks,
                                ref=ref, l_lf=l_lf, step_jitter=step_jitter, fast_f32_grad=fast_f32_grad,
                                do_isir=False, do_k3=True,
                            ),
                            (z_c, phi_c),
                        )
                    ju_last, jv_last = ju, jv
                else:
                    z_c, phi_c, psi_u, l0, lpk, apu, apv, ju, jv = fast_composite_v3_transition(
                        z_c, phi_c, sbd, prior, t1, om1, eu1, ev1, ks,
                        ref=ref, l_lf=l_lf, step_jitter=step_jitter, fast_f32_grad=fast_f32_grad,
                        do_isir=False, do_k3=True,
                    )
                apu_s = apu_s + apu
                apv_s = apv_s + apv
            return z_c, psi_u, l0, lpk, apu_s / float(n_inner), apv_s / float(n_inner), ju_last, jv_last

        z_b = jax.tree_util.tree_map(lambda a: a.reshape((n_blks, blk) + a.shape[1:]), z_act)
        t_b = t_act.reshape((n_blks, blk))
        om_b = jax.tree_util.tree_map(lambda a: a.reshape((n_blks, blk) + a.shape[1:]), om_act)
        eu_b = eu_act.reshape((n_blks, blk, sbd.I))
        ev_b = ev_act.reshape((n_blks, blk, sbd.J))
        k_b = ks_act.reshape((n_blks, blk) + ks_act.shape[1:])

        def blk_body(_, inp):
            zb, tb, omb, eub, evb, kb = inp
            return None, jax.vmap(_move_one)(zb, tb, omb, eub, evb, kb)

        _, (zn_b, psi_b, l0_b, lpk_b, apu_b, apv_b, ju_b, jv_b) = jax.lax.scan(
            blk_body, None, (z_b, t_b, om_b, eu_b, ev_b, k_b)
        )
        zn_act = jax.tree_util.tree_map(lambda a: a.reshape((L_lad, R_act) + a.shape[2:]), zn_b)
        psi_act = psi_b.reshape((L_lad, R_act))
        l0_act = l0_b.reshape((L_lad, R_act))
        lpk_act = lpk_b.reshape((L_lad, R_act, 17))
        apu_r_act = jnp.mean(apu_b.reshape((L_lad, R_act, sbd.I)), axis=0)
        apv_r_act = jnp.mean(apv_b.reshape((L_lad, R_act, sbd.J)), axis=0)
        ju_mean = jnp.mean(ju_b)
        jv_mean = jnp.mean(jv_b)

        if has_iid_r0:
            z_out = jax.tree_util.tree_map(lambda a0, aa: jnp.concatenate([a0[:, None], aa], axis=1), z_r0, zn_act)
            psi_out = jnp.concatenate([psi_r0[:, None], psi_act], axis=1)
            l0_out = jnp.concatenate([lpi0_r0[:, None], l0_act], axis=1)
            lpk_out = jnp.concatenate([lpk_r0[:, None], lpk_act], axis=1)
            apu_out = jnp.concatenate([jnp.full((1, sbd.I), 0.65, dtype=jnp.float64), apu_r_act], axis=0)
            apv_out = jnp.concatenate([jnp.full((1, sbd.J), 0.65, dtype=jnp.float64), apv_r_act], axis=0)
        else:
            z_out, psi_out, l0_out, lpk_out, apu_out, apv_out = zn_act, psi_act, l0_act, lpk_act, apu_r_act, apv_r_act

        return z_out, psi_out, l0_out, lpk_out, apu_out, apv_out, ju_mean, jv_mean

    return move


def probe_movielens_nrpt_v3_barrier(
    ds: MovieLensDataset,
    prior: PriorSpec,
    d_blend: BipartiteOmega,
    z_bar: np.ndarray,
    ref: Optional[D8Reference],
    *,
    lam_over_n: float = 1.0,
    tau_min: float = 0.0,
    n_rungs: int = 32,
    n_ladders: int = 2,
    n_adapt_rounds: int = 3,
    sweeps_per_round: int = 25,
    n_eval_sweeps: int = 40,
    n_inner: int = 2,
    isir_mode: str = "hybrid",
    fast_f32_grad: bool = True,
    replica_chunk: int = 8,
    z_floor: float = 1e-4,
    seed: int = 0,
    label: str = "NRPT-v3-Probe",
) -> Dict[str, Any]:
    """Fast ~30-60s thermodynamic barrier probe for D_8-referenced NRPT-v3."""
    from pro_efp.movielens.certify_v3_fast import build_sorted_bipartite_data

    t0 = time.perf_counter()
    tr, _, _ = build_edges_for_prior(ds, prior)
    w_e = float(lam_over_n) / np.maximum(np.asarray(z_bar, dtype=np.float64), float(z_floor))
    sbd = build_sorted_bipartite_data(tr, w_e, max_3d_deg=256)

    L_lad, R = int(n_ladders), int(n_rungs)
    I, J, D = ds.I, ds.J, prior.rank
    mover = _make_nrpt_v3_mover(
        sbd, prior, L_lad, R, tau_min=tau_min, n_inner=n_inner, l_lf=3, step_jitter=0.15,
        fast_f32_grad=fast_f32_grad, isir_mode=isir_mode, isir_max_3d_cap=256,
        isir_n_cand=32, isir_k_chunk=8, replica_chunk=replica_chunk, ref=ref,
    )

    taus_np = np.linspace(float(tau_min), 1.0, R)
    taus_j = jnp.asarray(taus_np, dtype=jnp.float64)
    om_r = omega_from_d_blend_v3(d_blend, taus_j, lam_over_n, ref=ref)

    key = jr.key(930_000 + int(seed) * 29 + R)
    key, k_init = jr.split(key)
    zeta = d8_sample_ref(k_init, ref, prefix=(L_lad, R)) if ref is not None else sample_std_normal_params(k_init, I, J, D, prefix=(L_lad, R))
    log_eu = jnp.full((R, I), math.log(0.70), dtype=jnp.float64)
    log_ev = jnp.full((R, J), math.log(0.70), dtype=jnp.float64)
    flag = jnp.broadcast_to(jnp.where(jnp.arange(R) >= R // 2, jnp.int32(1), jnp.int32(0))[None, :], (L_lad, R))

    @partial(jax.jit, static_argnames=("n_steps", "adapt_eps"))
    def run_block(z0, leu0, lev0, fl0, tj, om, off, rk, n_steps: int, adapt_eps: bool):
        def body(carry, loc_i):
            zc, leu, lev, fl = carry
            step_i = off + loc_i
            k_m, k_sw = jr.split(jr.fold_in(rk, loc_i), 2)
            zm, psi_lr, l0_lr, lpk_lr, apu, apv, ju, jv = mover(zc, tj, om, jnp.exp(leu), jnp.exp(lev), k_m, do_isir_step=True)
            parity = (step_i % 2).astype(jnp.int32)
            zn, psi_n, l0_n, lpk_n, fl_n, sw_p, sw_a = _deo_swap_v3(zm, psi_lr, l0_lr, lpk_lr, fl, tj, parity, k_sw, ref)
            rt = jnp.sum(jnp.where(fl_n[:, R - 1] == 0, jnp.int64(1), jnp.int64(0)))
            fl_n = fl_n.at[:, 0].set(jnp.int32(0)).at[:, R - 1].set(jnp.int32(1))
            if adapt_eps:
                eta = 0.12 / jnp.sqrt(1.0 + step_i.astype(jnp.float64) / 20.0)
                leu = jnp.clip(leu + eta * (apu - 0.65), math.log(1e-3), math.log(3.0))
                lev = jnp.clip(lev + eta * (apv - 0.65), math.log(1e-3), math.log(3.0))
            return (zn, leu, lev, fl_n), (sw_p, sw_a, psi_n, rt, jnp.mean(apu[R - 1]), jnp.mean(apv[R - 1]), ju, jv)

        (zf, leuf, levf, flf), (swh, swa, psih, rts, apuc, apvc, jus, jvs) = jax.lax.scan(
            body, (z0, leu0, lev0, fl0), jnp.arange(n_steps, dtype=jnp.int32)
        )
        return (
            zf, leuf, levf, flf,
            jnp.sum(swh * swa, axis=0) / jnp.maximum(jnp.sum(swa, axis=0), 1.0),
            psih, jnp.sum(rts), jnp.mean(apuc), jnp.mean(apvc), jnp.mean(jus), jnp.mean(jvs),
        )

    step_c = 0
    for rd in range(n_adapt_rounds):
        key, kr = jr.split(key)
        zeta, log_eu, log_ev, flag, sw_j, _, _, apuc, apvc, ju, jv = run_block(
            zeta, log_eu, log_ev, flag, taus_j, om_r, jnp.int32(step_c), kr, sweeps_per_round, True
        )
        jax.block_until_ready(sw_j)
        step_c += sweeps_per_round
        sw_np = np.asarray(sw_j, dtype=np.float64)
        taus_np = _adapt_ladder_erfc(taus_np, sw_np)
        taus_j = jnp.asarray(taus_np, dtype=jnp.float64)
        om_r = omega_from_d_blend_v3(d_blend, taus_j, lam_over_n, ref=ref)
        print(
            f"  [{label}] adapt {rd+1}/{n_adapt_rounds} | swap=[{sw_np.min():.3f},{sw_np.mean():.3f},{sw_np.max():.3f}] "
            f"| acc={float(apuc):.3f}/{float(apvc):.3f} | isir_jmp={float(ju):.2f}/{float(jv):.2f} | t={time.perf_counter()-t0:.1f}s",
            flush=True,
        )

    key, ke = jr.split(key)
    zeta, _, _, _, sw_e, psih, rts_e, apuc_e, apvc_e, ju_e, jv_e = run_block(
        zeta, log_eu, log_ev, flag, taus_j, om_r, jnp.int32(step_c), ke, n_eval_sweeps, False
    )
    jax.block_until_ready(sw_e)
    sw_np = np.asarray(sw_e, dtype=np.float64)
    psi_np = np.asarray(psih, dtype=np.float64)  # (n_eval, L_lad, R)

    lam_raw = float(np.sum(1.0 - sw_np))
    # Exact Syed Gaussian-approximation erfc inversion: E[swap] = erfc(sqrt(pi) * dLambda / 2)
    from scipy.special import erfcinv as scipy_erfcinv
    sw_clip = np.clip(sw_np, 1e-12, 1.0 - 1e-12)
    lam_erfc = float(np.sum((2.0 / math.sqrt(math.pi)) * scipy_erfcinv(sw_clip)))
    rec_R = int(math.ceil(max(lam_raw, lam_erfc) / 0.40)) + 1
    if rec_R % 2 == 1:
        rec_R += 1
    rec_R = max(rec_R, 16)

    # Cold lag-1 autocorrelation of psi
    cold_p = psi_np[:, 0, R - 1]
    ac1_cold = float(np.corrcoef(cold_p[:-1], cold_p[1:])[0, 1]) if len(cold_p) > 3 and np.std(cold_p) > 0 else float("nan")
    wall = time.perf_counter() - t0
    res = {
        "label": label,
        "lam_over_n": float(lam_over_n),
        "tau_min": float(tau_min),
        "n_rungs_probe": R,
        "n_inner": n_inner,
        "lambda_raw": lam_raw,
        "lambda_erfc": lam_erfc,
        "recommended_R_sw60": rec_R,
        "min_swap": float(sw_np.min()),
        "mean_swap": float(sw_np.mean()),
        "max_swap": float(sw_np.max()),
        "eval_rts": int(rts_e),
        "acc_u_cold": float(apuc_e),
        "acc_v_cold": float(apvc_e),
        "isir_jump_u": float(ju_e),
        "isir_jump_v": float(jv_e),
        "ac1_psi_cold": ac1_cold,
        "taus_adapted": taus_np.tolist(),
        "swap_rates": sw_np.tolist(),
        "wall_seconds": float(wall),
    }
    print(
        f"[{label}] DONE | Lambda_raw={lam_raw:.2f}, Lambda_erfc={lam_erfc:.2f} -> rec_R(sw=0.60)={rec_R} | "
        f"swap=[{sw_np.min():.3f},{sw_np.mean():.3f}] RTs={int(rts_e)} ac1_cold={ac1_cold:.3f} | wall={wall:.1f}s",
        flush=True,
    )
    return res


def certify_movielens_nrpt_v3(
    ds: MovieLensDataset,
    prior: PriorSpec,
    d_blend: BipartiteOmega,
    z_bar: np.ndarray,
    config: NRPTv3Config,
    ref: Optional[D8Reference] = None,
    init_bank_theta: Optional[OrdinalParams] = None,
    label: str = "NRPT-v3",
) -> Dict[str, Any]:
    """Run Architecture A: Upgraded `Bipartite-NRPT-v3` with CSR-fused K1 + K2 (i-SIR) + K3 (9D GL(2))
    and D_8-symmetrized reference Pi_ref.
    """
    from pro_efp.movielens.certify_v3_fast import build_sorted_bipartite_data, fast_eval_psi_and_phi_u

    t0 = time.perf_counter()
    tr, va, te, diag_one, pred_one, n_pr, n_su = _make_probe_and_pred_fns(ds, prior, z_bar)
    w_e = float(config.lam_over_n) / np.maximum(np.asarray(z_bar, dtype=np.float64), float(config.z_floor))
    sbd = build_sorted_bipartite_data(tr, w_e, max_3d_deg=config.isir_max_3d_cap)
    orig_from_u_np = np.asarray(sbd.orig_from_u, dtype=np.int32)

    I, J, D = ds.I, ds.J, prior.rank
    L_lad, R = int(config.n_ladders), int(config.n_rungs)
    assert L_lad >= 2 and L_lad % 2 == 0 and R >= 4 and R % 2 == 0
    assert config.n_keep % config.chunk_size == 0

    mover = _make_nrpt_v3_mover(
        sbd, prior, L_lad, R, tau_min=config.tau_min, n_inner=config.n_inner,
        l_lf=config.l_lf, step_jitter=config.step_jitter, fast_f32_grad=config.fast_f32_grad,
        isir_mode=config.isir_mode, isir_max_3d_cap=config.isir_max_3d_cap,
        isir_n_cand=config.isir_n_cand, isir_k_chunk=config.isir_k_chunk,
        replica_chunk=config.replica_chunk, ref=ref,
    )

    taus_np = np.linspace(float(config.tau_min), 1.0, R)
    taus_j = jnp.asarray(taus_np, dtype=jnp.float64)
    om_r = omega_from_d_blend_v3(d_blend, taus_j, config.lam_over_n, ref=ref)

    key = jr.key(940_000 + int(config.seed) * 43 + R * 7 + L_lad)
    key, k_init, k_jit = jr.split(key, 3)
    zeta = d8_sample_ref(k_init, ref, prefix=(L_lad, R)) if ref is not None else sample_std_normal_params(k_init, I, J, D, prefix=(L_lad, R))

    # Diverse initialization: if init_bank_theta is supplied, initialize ALL rungs of Panel B (L/2..L-1)
    # from final_bank / ordered start while Panel A (0..L/2-1) starts from hot Pi_ref -> strict Two-Start audit!
    if init_bank_theta is not None:
        half = L_lad // 2
        n_fb = int(init_bank_theta.a.shape[0])
        idx_fb = np.arange(half) % n_fb
        fb_sel = jax.tree_util.tree_map(lambda a: a[idx_fb], init_bank_theta)
        z_fb = jax.vmap(lambda th1: whiten(th1, prior))(fb_sel)
        z_fb_lr = jax.tree_util.tree_map(
            lambda a, e: a[:, None, ...] + 0.02 * e,
            z_fb,
            sample_std_normal_params(k_jit, I, J, D, prefix=(half, R)),
        )
        zeta = jax.tree_util.tree_map(lambda arr, val: arr.at[half:, :].set(val), zeta, z_fb_lr)

    log_eu = jnp.full((R, I), math.log(config.eps_init), dtype=jnp.float64)
    log_ev = jnp.full((R, J), math.log(config.eps_init), dtype=jnp.float64)
    flag = jnp.broadcast_to(jnp.where(jnp.arange(R) >= R // 2, jnp.int32(1), jnp.int32(0))[None, :], (L_lad, R))

    # Template for O(2)-aligned variance estimation during adaptation
    align_U_ref = ref.mu_U if ref is not None else None
    align_V_ref = ref.mu_V if ref is not None else None

    @partial(jax.jit, static_argnames=("n_steps", "adapt_eps"))
    def run_adapt_or_eq(z0, leu0, lev0, fl0, tj, om, off, rk, n_steps: int, adapt_eps: bool):
        z_a0 = jnp.zeros((R, I), dtype=jnp.float64)
        z_b0 = jnp.zeros((R, J), dtype=jnp.float64)
        z_U0 = jnp.zeros((R, I, D), dtype=jnp.float64)
        z_V0 = jnp.zeros((R, J, D), dtype=jnp.float64)

        def _align_uv(z_lr):
            if align_U_ref is None:
                return z_lr.U, z_lr.V
            ref_cat = jnp.concatenate([align_U_ref, align_V_ref], axis=0)

            def _al1(U1, V1):
                Q = _procrustes_o2(ref_cat, jnp.concatenate([U1, V1], axis=0))
                return U1 @ Q.T, V1 @ Q.T

            return jax.vmap(jax.vmap(_al1))(z_lr.U, z_lr.V)

        def body(carry, loc_i):
            zc, leu, lev, fl, s1a, s2a, s1b, s2b, s1U, s2U, s1V, s2V = carry
            step_i = off + loc_i
            k_m, k_sw = jr.split(jr.fold_in(rk, loc_i), 2)
            do_i_st = ((step_i % config.isir_stride) == 0) if config.isir_stride > 1 else True
            zm, psi_lr, l0_lr, lpk_lr, apu, apv, ju, jv = mover(zc, tj, om, jnp.exp(leu), jnp.exp(lev), k_m, do_isir_step=do_i_st)
            parity = (step_i % 2).astype(jnp.int32)
            zn, _, _, _, fl_n, sw_p, sw_a = _deo_swap_v3(zm, psi_lr, l0_lr, lpk_lr, fl, tj, parity, k_sw, ref)
            fl_n = fl_n.at[:, 0].set(jnp.int32(0)).at[:, R - 1].set(jnp.int32(1))
            if adapt_eps:
                eta = 0.08 / jnp.sqrt(1.0 + step_i.astype(jnp.float64) / 25.0)
                leu = jnp.clip(leu + eta * (apu - config.target_accept), math.log(1e-3), math.log(3.0))
                lev = jnp.clip(lev + eta * (apv - config.target_accept), math.log(1e-3), math.log(3.0))
            Ua, Va = _align_uv(zn)
            return (
                zn, leu, lev, fl_n,
                s1a + jnp.mean(zn.a, axis=0), s2a + jnp.mean(zn.a * zn.a, axis=0),
                s1b + jnp.mean(zn.b, axis=0), s2b + jnp.mean(zn.b * zn.b, axis=0),
                s1U + jnp.mean(Ua, axis=0), s2U + jnp.mean(Ua * Ua, axis=0),
                s1V + jnp.mean(Va, axis=0), s2V + jnp.mean(Va * Va, axis=0),
            ), (sw_p, sw_a, jnp.mean(apu[R - 1]), jnp.mean(apv[R - 1]), ju, jv)

        (zf, leuf, levf, flf, s1a, s2a, s1b, s2b, s1U, s2U, s1V, s2V), (swh, swa, apuc, apvc, jus, jvs) = jax.lax.scan(
            body, (z0, leu0, lev0, fl0, z_a0, z_a0, z_b0, z_b0, z_U0, z_U0, z_V0, z_V0), jnp.arange(n_steps, dtype=jnp.int32)
        )
        inv_s = 1.0 / float(n_steps)
        return (
            zf, leuf, levf, flf,
            jnp.sum(swh * swa, axis=0) / jnp.maximum(jnp.sum(swa, axis=0), 1.0),
            jnp.mean(apuc), jnp.mean(apvc), jnp.mean(jus), jnp.mean(jvs),
            s1a * inv_s, s2a * inv_s, s1b * inv_s, s2b * inv_s,
            s1U * inv_s, s2U * inv_s, s1V * inv_s, s2V * inv_s,
        )

    @jax.jit
    def run_keep_chunk(z0, fl0, tj, om, eu, ev, off, rk):
        phi_acc0 = jnp.zeros((L_lad, sbd.n), dtype=jnp.float64)
        pv0 = jnp.zeros((L_lad, va.n, 5), dtype=jnp.float64)
        pt0 = jnp.zeros((L_lad, te.n, 5), dtype=jnp.float64)

        def body(carry, loc_i):
            zc, fl, phi_acc, pv_acc, pt_acc, pcnt, rts, sw_n, sw_d = carry
            step_i = off + loc_i
            k_m, k_sw = jr.split(jr.fold_in(rk, loc_i), 2)
            do_i_st = ((step_i % config.isir_stride) == 0) if config.isir_stride > 1 else True
            zm, psi_lr, l0_lr, lpk_lr, apu, apv, ju, jv = mover(zc, tj, om, eu, ev, k_m, do_isir_step=do_i_st)
            parity = (step_i % 2).astype(jnp.int32)
            zn, psi_n, l0_n, _, fl_n, sw_p, sw_a = _deo_swap_v3(zm, psi_lr, l0_lr, lpk_lr, fl, tj, parity, k_sw, ref)
            rt_inc = jnp.where(fl_n[:, R - 1] == 0, jnp.int64(1), jnp.int64(0))
            fl_n = fl_n.at[:, 0].set(jnp.int32(0)).at[:, R - 1].set(jnp.int32(1))

            # Cold rung (index R - 1, tau = 1.0)
            z_cold = jax.tree_util.tree_map(lambda a: a[:, R - 1], zn)
            psi_c = psi_n[:, R - 1]
            l0_c = l0_n[:, R - 1]
            _, phi_cold_u = jax.vmap(lambda z1: fast_eval_psi_and_phi_u(z1, sbd, prior))(z_cold)
            phi_acc_n = phi_acc + phi_cold_u

            diag_c = jax.vmap(diag_one)(z_cold, psi_c, l0_c)  # (L_lad, 2 + n_pr + n_su)
            do_p = ((step_i + 1) % config.pred_stride) == 0

            def _add_p(args):
                pvc, ptc, zcc = args
                nv = jax.vmap(lambda z1: pred_one(z1, va))(zcc)
                nt = jax.vmap(lambda z1: pred_one(z1, te))(zcc)
                return pvc + nv, ptc + nt

            pv_n, pt_n = jax.lax.cond(do_p, _add_p, lambda a: (a[0], a[1]), (pv_acc, pt_acc, z_cold))
            pcnt_n = pcnt + jnp.where(do_p, jnp.int32(1), jnp.int32(0))

            return (
                zn, fl_n, phi_acc_n, pv_n, pt_n, pcnt_n, rts + rt_inc, sw_n + sw_p * sw_a, sw_d + sw_a
            ), (diag_c, jnp.mean(apu[R - 1]), jnp.mean(apv[R - 1]), ju, jv)

        (zf, flf, phi_s, pv_s, pt_s, pcnt_f, rts_f, swn_f, swd_f), (dgs, apus, apvs, jus, jvs) = jax.lax.scan(
            body,
            (
                z0, fl0, phi_acc0, pv0, pt0, jnp.int32(0),
                jnp.zeros((L_lad,), dtype=jnp.int64),
                jnp.zeros((R - 1,), dtype=jnp.float64),
                jnp.zeros((R - 1,), dtype=jnp.float64),
            ),
            jnp.arange(config.chunk_size, dtype=jnp.int32),
        )
        # dgs: (chunk_size, L_lad, D_diag) -> (L_lad, chunk_size, D_diag)
        return (
            zf, flf, phi_s, pv_s, pt_s, pcnt_f, rts_f, swn_f, swd_f,
            jnp.transpose(dgs, (1, 0, 2)), jnp.mean(apus), jnp.mean(apvs), jnp.mean(jus), jnp.mean(jvs),
        )

    print(
        f"\n=== [{label}] NRPT-v3 (L={L_lad}, R={R}, tau_min={config.tau_min:.2f}, n_inner={config.n_inner}, "
        f"lam/n={config.lam_over_n:.4f}, isir={config.isir_mode}) ===",
        flush=True,
    )

    step_c = 0
    for rd in range(config.n_adapt_rounds):
        key, kr = jr.split(key)
        (
            zeta, log_eu, log_ev, flag, sw_j, apuc, apvc, ju, jv,
            m1a, m2a, m1b, m2b, m1U, m2U, m1V, m2V,
        ) = run_adapt_or_eq(
            zeta, log_eu, log_ev, flag, taus_j, om_r, jnp.int32(step_c), kr, config.sweeps_per_adapt_round, True
        )
        jax.block_until_ready(sw_j)
        step_c += config.sweeps_per_adapt_round
        sw_np = np.asarray(sw_j, dtype=np.float64)
        if config.n_adapt_rounds == 1 or rd < config.n_adapt_rounds - 1:
            taus_np = _adapt_ladder_erfc(taus_np, sw_np)
            taus_j = jnp.asarray(taus_np, dtype=jnp.float64)
            om0 = omega_from_d_blend_v3(d_blend, taus_j, config.lam_over_n, ref=ref)
            if config.adapt_sigma:
                om_r = _adapt_omega_aligned(
                    om0, ref, taus_np,
                    np.asarray(m1a), np.asarray(m2a), np.asarray(m1b), np.asarray(m2b),
                    np.asarray(m1U), np.asarray(m2U), np.asarray(m1V), np.asarray(m2V),
                )
            else:
                om_r = om0
        print(
            f"  [{label}] adapt {rd+1}/{config.n_adapt_rounds} | swap=[{sw_np.min():.3f},{sw_np.mean():.3f},{sw_np.max():.3f}] "
            f"| acc={float(apuc):.3f}/{float(apvc):.3f} | isir_jmp={float(ju):.2f}/{float(jv):.2f} | t={time.perf_counter()-t0:.1f}s",
            flush=True,
        )

    t_adapt = time.perf_counter() - t0
    # Strictly freeze everything before equilibration & collection!
    eu_f, ev_f = jnp.exp(log_eu), jnp.exp(log_ev)
    key, k_eq = jr.split(key)
    zeta, _, _, flag, sw_eq, apuc_eq, apvc_eq, ju_eq, jv_eq, *_ = run_adapt_or_eq(
        zeta, log_eu, log_ev, flag, taus_j, om_r, jnp.int32(step_c), k_eq, config.n_equil_sweeps, False
    )
    jax.block_until_ready(sw_eq)
    step_c += config.n_equil_sweeps
    print(
        f"  [{label}] equil ({config.n_equil_sweeps}) | swap=[{float(jnp.min(sw_eq)):.3f},{float(jnp.mean(sw_eq)):.3f}] "
        f"| acc={float(apuc_eq):.3f}/{float(apvc_eq):.3f} | t={time.perf_counter()-t0:.1f}s",
        flush=True,
    )

    # Frozen production sampling
    phi_acc_np = np.zeros((L_lad, sbd.n), dtype=np.float64)
    pv_acc_np = np.zeros((L_lad, va.n, 5), dtype=np.float64)
    pt_acc_np = np.zeros((L_lad, te.n, 5), dtype=np.float64)
    pcnt_tot = 0
    rts_tot = np.zeros((L_lad,), dtype=np.int64)
    swn_tot = np.zeros((R - 1,), dtype=np.float64)
    swd_tot = np.zeros((R - 1,), dtype=np.float64)
    diag_chunks: List[np.ndarray] = []
    apu_list, apv_list, ju_list, jv_list = [], [], [], []

    n_chunks = config.n_keep // config.chunk_size
    for ci in range(n_chunks):
        key, kc = jr.split(key)
        zeta, flag, phi_c, pv_c, pt_c, pcnt_c, rts_c, swn_c, swd_c, dg_c, apu_c, apv_c, ju_c, jv_c = run_keep_chunk(
            zeta, flag, taus_j, om_r, eu_f, ev_f, jnp.int32(step_c + ci * config.chunk_size), kc
        )
        jax.block_until_ready(apu_c)
        phi_acc_np += np.asarray(phi_c, dtype=np.float64)
        pv_acc_np += np.asarray(pv_c, dtype=np.float64)
        pt_acc_np += np.asarray(pt_c, dtype=np.float64)
        pcnt_tot += int(pcnt_c)
        rts_tot += np.asarray(rts_c, dtype=np.int64)
        swn_tot += np.asarray(swn_c, dtype=np.float64)
        swd_tot += np.asarray(swd_c, dtype=np.float64)
        diag_chunks.append(np.asarray(dg_c, dtype=np.float64))
        apu_list.append(float(apu_c)); apv_list.append(float(apv_c))
        ju_list.append(float(ju_c)); jv_list.append(float(jv_c))
        if (ci + 1) % max(1, n_chunks // 4) == 0 or (ci + 1) == n_chunks:
            sw_cur = swn_tot / np.maximum(swd_tot, 1.0)
            print(
                f"  [{label}] keep {(ci+1)*config.chunk_size:4d}/{config.n_keep} | sw=[{sw_cur.min():.3f},{sw_cur.mean():.3f}] "
                f"| RTs={int(rts_tot.sum())} ({rts_tot.tolist()}) | acc={apu_list[-1]:.3f}/{apv_list[-1]:.3f} "
                f"| t={time.perf_counter()-t0:.1f}s",
                flush=True,
            )

    wall = time.perf_counter() - t0
    mu_pops = (phi_acc_np / float(config.n_keep))[:, orig_from_u_np]
    pv_pops = pv_acc_np / float(max(pcnt_tot, 1))
    pt_pops = pt_acc_np / float(max(pcnt_tot, 1))
    diag_pops = np.concatenate(diag_chunks, axis=1)  # (L_lad, n_keep, 2+n_pr+n_su)
    sw_final = swn_tot / np.maximum(swd_tot, 1.0)

    extra = {
        "lam_over_n": float(config.lam_over_n),
        "n_rungs": R,
        "tau_min": float(config.tau_min),
        "n_inner": int(config.n_inner),
        "n_keep": int(config.n_keep),
        "total_cold_draws": int(L_lad * config.n_keep),
        "taus": taus_np.tolist(),
        "min_swap_rate": float(sw_final.min()),
        "mean_swap_rate": float(sw_final.mean()),
        "round_trips_per_ladder": [int(x) for x in rts_tot],
        "total_round_trips": int(rts_tot.sum()),
        "acc_u_cold": float(np.mean(apu_list)),
        "acc_v_cold": float(np.mean(apv_list)),
        "isir_jump_u": float(np.mean(ju_list)),
        "isir_jump_v": float(np.mean(jv_list)),
        "adapt_seconds": float(t_adapt),
        "diverse_init_bank": bool(init_bank_theta is not None),
    }
    res = summarize_certification_v3(
        ds, z_bar, config.z_floor, mu_pops, pv_pops, pt_pops, diag_pops,
        n_probe=n_pr, n_surprise=n_su, arch="nrpt_v3", label=label, wall_seconds=wall, extra=extra,
    )
    print(
        f"[{label}] DONE | cert_no_dag={res['certified_no_dagger']} | Rhat_lq={res['rhat_logq']:.4f} (ESS={res['ess_logq']:.0f}) "
        f"maxR32={res['max_rhat_probe32']:.4f} maxSurp32={res['max_rhat_surprise32']:.4f} RTs={res['total_round_trips']} | "
        f"G_plug={res['gap_plug']:.3e} G_JK={res['gap_jk']:.3e}±{res['gap_jk_se']:.2e} G_del={res['gap_delta']:.3e} | "
        f"testNLL={res['test_nll']:.5f} | wall={wall:.1f}s",
        flush=True,
    )
    return res


# ---------------------------------------------------------------------------
# 10. Architecture B: `Waste-Free SMC` (`certify_movielens_smc`)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SMCv3Config:
    n_populations: int = 8           # L independent SMC populations (pop 0 learns schedule; 1..L-1 strictly non-adaptive)
    n_particles: int = 128           # M particles per population
    ess_target: float = 0.70         # adaptive bisection target ESS / M (on pop 0)
    k_rejuv: int = 3                 # default uniform sweeps/stage when k_rejuv_lo/mid/hi are None
    k_rejuv_lo: Optional[int] = None # optional tau-concentrated sweeps for tau < tau_mid
    k_rejuv_mid: Optional[int] = None # optional tau-concentrated sweeps for tau_mid <= tau < tau_hi
    k_rejuv_hi: Optional[int] = None # optional tau-concentrated sweeps for tau_hi <= tau < tau_top
    k_rejuv_top: Optional[int] = None # optional tau-concentrated sweeps for tau >= tau_top (defaults to k_rejuv_hi)
    tau_mid: float = 0.45
    tau_hi: float = 0.60
    tau_top: float = 0.92
    do_k4: bool = True               # Kernel K4: exact joint-amplitude scaling around conditional base means
    k4_sig: float = 0.006
    do_k5: bool = True               # Kernel K5: exact per-node D_16 circular orbit Gibbs (tunnels heavy hubs!)
    k5_stride: int = 2               # apply K5 (+ K4) every k5_stride sweeps (and on last sweep of each stage)
    isir_stride: int = 4             # apply K2 (DA i-SIR) every isir_stride sweeps (and on last sweep of each stage)
    run_sandwich: bool = True        # run exact Bidirectional Reverse SMC sandwich along frozen schedule
    freeze_schedule_after_pop0: bool = True  # freeze (taus, step sizes) after pop 0 -> ZERO adaptive bias on pops 1..L-1!
    waste_free: bool = True          # True Waste-Free SMC (Dau & Chopin 2022): keep ALL R*P trajectory states!
    wf_init_mult: int = 8            # initial tau=0 i.i.d. pool size = wf_init_mult * n_particles when waste_free=True
    n_adapt_cold: int = 20           # brief frozen-target step-size settle at tau=1 on pop 0 before equil
    n_equil_cold: int = 100          # strictly frozen cold equilibration sweeps
    n_keep_cold: int = 200           # strictly frozen cold collection sweeps
    cold_thin: int = 2               # collect every 2nd sweep -> (n_keep_cold/cold_thin) * M draws/population
    pred_stride: int = 10            # val/test predictions every 10 cold sweeps
    l_lf: int = 5
    step_jitter: float = 0.15
    isir_mode: str = "hybrid"
    isir_max_3d_cap: int = 256
    isir_n_cand: int = 32
    isir_k_chunk: int = 8
    target_accept: float = 0.65
    eps_init: float = 0.70
    lam_over_n: float = 1.0
    z_floor: float = 1e-4
    fast_f32_grad: bool = True
    particle_chunk: int = 8
    max_stages: int = 1000
    n_save_draws: int = 0            # if >0, save >=n_save_draws thinned unwhitened cold draws across pops
    seed: int = 0


def _logsumexp_np(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64)
    xm = float(np.max(x))
    return xm + math.log(max(float(np.sum(np.exp(x - xm))), 1e-300))


def _systematic_resample_k_np(weights: np.ndarray, k_out: int, rng: np.random.Generator) -> np.ndarray:
    """Systematic resampling drawing `k_out` ancestors from `len(weights)` weighted particles (Dau & Chopin 2022)."""
    cdf = np.cumsum(weights)
    cdf[-1] = 1.0
    positions = (rng.uniform(0.0, 1.0) + np.arange(k_out, dtype=np.float64)) / float(k_out)
    return np.clip(np.searchsorted(cdf, positions), 0, len(weights) - 1).astype(np.int32)


def _systematic_resample_np(weights: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    return _systematic_resample_k_np(weights, len(weights), rng)


def _eval_fixed_tau_step(
    psi_np: np.ndarray,
    l0_np: np.ndarray,
    lpk_np: np.ndarray,
    tau_cur: float,
    tau_next: float,
    ref: Optional[D8Reference],
) -> Tuple[np.ndarray, float, float]:
    """Exact non-adaptive SMC reweighting from tau_cur -> tau_next (works forward AND reverse!).
    Returns: (norm_weights (M,), ess_ratio, log_Z_increment).
    """
    M = len(psi_np)
    alpha_log = np.asarray(_d8_alpha_log(ref.eps_def), dtype=np.float64) if ref is not None else None

    def _lq(t: float) -> np.ndarray:
        if ref is None:
            return t * psi_np + l0_np
        x = alpha_log[None, :] + (1.0 - t) * lpk_np
        xm = np.max(x, axis=1, keepdims=True)
        return t * (psi_np + l0_np) + (xm[:, 0] + np.log(np.sum(np.exp(x - xm), axis=1)))

    lw = _lq(tau_next) - _lq(tau_cur)
    lw_max = float(np.max(lw))
    w_un = np.exp(lw - lw_max)
    s1 = float(np.sum(w_un))
    s2 = float(np.sum(w_un * w_un))
    ess_ratio = (s1 * s1 / max(s2, 1e-300)) / float(M)
    log_z_inc = lw_max + math.log(max(s1, 1e-300)) - math.log(float(M))
    return w_un / max(s1, 1e-300), ess_ratio, log_z_inc


def _bisect_next_tau(
    psi_np: np.ndarray,
    lpi0_np: np.ndarray,
    lpk_np: np.ndarray,
    tau_cur: float,
    ess_target: float,
    ref: Optional[D8Reference],
) -> Tuple[float, np.ndarray, float, float]:
    """Solve by bisection for tau_next in (tau_cur, 1.0] achieving ESS(tau_next) = ess_target * M.
    Returns: (tau_next, norm_weights (M,), ess_ratio, log_Z_increment).
    """
    M = len(psi_np)
    alpha_log = np.asarray(_d8_alpha_log(ref.eps_def), dtype=np.float64) if ref is not None else None

    def _log_q_vec(tau_val: float) -> np.ndarray:
        if ref is None:
            return tau_val * psi_np + lpi0_np
        x = alpha_log[None, :] + (1.0 - tau_val) * lpk_np  # (M, 17)
        xm = np.max(x, axis=1, keepdims=True)
        lref = (xm[:, 0] + np.log(np.sum(np.exp(x - xm), axis=1)))
        return tau_val * (psi_np + lpi0_np) + lref

    lq_cur = _log_q_vec(tau_cur)

    def _eval_tau(t_try: float) -> Tuple[np.ndarray, float, float]:
        lw = _log_q_vec(t_try) - lq_cur
        lw_max = float(np.max(lw))
        w_un = np.exp(lw - lw_max)
        s1 = float(np.sum(w_un))
        s2 = float(np.sum(w_un * w_un))
        ess_ratio = (s1 * s1 / max(s2, 1e-300)) / float(M)
        log_z_inc = lw_max + math.log(max(s1, 1e-300)) - math.log(float(M))
        return w_un / max(s1, 1e-300), ess_ratio, log_z_inc

    w1, ess1, lzi1 = _eval_tau(1.0)
    if ess1 >= ess_target:
        return 1.0, w1, ess1, lzi1

    lo, hi = float(tau_cur), 1.0
    for _ in range(44):
        mid = 0.5 * (lo + hi)
        _, ess_m, _ = _eval_tau(mid)
        if ess_m >= ess_target:
            lo = mid
        else:
            hi = mid
    # Take `lo` (or tiny step forward if lo == tau_cur) so ESS >= ess_target
    tau_next = max(lo, min(1.0, tau_cur + 1e-6))
    wn, ess_n, lzi_n = _eval_tau(tau_next)
    return tau_next, wn, ess_n, lzi_n


def certify_movielens_smc(
    ds: MovieLensDataset,
    prior: PriorSpec,
    d_blend: BipartiteOmega,
    z_bar: np.ndarray,
    config: SMCv3Config,
    ref: Optional[D8Reference] = None,
    init_bank_theta: Optional[OrdinalParams] = None,
    label: str = "SMC-v3",
) -> Dict[str, Any]:
    """Run Architecture B: Waste-Free SMC (`L` independent populations of `M` particles)
    with exact adaptive ESS tempering, unbiased log Z_hat cross-check, 100% cold stationary collection,
    and optional diverse-init final-bank mixing audit!
    """
    from pro_efp.movielens.certify_v3_fast import (
        build_sorted_bipartite_data,
        fast_composite_v3_transition,
        fast_eval_psi_and_phi_u,
    )

    t0 = time.perf_counter()
    tr, va, te, diag_one, pred_one, n_pr, n_su = _make_probe_and_pred_fns(ds, prior, z_bar)
    w_e = float(config.lam_over_n) / np.maximum(np.asarray(z_bar, dtype=np.float64), float(config.z_floor))
    sbd = build_sorted_bipartite_data(tr, w_e, max_3d_deg=config.isir_max_3d_cap)
    orig_from_u_np = np.asarray(sbd.orig_from_u, dtype=np.int32)

    I, J, D = ds.I, ds.J, prior.rank
    L_pop = int(config.n_populations)
    M = int(config.n_particles)
    assert L_pop >= 2 and M >= 8
    blk = math.gcd(M, max(1, min(M, int(config.particle_chunk))))
    n_blks = M // blk

    def _eval_pop_stats(zeta_m):
        zb = jax.tree_util.tree_map(lambda a: a.reshape((n_blks, blk) + a.shape[1:]), zeta_m)

        def _one(z1):
            p1, phi_u = fast_eval_psi_and_phi_u(z1, sbd, prior)
            l0, lpk = d8_log_components(z1, ref)
            return p1, phi_u, l0, lpk

        _, (ps, phis, l0s, lpks) = jax.lax.scan(lambda _, x: (None, jax.vmap(_one)(x)), None, zb)
        return ps.reshape((M,)), phis.reshape((M, sbd.n)), l0s.reshape((M,)), lpks.reshape((M, 17))

    @jax.jit
    def eval_pop_jit(zeta_m):
        return _eval_pop_stats(zeta_m)

    @partial(jax.jit, static_argnames=("do_isir", "do_k5", "do_k4"))
    def sweep_pop_jit(zeta_m, phi_m, tau, om, leu, lev, adapt_lr, key, do_isir: bool, do_k5: bool, do_k4: bool):
        eu, ev = jnp.exp(leu), jnp.exp(lev)
        ks = jr.split(key, M)
        zb = jax.tree_util.tree_map(lambda a: a.reshape((n_blks, blk) + a.shape[1:]), zeta_m)
        pb = phi_m.reshape((n_blks, blk, sbd.n))
        kb = ks.reshape((n_blks, blk) + ks.shape[1:])

        def _one(z1, p1, k1):
            return fast_composite_v3_transition(
                z1, p1, sbd, prior, tau, om, eu, ev, k1,
                ref=ref, l_lf=config.l_lf, step_jitter=config.step_jitter,
                fast_f32_grad=config.fast_f32_grad, do_isir=do_isir,
                isir_mode=config.isir_mode,
                isir_n_cand=config.isir_n_cand, isir_k_chunk=config.isir_k_chunk,
                do_k3=True, do_k4=do_k4, k4_sig=config.k4_sig, do_k5=do_k5,
            )

        def blk_body(_, inp):
            bb, ppb, kk = inp
            zn, pn, psi_u, l0, lpk, apu, apv, ju, jv = jax.vmap(_one)(bb, ppb, kk)
            return None, (zn, pn, psi_u, l0, lpk, jnp.mean(apu, axis=0), jnp.mean(apv, axis=0), jnp.mean(ju), jnp.mean(jv))

        _, (zn_b, pn_b, psi_b, l0_b, lpk_b, apu_b, apv_b, ju_b, jv_b) = jax.lax.scan(blk_body, None, (zb, pb, kb))
        zn = jax.tree_util.tree_map(lambda a: a.reshape((M,) + a.shape[2:]), zn_b)
        pn = pn_b.reshape((M, sbd.n))
        psi_m = psi_b.reshape((M,))
        l0_m = l0_b.reshape((M,))
        lpk_m = lpk_b.reshape((M, 17))
        phi_mean = jnp.mean(pn, axis=0)
        apu_m = jnp.mean(apu_b, axis=0)  # (I,)
        apv_m = jnp.mean(apv_b, axis=0)  # (J,)
        leu_n = jnp.where(
            adapt_lr > 0.0,
            jnp.clip(leu + adapt_lr * (apu_m - config.target_accept), math.log(1e-3), math.log(3.0)),
            leu,
        )
        lev_n = jnp.where(
            adapt_lr > 0.0,
            jnp.clip(lev + adapt_lr * (apv_m - config.target_accept), math.log(1e-3), math.log(3.0)),
            lev,
        )
        return zn, pn, psi_m, phi_mean, l0_m, lpk_m, leu_n, lev_n, jnp.mean(apu_m), jnp.mean(apv_m), jnp.mean(ju_b), jnp.mean(jv_b)

    def _k_for_tau(tau_next: float) -> int:
        if config.k_rejuv_lo is None and config.k_rejuv_mid is None and config.k_rejuv_hi is None:
            return int(config.k_rejuv)
        k_lo = int(config.k_rejuv_lo if config.k_rejuv_lo is not None else config.k_rejuv)
        k_mid = int(config.k_rejuv_mid if config.k_rejuv_mid is not None else k_lo)
        k_hi = int(config.k_rejuv_hi if config.k_rejuv_hi is not None else k_mid)
        k_top = int(config.k_rejuv_top if config.k_rejuv_top is not None else k_hi)
        if tau_next < config.tau_mid:
            return k_lo
        if tau_next < config.tau_hi:
            return k_mid
        if tau_next < config.tau_top:
            return k_hi
        return k_top

    def _sweep_flags(idx: int, total: int, is_stage: bool) -> Tuple[bool, bool, bool]:
        is_last = is_stage and (idx == total - 1)
        do_k5 = bool(config.do_k5) and (is_last or ((idx + 1) % max(1, int(config.k5_stride)) == 0))
        do_k4 = bool(config.do_k4) and (is_last or ((idx + 1) % max(1, int(config.k5_stride)) == 0))
        do_isir = is_last or ((idx + 1) % max(1, int(config.isir_stride)) == 0)
        return do_isir, do_k5, do_k4

    @jax.jit
    def eval_pop_diag_jit(zeta_m, psi_m, l0_m):
        zb = jax.tree_util.tree_map(lambda a: a.reshape((n_blks, blk) + a.shape[1:]), zeta_m)
        pb = psi_m.reshape((n_blks, blk))
        lb = l0_m.reshape((n_blks, blk))
        _, db = jax.lax.scan(lambda _, x: (None, jax.vmap(diag_one)(x[0], x[1], x[2])), None, (zb, pb, lb))
        # Population mean of diagnostics (plus keep individual particle log_q/psi mean!)
        d_all = db.reshape((M, -1))
        return jnp.mean(d_all, axis=0), d_all[:, 1]  # mean_diag (D_diag,), per_particle_logq (M,)

    @jax.jit
    def eval_pop_pred_jit(zeta_m):
        zb = jax.tree_util.tree_map(lambda a: a.reshape((n_blks, blk) + a.shape[1:]), zeta_m)
        _, (pvb, ptb) = jax.lax.scan(
            lambda _, x: (None, (jnp.sum(jax.vmap(lambda z1: pred_one(z1, va))(x), axis=0),
                                 jnp.sum(jax.vmap(lambda z1: pred_one(z1, te))(x), axis=0))),
            None, zb,
        )
        return jnp.sum(pvb, axis=0) / float(M), jnp.sum(ptb, axis=0) / float(M)

    k_desc = (
        f"({config.k_rejuv_lo},{config.k_rejuv_mid},{config.k_rejuv_hi},{config.k_rejuv_top or config.k_rejuv_hi})"
        if (config.k_rejuv_lo is not None or config.k_rejuv_mid is not None or config.k_rejuv_hi is not None)
        else f"{config.k_rejuv}"
    )
    print(
        f"\n=== [{label}] Exact Bidirectional SMCv3 (L={L_pop}, R={M}, WF={config.waste_free}, ess={config.ess_target:.2f}, k={k_desc}, "
        f"l_lf={config.l_lf}, K4={config.do_k4}, K5={config.do_k5}, freeze_sched={config.freeze_schedule_after_pop0}, "
        f"cold={config.n_equil_cold}+{config.n_keep_cold}, lam/n={config.lam_over_n:.4f}) ===",
        flush=True,
    )

    n_keep_snaps = config.n_keep_cold // config.cold_thin
    mu_pops = np.zeros((L_pop, ds.n_train), dtype=np.float64)
    pv_pops = np.zeros((L_pop, va.n, 5), dtype=np.float64)
    pt_pops = np.zeros((L_pop, te.n, 5), dtype=np.float64)
    diag_pops = np.zeros((L_pop, n_keep_snaps, 2 + n_pr + n_su), dtype=np.float64)
    logZ_pops = np.zeros((L_pop,), dtype=np.float64)
    stages_pops: List[int] = []
    min_ess_pops: List[float] = []
    acc_u_all, acc_v_all, ju_all, jv_all = [], [], [], []
    last_cold_om = None
    last_cold_leu = None
    last_cold_lev = None

    # Recorded frozen schedule from pop 0 (used by pops 1..L-1 when freeze_schedule_after_pop0=True, and by Reverse SMC)
    taus_0: List[float] = []
    k_hist_0: List[int] = []
    leu_hist_0: List[jnp.ndarray] = []
    lev_hist_0: List[jnp.ndarray] = []
    om_hist_0: List[BipartiteOmega] = []
    fwd_inc_0: List[float] = []
    fwd_psi_0: List[float] = []
    fwd_inc_na: List[List[float]] = []
    fwd_psi_na: List[List[float]] = []
    leu_cold_0: Optional[jnp.ndarray] = None
    lev_cold_0: Optional[jnp.ndarray] = None
    rev_start_pool = None
    rev_source_pop = -1

    alr_zero = jnp.float64(0.0)
    alr_adapt = jnp.float64(0.15)
    om1 = jax.tree_util.tree_map(
        lambda x: x[0], omega_from_d_blend_v3(d_blend, jnp.array([1.0], dtype=jnp.float64), config.lam_over_n, ref=ref)
    )
    tau1 = jnp.float64(1.0)

    def _init_pool(k_init):
        n_chunks = max(1, int(config.wf_init_mult)) if config.waste_free else 1
        z_list, ps_l, l0_l, lpk_l = [], [], [], []
        phi_last = None
        for ci in range(n_chunks):
            k_init, kc = jr.split(k_init)
            zm = d8_sample_ref(kc, ref, prefix=(M,)) if ref is not None else sample_std_normal_params(kc, I, J, D, prefix=(M,))
            ps, ph, l0, lpk = eval_pop_jit(zm)
            z_list.append(zm)
            ps_l.append(np.asarray(ps, dtype=np.float64))
            l0_l.append(np.asarray(l0, dtype=np.float64))
            lpk_l.append(np.asarray(lpk, dtype=np.float64))
            phi_last = ph
        if n_chunks > 1:
            phi_last = None
        return z_list, np.concatenate(ps_l, axis=0), np.concatenate(l0_l, axis=0), np.concatenate(lpk_l, axis=0), phi_last

    def _resample_from_pool(z_list, phi_last, w_norm, rng_np):
        anc = _systematic_resample_k_np(w_norm, M, rng_np)
        anc_j = jnp.asarray(anc, dtype=jnp.int32)
        if len(z_list) == 1 and phi_last is not None:
            zm = jax.tree_util.tree_map(lambda a: a[anc_j], z_list[0])
            return zm, phi_last[anc_j]
        z_all = jax.tree_util.tree_map(lambda *xs: jnp.concatenate(xs, axis=0), *z_list)
        zm = jax.tree_util.tree_map(lambda a: a[anc_j], z_all)
        _, ph, _, _ = eval_pop_jit(zm)
        return zm, ph

    def _run_stage_sweeps(zm, ph, tau_j, om_t, leu_in, lev_in, k_s, key_in, adapt_first: bool):
        z_list, ps_l, l0_l, lpk_l = [], [], [], []
        leu_c, lev_c = leu_in, lev_in
        psi_m = l0_m = lpk_m = None
        for rk_i in range(k_s):
            key_in, ks = jr.split(key_in)
            do_i, do_5, do_4 = _sweep_flags(rk_i, k_s, is_stage=True)
            alr = alr_adapt if (adapt_first and rk_i == 0) else alr_zero
            zm, ph, psi_m, _, l0_m, lpk_m, leu_c, lev_c, *_ = sweep_pop_jit(
                zm, ph, tau_j, om_t, leu_c, lev_c, alr, ks, do_i, do_5, do_4
            )
            if config.waste_free or rk_i == k_s - 1:
                z_list.append(zm)
                ps_l.append(np.asarray(psi_m, dtype=np.float64))
                l0_l.append(np.asarray(l0_m, dtype=np.float64))
                lpk_l.append(np.asarray(lpk_m, dtype=np.float64))
        psi_pool = np.concatenate(ps_l, axis=0)
        l0_pool = np.concatenate(l0_l, axis=0)
        lpk_pool = np.concatenate(lpk_l, axis=0)
        phi_keep = None if len(z_list) > 1 else ph
        return z_list, psi_pool, l0_pool, lpk_pool, zm, ph, phi_keep, leu_c, lev_c, key_in

    saved_a: List[np.ndarray] = []
    saved_b: List[np.ndarray] = []
    saved_U: List[np.ndarray] = []
    saved_V: List[np.ndarray] = []
    n_save_tot = max(0, int(config.n_save_draws))
    snaps_per_pop_save = max(1, math.ceil(n_save_tot / max(1, L_pop * M))) if n_save_tot > 0 else 0
    draw_keep_indices = (
        set(np.linspace(0, config.n_keep_cold - 1, min(snaps_per_pop_save, config.n_keep_cold), dtype=int).tolist())
        if n_save_tot > 0 else set()
    )

    for pop_l in range(L_pop):
        t_pop = time.perf_counter()
        rng_np = np.random.default_rng(970_000 + int(config.seed) * 1009 + pop_l * 37)
        key = jr.key(980_000 + int(config.seed) * 1009 + pop_l * 37)
        key, k_init = jr.split(key)

        z_pool, psi_pool, l0_pool, lpk_pool, phi_last = _init_pool(k_init)
        zeta_m, phi_m = z_pool[0], phi_last

        use_frozen = bool(config.freeze_schedule_after_pop0 and pop_l >= 1)
        logZ_l = 0.0
        min_ess = 1.0
        n_stages = 0

        if not use_frozen:
            tau_cur = 0.0
            leu = jnp.full((I,), math.log(config.eps_init), dtype=jnp.float64)
            lev = jnp.full((J,), math.log(config.eps_init), dtype=jnp.float64)
            if pop_l == 0:
                taus_0 = [0.0]
                k_hist_0, leu_hist_0, lev_hist_0, om_hist_0, fwd_inc_0, fwd_psi_0 = [], [], [], [], [], []
            while tau_cur < 1.0 - 1e-12 and n_stages < config.max_stages:
                tau_next, w_norm, ess_r, lzi = _bisect_next_tau(
                    psi_pool, l0_pool, lpk_pool, tau_cur, config.ess_target, ref,
                )
                logZ_l += lzi
                min_ess = min(min_ess, ess_r)
                n_stages += 1

                zeta_m, phi_m = _resample_from_pool(z_pool, phi_last, w_norm, rng_np)
                tau_j = jnp.float64(tau_next)
                om_t = jax.tree_util.tree_map(
                    lambda x: x[0], omega_from_d_blend_v3(d_blend, jnp.array([tau_next], dtype=jnp.float64), config.lam_over_n, ref=ref)
                )
                k_s = _k_for_tau(tau_next)
                z_pool, psi_pool, l0_pool, lpk_pool, zeta_m, phi_m, phi_last, leu, lev, key = _run_stage_sweeps(
                    zeta_m, phi_m, tau_j, om_t, leu, lev, k_s, key, adapt_first=True
                )
                if pop_l == 0:
                    taus_0.append(float(tau_next))
                    k_hist_0.append(k_s)
                    leu_hist_0.append(leu)
                    lev_hist_0.append(lev)
                    om_hist_0.append(om_t)
                    fwd_inc_0.append(float(lzi))
                    fwd_psi_0.append(float(np.mean(psi_pool)))
                tau_cur = tau_next
            if tau_cur < 1.0 - 1e-9:
                raise RuntimeError(
                    f"[{label}] SMC hit max_stages={config.max_stages} at tau={tau_cur:.6f} < 1.0! Increase max_stages."
                )
            # Brief step-size settle at tau=1.0 on adaptive pop
            for ai in range(config.n_adapt_cold):
                key, ks = jr.split(key)
                do_i, do_5, do_4 = _sweep_flags(ai, config.n_adapt_cold, is_stage=False)
                zeta_m, phi_m, psi_m, _, l0_m, lpk_m, leu, lev, *_ = sweep_pop_jit(
                    zeta_m, phi_m, tau1, om1, leu, lev, alr_adapt, ks, do_i, do_5, do_4
                )
            if pop_l == 0:
                leu_cold_0, lev_cold_0 = leu, lev
        else:
            # Strictly non-adaptive Forward SMC along pop 0's frozen (taus_0, k_hist_0, leu_hist_0, lev_hist_0)!
            S_0 = len(taus_0) - 1
            n_stages = S_0
            inc_l: List[float] = []
            psi_l: List[float] = []
            for s in range(S_0):
                t_c, t_n = taus_0[s], taus_0[s + 1]
                w_norm, ess_r, lzi = _eval_fixed_tau_step(
                    psi_pool, l0_pool, lpk_pool, t_c, t_n, ref,
                )
                logZ_l += lzi
                min_ess = min(min_ess, ess_r)
                inc_l.append(float(lzi))

                zeta_m, phi_m = _resample_from_pool(z_pool, phi_last, w_norm, rng_np)
                tau_j = jnp.float64(t_n)
                om_t = om_hist_0[s]
                leu_s, lev_s = leu_hist_0[s], lev_hist_0[s]
                k_s = k_hist_0[s]
                z_pool, psi_pool, l0_pool, lpk_pool, zeta_m, phi_m, phi_last, _, _, key = _run_stage_sweeps(
                    zeta_m, phi_m, tau_j, om_t, leu_s, lev_s, k_s, key, adapt_first=False
                )
                psi_l.append(float(np.mean(psi_pool)))
            fwd_inc_na.append(inc_l)
            fwd_psi_na.append(psi_l)
            assert leu_cold_0 is not None and lev_cold_0 is not None
            leu, lev = leu_cold_0, lev_cold_0

        t_temp = time.perf_counter() - t_pop
        last_cold_om, last_cold_leu, last_cold_lev = om1, leu, lev

        # STRICTLY FROZEN cold equilibration + collection at tau = 1.0
        for ei in range(config.n_equil_cold):
            key, ks = jr.split(key)
            do_i, do_5, do_4 = _sweep_flags(ei, config.n_equil_cold, is_stage=False)
            zeta_m, phi_m, psi_m, _, l0_m, lpk_m, _, _, *_ = sweep_pop_jit(
                zeta_m, phi_m, tau1, om1, leu, lev, alr_zero, ks, do_i, do_5, do_4
            )

        phi_acc_l = np.zeros((sbd.n,), dtype=np.float64)
        pv_acc_l = np.zeros((va.n, 5), dtype=np.float64)
        pt_acc_l = np.zeros((te.n, 5), dtype=np.float64)
        pcnt_l = 0
        snap_i = 0

        target_rev_pop = 1 if (config.freeze_schedule_after_pop0 and L_pop >= 2) else 0
        capture_rev = bool(config.run_sandwich and pop_l == target_rev_pop)
        n_rev_keep = min(k_hist_0[-1], config.n_keep_cold) if (capture_rev and config.waste_free and k_hist_0) else 1
        rev_z_l, rev_ps_l, rev_l0_l, rev_lpk_l = [], [], [], []

        for ki in range(config.n_keep_cold):
            key, ks = jr.split(key)
            do_i, do_5, do_4 = _sweep_flags(ki, config.n_keep_cold, is_stage=False)
            zeta_m, phi_m, psi_m, phi_mean_c, l0_m, lpk_m, _, _, apu_c, apv_c, ju_c, jv_c = sweep_pop_jit(
                zeta_m, phi_m, tau1, om1, leu, lev, alr_zero, ks, do_i, do_5, do_4
            )
            acc_u_all.append(float(apu_c)); acc_v_all.append(float(apv_c))
            if do_i or do_5:
                ju_all.append(float(ju_c)); jv_all.append(float(jv_c))
            if (ki + 1) % config.cold_thin == 0:
                phi_acc_l += np.asarray(phi_mean_c, dtype=np.float64)
                dg_mean, _ = eval_pop_diag_jit(zeta_m, psi_m, l0_m)
                diag_pops[pop_l, snap_i] = np.asarray(dg_mean, dtype=np.float64)
                snap_i += 1
            if (ki + 1) % config.pred_stride == 0:
                pvc, ptc = eval_pop_pred_jit(zeta_m)
                pv_acc_l += np.asarray(pvc, dtype=np.float64)
                pt_acc_l += np.asarray(ptc, dtype=np.float64)
                pcnt_l += 1
            if n_save_tot > 0 and (ki in draw_keep_indices):
                th_m = unwhiten(zeta_m, prior)
                saved_a.append(np.asarray(th_m.a, dtype=np.float32))
                saved_b.append(np.asarray(th_m.b, dtype=np.float32))
                saved_U.append(np.asarray(th_m.U, dtype=np.float32))
                saved_V.append(np.asarray(th_m.V, dtype=np.float32))
            if capture_rev and ki >= config.n_keep_cold - n_rev_keep:
                rev_z_l.append(zeta_m)
                rev_ps_l.append(np.asarray(psi_m, dtype=np.float64))
                rev_l0_l.append(np.asarray(l0_m, dtype=np.float64))
                rev_lpk_l.append(np.asarray(lpk_m, dtype=np.float64))

        jax.block_until_ready(psi_m)
        mu_pops[pop_l] = (phi_acc_l / float(snap_i))[orig_from_u_np]
        pv_pops[pop_l] = pv_acc_l / float(max(pcnt_l, 1))
        pt_pops[pop_l] = pt_acc_l / float(max(pcnt_l, 1))
        logZ_pops[pop_l] = logZ_l
        stages_pops.append(n_stages)
        min_ess_pops.append(min_ess)

        if capture_rev:
            rev_phi_last = phi_m if len(rev_z_l) == 1 else None
            rev_start_pool = (
                rev_z_l,
                np.concatenate(rev_ps_l, axis=0),
                np.concatenate(rev_l0_l, axis=0),
                np.concatenate(rev_lpk_l, axis=0),
                rev_phi_last,
            )
            rev_source_pop = pop_l

        mode_tag = "frozen" if use_frozen else "adapt"
        print(
            f"  [{label}] pop {pop_l+1}/{L_pop} ({mode_tag}) done | stages={n_stages} minESS={min_ess:.2f} "
            f"logZ={logZ_l:.2f} lq_cold={diag_pops[pop_l, :, 1].mean():.1f} | "
            f"temp={t_temp:.1f}s pop_tot={time.perf_counter()-t_pop:.1f}s",
            flush=True,
        )

    # Exact Bidirectional Reverse SMC Sandwich along pop 0's frozen (taus_0, k_hist_0, leu_hist_0, lev_hist_0)!
    lam_tot = float(config.lam_over_n) * float(ds.n_train)
    z_eff = np.maximum(np.asarray(z_bar, dtype=np.float64), float(config.z_floor))
    mean_log_z = float(np.mean(np.log(z_eff)))

    # Strictly non-adaptive populations slice (pops 1..L-1 when frozen and L >= 3, else all L)
    if config.freeze_schedule_after_pop0 and L_pop >= 3:
        na_idx = slice(1, L_pop)
    elif config.freeze_schedule_after_pop0 and L_pop == 2:
        na_idx = slice(1, 2)
    else:
        na_idx = slice(0, L_pop)
    logZ_na = logZ_pops[na_idx]
    L_na = int(len(logZ_na))
    mean_logZ = float(np.mean(logZ_na))
    sd_logZ = float(np.std(logZ_na, ddof=1)) if L_na > 1 else float(np.std(logZ_pops, ddof=1))
    logZ_unbiased = float(_logsumexp_np(logZ_na) - math.log(float(L_na)))

    sandwich_info: Dict[str, Any] = {}
    if config.run_sandwich and rev_start_pool is not None and len(taus_0) >= 2:
        t_rev = time.perf_counter()
        rng_r = np.random.default_rng(985_000 + int(config.seed) * 1009)
        key_r = jr.key(986_000 + int(config.seed) * 1009)
        z_r_pool, psi_r_pool, l0_r_pool, lpk_r_pool, phi_r_last = rev_start_pool
        S_0 = len(taus_0) - 1
        logZ_inv = 0.0
        rev_inc = [0.0] * S_0
        rev_psi = [0.0] * S_0
        min_ess_rev = 1.0

        for s in range(S_0 - 1, -1, -1):
            t_hi, t_lo = taus_0[s + 1], taus_0[s]
            rev_psi[s] = float(np.mean(psi_r_pool))
            w_norm, ess_r, lzi_inv = _eval_fixed_tau_step(
                psi_r_pool, l0_r_pool, lpk_r_pool, t_hi, t_lo, ref,
            )
            logZ_inv += lzi_inv
            rev_inc[s] = -float(lzi_inv)
            min_ess_rev = min(min_ess_rev, ess_r)
            if s > 0:
                zm_r, pm_r = _resample_from_pool(z_r_pool, phi_r_last, w_norm, rng_r)
                tau_j = jnp.float64(t_lo)
                om_t = om_hist_0[s - 1]
                leu_s, lev_s = leu_hist_0[s - 1], lev_hist_0[s - 1]
                k_s = k_hist_0[s - 1]
                z_r_pool, psi_r_pool, l0_r_pool, lpk_r_pool, _, _, phi_r_last, _, _, key_r = _run_stage_sweeps(
                    zm_r, pm_r, tau_j, om_t, leu_s, lev_s, k_s, key_r, adapt_first=False
                )
        logZ_rev = -float(logZ_inv)
        sw_gap_nats = float(logZ_rev - mean_logZ)
        sw_gap_per_lam = float(sw_gap_nats / lam_tot)
        dual_lb = float(1.0 - logZ_rev / lam_tot - mean_log_z)
        dual_ub = float(1.0 - mean_logZ / lam_tot - mean_log_z)

        fwd_inc_ref = np.mean(np.asarray(fwd_inc_na, dtype=np.float64), axis=0) if fwd_inc_na else np.asarray(fwd_inc_0, dtype=np.float64)
        fwd_psi_ref = np.mean(np.asarray(fwd_psi_na, dtype=np.float64), axis=0) if fwd_psi_na else np.asarray(fwd_psi_0, dtype=np.float64)
        deciles = []
        for d in range(10):
            lo_d, hi_d = 0.1 * d, 0.1 * (d + 1)
            idxs = [i for i in range(S_0) if lo_d <= taus_0[i + 1] <= hi_d + (1e-9 if d == 9 else -1e-12)]
            if idxs:
                hyst_d = float(sum(rev_inc[i] - float(fwd_inc_ref[i]) for i in idxs))
                dpsi_d = float(np.mean([rev_psi[i] - float(fwd_psi_ref[i]) for i in idxs]))
                deciles.append({
                    "tau_lo": round(lo_d, 1), "tau_hi": round(hi_d, 1),
                    "n_stages": len(idxs), "hyst_nats": hyst_d, "d_psi": dpsi_d,
                })
        rev_wall = time.perf_counter() - t_rev
        sandwich_info = {
            "sandwich_source_pop": int(rev_source_pop),
            "sandwich_logZ_fwd_mean": mean_logZ,
            "sandwich_logZ_fwd_unbiased": logZ_unbiased,
            "sandwich_logZ_rev": logZ_rev,
            "sandwich_gap_nats": sw_gap_nats,
            "sandwich_gap_per_lambda": sw_gap_per_lam,
            "sandwich_min_ess_rev": float(min_ess_rev),
            "dual_obj_lb": dual_lb,
            "dual_obj_ub": dual_ub,
            "sandwich_deciles": deciles,
            "sandwich_wall_seconds": float(rev_wall),
        }
        print(
            f"  [{label}] SANDWICH (pop {rev_source_pop+1} frozen) | "
            f"logZ_fwd={mean_logZ:.2f} (unb={logZ_unbiased:.2f}) <= log Z <= logZ_rev={logZ_rev:.2f} "
            f"(GAP={sw_gap_nats:+.2f} nats = {sw_gap_per_lam:.2e}/lam) | "
            f"D(z)/lam in [{dual_lb:.6f}, {dual_ub:.6f}] | rev={rev_wall:.1f}s",
            flush=True,
        )
        for dc in deciles:
            print(
                f"    tau in [{dc['tau_lo']:.1f},{dc['tau_hi']:.1f}]: S={dc['n_stages']:2d} | "
                f"hyst={dc['hyst_nats']:+7.2f} | d_psi={dc['d_psi']:+7.1f}",
                flush=True,
            )

    # Optional Diverse-Init Cross-Check against cold stationary chains from `init_bank_theta`!
    cross_info: Dict[str, Any] = {}
    if init_bank_theta is not None:
        t_chk = time.perf_counter()
        n_bank_pops = min(4, L_pop)
        n_fb = int(init_bank_theta.a.shape[0])
        bank_diag = np.zeros((n_bank_pops, n_keep_snaps, 2 + n_pr + n_su), dtype=np.float64)
        bank_mu = np.zeros((n_bank_pops, ds.n_train), dtype=np.float64)
        bank_pt = np.zeros((n_bank_pops, te.n, 5), dtype=np.float64)
        for bp in range(n_bank_pops):
            kb = jr.key(995_000 + int(config.seed) * 101 + bp * 19)
            kb, kj = jr.split(kb)
            idx_m = np.arange(M) % n_fb
            fb_sel = jax.tree_util.tree_map(lambda a: a[idx_m], init_bank_theta)
            zm_b = jax.vmap(lambda th1: whiten(th1, prior))(fb_sel)
            # Tiny perturbation if tiling
            zm_b = jax.tree_util.tree_map(
                lambda a, e: a + 0.01 * e, zm_b, sample_std_normal_params(kj, I, J, D, prefix=(M,))
            )
            psi_b, phi_b, l0_b, _ = eval_pop_jit(zm_b)
            for ei in range(config.n_equil_cold):
                kb, ks = jr.split(kb)
                do_i, do_5, do_4 = _sweep_flags(ei, config.n_equil_cold, is_stage=False)
                zm_b, phi_b, psi_b, _, l0_b, _, _, _, *_ = sweep_pop_jit(
                    zm_b, phi_b, tau1, last_cold_om, last_cold_leu, last_cold_lev, alr_zero, ks, do_i, do_5, do_4
                )
            phi_b_acc = np.zeros((sbd.n,), dtype=np.float64)
            pt_b_acc = np.zeros((te.n, 5), dtype=np.float64)
            pcnt_b = 0
            sn_b = 0
            for ki in range(config.n_keep_cold):
                kb, ks = jr.split(kb)
                do_i, do_5, do_4 = _sweep_flags(ki, config.n_keep_cold, is_stage=False)
                zm_b, phi_b, psi_b, phi_b_mean, l0_b, _, _, _, *_ = sweep_pop_jit(
                    zm_b, phi_b, tau1, last_cold_om, last_cold_leu, last_cold_lev, alr_zero, ks, do_i, do_5, do_4
                )
                if (ki + 1) % config.cold_thin == 0:
                    phi_b_acc += np.asarray(phi_b_mean, dtype=np.float64)
                    dg_b, _ = eval_pop_diag_jit(zm_b, psi_b, l0_b)
                    bank_diag[bp, sn_b] = np.asarray(dg_b, dtype=np.float64)
                    sn_b += 1
                if (ki + 1) % config.pred_stride == 0:
                    _, ptc = eval_pop_pred_jit(zm_b)
                    pt_b_acc += np.asarray(ptc, dtype=np.float64)
                    pcnt_b += 1
            bank_mu[bp] = (phi_b_acc / float(sn_b))[orig_from_u_np]
            bank_pt[bp] = pt_b_acc / float(max(pcnt_b, 1))

        comb_lq = np.concatenate([diag_pops[:n_bank_pops, :, 1], bank_diag[:, :, 1]], axis=0)
        cross_rh_lq, cross_ess_lq = rank_split_rhat_and_ess(comb_lq)
        mu_smc_m = np.mean(mu_pops, axis=0)
        mu_bnk_m = np.mean(bank_mu, axis=0)
        tv_smc_vs_bnk = float(np.mean(0.5 * np.sum(np.abs(np.mean(pt_pops, axis=0) - np.mean(bank_pt, axis=0)), axis=-1)))
        cross_info = {
            "cross_init_rhat_logq": float(cross_rh_lq),
            "cross_init_ess_logq": float(cross_ess_lq),
            "cross_init_logq_diff_smc_minus_bank": float(diag_pops[:, :, 1].mean() - bank_diag[:, :, 1].mean()),
            "cross_init_dl_smc_to_bank": float(_D_L(mu_smc_m, np.maximum(mu_bnk_m, float(config.z_floor)))),
            "cross_init_test_tv": tv_smc_vs_bnk,
            "cross_init_bank_test_nll": float(-np.mean(np.log(np.maximum(np.mean(bank_pt, axis=0)[np.arange(ds.n_test), ds.test_y - 1], 1e-300)))),
            "cross_init_wall_seconds": float(time.perf_counter() - t_chk),
        }
        print(
            f"  [{label}] Cross-Init Bank Audit ({n_bank_pops} pops): Rhat_lq={cross_rh_lq:.4f} "
            f"d_logq={cross_info['cross_init_logq_diff_smc_minus_bank']:+.2f} "
            f"D_L={cross_info['cross_init_dl_smc_to_bank']:.3e} TV={tv_smc_vs_bnk:.5f}",
            flush=True,
        )

    # Exact Del Moral (2004) Z_hat-weighted estimators across strictly non-adaptive populations!
    lse_na = _logsumexp_np(logZ_na)
    w_Z = np.exp(logZ_na - lse_na)
    w_Z /= float(np.sum(w_Z))
    ess_Z = float(1.0 / max(float(np.sum(w_Z * w_Z)), 1e-300))
    ess_Z_ratio = float(ess_Z / float(L_na))
    mu_na = mu_pops[na_idx]
    pv_na = pv_pops[na_idx]
    pt_na = pt_pops[na_idx]
    mu_zw = np.tensordot(w_Z, mu_na, axes=(0, 0))
    pv_zw = np.tensordot(w_Z, pv_na, axes=(0, 0))
    pt_zw = np.tensordot(w_Z, pt_na, axes=(0, 0))
    gap_zw = float(_D_L(mu_zw, z_eff))
    if L_na >= 2:
        g_zw_loo = np.empty(L_na, dtype=np.float64)
        for j in range(L_na):
            rem = 1.0 - float(w_Z[j])
            if rem > 1e-12:
                w_loo = w_Z.copy()
                w_loo[j] = 0.0
                w_loo /= rem
                g_zw_loo[j] = float(_D_L(np.tensordot(w_loo, mu_na, axes=(0, 0)), z_eff))
            else:
                g_zw_loo[j] = gap_zw
        gap_z_jk = float(L_na * gap_zw - (L_na - 1) * float(np.mean(g_zw_loo)))
        gap_z_jk_se = float(math.sqrt(((L_na - 1.0) / float(L_na)) * float(np.sum((g_zw_loo - np.mean(g_zw_loo)) ** 2))))
    else:
        gap_z_jk, gap_z_jk_se = gap_zw, float("nan")
    val_nll_zw = float(-np.mean(np.log(np.maximum(pv_zw[np.arange(ds.n_val), ds.val_y - 1], 1e-300))))
    test_nll_zw = float(-np.mean(np.log(np.maximum(pt_zw[np.arange(ds.n_test), ds.test_y - 1], 1e-300))))

    wall = time.perf_counter() - t0
    dual_obj_per_lam = float(1.0 - logZ_unbiased / lam_tot - mean_log_z)

    extra = {
        "lam_over_n": float(config.lam_over_n),
        "n_particles": M,
        "ess_target": float(config.ess_target),
        "k_rejuv": int(config.k_rejuv),
        "k_rejuv_schedule": k_desc,
        "l_lf": int(config.l_lf),
        "do_k4": bool(config.do_k4),
        "do_k5": bool(config.do_k5),
        "waste_free": bool(config.waste_free),
        "freeze_schedule_after_pop0": bool(config.freeze_schedule_after_pop0),
        "n_equil_cold": int(config.n_equil_cold),
        "n_keep_cold": int(config.n_keep_cold),
        "cold_thin": int(config.cold_thin),
        "total_cold_draws": int(L_pop * M * n_keep_snaps),
        "n_tempering_stages_mean": float(np.mean(stages_pops)),
        "n_tempering_stages_per_pop": stages_pops,
        "min_ess_ratio": float(min(min_ess_pops)),
        "min_ess_ratio_nonadapt": float(min(min_ess_pops[1:])) if (config.freeze_schedule_after_pop0 and L_pop >= 2) else float(min(min_ess_pops)),
        "mean_logZ": mean_logZ,
        "sd_logZ": sd_logZ,
        "logZ_unbiased": logZ_unbiased,
        "logZ_per_pop": logZ_pops.tolist(),
        "n_nonadapt_pops": L_na,
        "ess_Z": ess_Z,
        "ess_Z_ratio": ess_Z_ratio,
        "max_w_Z": float(np.max(w_Z)),
        "gap_z_weighted": gap_zw,
        "gap_z_jk": gap_z_jk,
        "gap_z_jk_se": gap_z_jk_se,
        "val_nll_z_weighted": val_nll_zw,
        "test_nll_z_weighted": test_nll_zw,
        "dual_obj_per_lambda": dual_obj_per_lam,
        "acc_u_cold": float(np.mean(acc_u_all)) if acc_u_all else float("nan"),
        "acc_v_cold": float(np.mean(acc_v_all)) if acc_v_all else float("nan"),
        "isir_jump_u": float(np.mean(ju_all)) if ju_all else float("nan"),
        "isir_jump_v": float(np.mean(jv_all)) if jv_all else float("nan"),
        **sandwich_info,
        **cross_info,
    }
    res = summarize_certification_v3(
        ds, z_bar, config.z_floor, mu_pops, pv_pops, pt_pops, diag_pops,
        n_probe=n_pr, n_surprise=n_su, arch="smc_v3", label=label, wall_seconds=wall, extra=extra,
    )
    res["mu_z_weighted"] = mu_zw
    res["P_val_z_weighted"] = pv_zw
    res["P_test_z_weighted"] = pt_zw
    res["primal_obj_per_lambda"] = float(dual_obj_per_lam + res["gap_jk"])
    res["primal_obj_z_weighted_per_lambda"] = float(dual_obj_per_lam + gap_zw)
    if n_save_tot > 0 and saved_a:
        res["saved_draws"] = {
            "a": np.concatenate(saved_a, axis=0),
            "b": np.concatenate(saved_b, axis=0),
            "U": np.concatenate(saved_U, axis=0),
            "V": np.concatenate(saved_V, axis=0),
        }
    print(
        f"[{label}] DONE | cert_no_dag={res['certified_no_dagger']} | Rhat_lq={res['rhat_logq']:.4f} (ESS={res['ess_logq']:.0f}) "
        f"maxR32={res['max_rhat_probe32']:.4f} sd_logZ={sd_logZ:.3f} ESS_Z={ess_Z:.2f}/{L_na} | "
        f"G_JK={res['gap_jk']:.3e}±{res['gap_jk_se']:.2e} G_Zw={gap_zw:.3e} (JK={gap_z_jk:.3e}±{gap_z_jk_se:.2e}) | "
        f"testNLL={res['test_nll']:.5f} (Zw={test_nll_zw:.5f}) | wall={wall:.1f}s",
        flush=True,
    )
    return res
