"""3D Gauss-Legendre (240x80x80) reference solver and batched tilt/cloud metric evaluators
for Theophylline MMD (RFF + Exact) and CRPS (Split-GL Grid + Exact) PrO posteriors.

Solves the strongly convex whitened Fenchel dual via matrix-free L-BFGS:
  Psi(v) = A(sqrt(lam * W) * v) - <sqrt(lam * W) * v, b> + 0.5 ||v||_2^2,
whose gradient norm satisfies 0.5 ||grad_v Psi(v)||_2^2 = lambda * D_L(mu(z), z) = G(z)
with zero division by small quadrature weights.

All 3D grid arrays are passed as runtime arguments (never captured as XLA compile-time
constants) into GPU `jax.lax.scan` over compact 1,600-node chunks, keeping HLO size ~50 KB,
compile time < 1s, and peak VRAM < 3.5 GB.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple
import math
import time
import pro_efp.config  # noqa: F401
import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import minimize
from scipy.special import erf, logsumexp

from pro_efp.data import DATA_DIR, get_theoph_dataset, load_dataset, save_dataset
from pro_efp.reference import (
    _attach_theoph_ref_lists,
    _theoph_fine_grid_precompute,
    _theoph_gl_marginal_cdf_on_grid,
    _theoph_grid_precompute,
)
from pro_efp.theoph_scores import (
    TheophGridCRPSScore,
    TheophRFFMMDScore,
)


INV_SQRT_2PI = 1.0 / math.sqrt(2.0 * math.pi)
SQRT_2 = math.sqrt(2.0)
THRESH_A = math.log(3.0)


def _pick_chunk_g(G: int, max_chunk: int = 1600) -> int:
    """Pick the largest divisor of G not exceeding max_chunk (1600 divides 8k, 64k, 1.536M)."""
    for cand in (max_chunk, 1280, 1000, 800, 640, 500, 400, 320, 200, 160, 100):
        if cand <= max_chunk and G % cand == 0:
            return cand
    for c in range(min(G, max_chunk), 0, -1):
        if G % c == 0:
            return c
    return 1


# ---------------------------------------------------------------------------
# Pure top-level JIT kernels (NO large arrays captured as closures!)
# ---------------------------------------------------------------------------

def _mmd_cos_sin_1d(C_c, y_j, om_j, damp_j):
    diff = C_c - y_j[None, :]
    arg = diff[:, :, None] * om_j[None, None, :]
    return jnp.cos(arg) * damp_j[None, None, :], jnp.sin(arg) * damp_j[None, None, :]


def _mmd_cos_sin_2d(C_c, y_j, om_j, damp_j):
    diff = C_c - y_j[None, :]
    arg = diff[:, :, None] * om_j[None, :, :]
    return jnp.cos(arg) * damp_j[None, :, :], jnp.sin(arg) * damp_j[None, :, :]


@jax.jit
def _jit_mmd_1d_lse_mu(C_chunks, lw_chunks, y_j, om_j, damp_j, eta_j):
    n = y_j.shape[0]
    R = om_j.shape[0]
    ec = eta_j[:, :R]
    es = eta_j[:, R:]

    def pass1(lse_acc, inp):
        C_c, lw_c = inp
        cv, sv = _mmd_cos_sin_1d(C_c, y_j, om_j, damp_j)
        ell = jnp.einsum("bnr,nr->b", cv, ec) + jnp.einsum("bnr,nr->b", sv, es)
        return jnp.logaddexp(lse_acc, jax.nn.logsumexp(lw_c + ell)), None

    lse, _ = jax.lax.scan(pass1, jnp.float64(-jnp.inf), (C_chunks, lw_chunks))

    def pass2(carry, inp):
        mc_acc, ms_acc = carry
        C_c, lw_c = inp
        cv, sv = _mmd_cos_sin_1d(C_c, y_j, om_j, damp_j)
        ell = jnp.einsum("bnr,nr->b", cv, ec) + jnp.einsum("bnr,nr->b", sv, es)
        wq = jnp.exp(lw_c + ell - lse)
        return (
            mc_acc + jnp.einsum("b,bnr->nr", wq, cv),
            ms_acc + jnp.einsum("b,bnr->nr", wq, sv),
        ), None

    (mc, ms), _ = jax.lax.scan(
        pass2,
        (jnp.zeros((n, R), dtype=jnp.float64), jnp.zeros((n, R), dtype=jnp.float64)),
        (C_chunks, lw_chunks),
    )
    return lse, jnp.concatenate([mc, ms], axis=-1)


@jax.jit
def _jit_mmd_2d_lse_mu(C_chunks, lw_chunks, y_j, om_j, damp_j, eta_j):
    n, R = om_j.shape
    ec = eta_j[:, :R]
    es = eta_j[:, R:]

    def pass1(lse_acc, inp):
        C_c, lw_c = inp
        cv, sv = _mmd_cos_sin_2d(C_c, y_j, om_j, damp_j)
        ell = jnp.einsum("bnr,nr->b", cv, ec) + jnp.einsum("bnr,nr->b", sv, es)
        return jnp.logaddexp(lse_acc, jax.nn.logsumexp(lw_c + ell)), None

    lse, _ = jax.lax.scan(pass1, jnp.float64(-jnp.inf), (C_chunks, lw_chunks))

    def pass2(carry, inp):
        mc_acc, ms_acc = carry
        C_c, lw_c = inp
        cv, sv = _mmd_cos_sin_2d(C_c, y_j, om_j, damp_j)
        ell = jnp.einsum("bnr,nr->b", cv, ec) + jnp.einsum("bnr,nr->b", sv, es)
        wq = jnp.exp(lw_c + ell - lse)
        return (
            mc_acc + jnp.einsum("b,bnr->nr", wq, cv),
            ms_acc + jnp.einsum("b,bnr->nr", wq, sv),
        ), None

    (mc, ms), _ = jax.lax.scan(
        pass2,
        (jnp.zeros((n, R), dtype=jnp.float64), jnp.zeros((n, R), dtype=jnp.float64)),
        (C_chunks, lw_chunks),
    )
    return lse, jnp.concatenate([mc, ms], axis=-1)


@jax.jit
def _jit_mmd_1d_wq_logq(C_chunks, lw_chunks, y_j, om_j, damp_j, eta_j, lse):
    R = om_j.shape[0]
    ec = eta_j[:, :R]
    es = eta_j[:, R:]

    def body(_, inp):
        C_c, lw_c = inp
        cv, sv = _mmd_cos_sin_1d(C_c, y_j, om_j, damp_j)
        ell = jnp.einsum("bnr,nr->b", cv, ec) + jnp.einsum("bnr,nr->b", sv, es)
        lq = ell - lse
        return None, (jnp.exp(lw_c + lq), lq)

    _, (wq_c, lq_c) = jax.lax.scan(body, None, (C_chunks, lw_chunks))
    return wq_c.reshape(-1), lq_c.reshape(-1)


@jax.jit
def _jit_mmd_2d_wq_logq(C_chunks, lw_chunks, y_j, om_j, damp_j, eta_j, lse):
    R = om_j.shape[1]
    ec = eta_j[:, :R]
    es = eta_j[:, R:]

    def body(_, inp):
        C_c, lw_c = inp
        cv, sv = _mmd_cos_sin_2d(C_c, y_j, om_j, damp_j)
        ell = jnp.einsum("bnr,nr->b", cv, ec) + jnp.einsum("bnr,nr->b", sv, es)
        lq = ell - lse
        return None, (jnp.exp(lw_c + lq), lq)

    _, (wq_c, lq_c) = jax.lax.scan(body, None, (C_chunks, lw_chunks))
    return wq_c.reshape(-1), lq_c.reshape(-1)


@jax.jit
def _jit_mmd_1d_mu_from_wq_batch(C_chunks, wq_chunks, y_j, om_j, damp_j):
    n = y_j.shape[0]
    R = om_j.shape[0]
    B = wq_chunks.shape[2]

    def body(carry, inp):
        mc_acc, ms_acc = carry
        C_c, wq_c = inp
        cv, sv = _mmd_cos_sin_1d(C_c, y_j, om_j, damp_j)
        return (
            mc_acc + jnp.einsum("bk,bnr->knr", wq_c, cv),
            ms_acc + jnp.einsum("bk,bnr->knr", wq_c, sv),
        ), None

    (mc, ms), _ = jax.lax.scan(
        body,
        (jnp.zeros((B, n, R), dtype=jnp.float64), jnp.zeros((B, n, R), dtype=jnp.float64)),
        (C_chunks, wq_chunks),
    )
    return jnp.concatenate([mc, ms], axis=-1)


@jax.jit
def _jit_crps_lse_mu(C_chunks, lw_chunks, u_j, inv_sig, eta_j):
    n, M = u_j.shape

    def pass1(lse_acc, inp):
        C_c, lw_c = inp
        F_c = jax.scipy.special.ndtr((u_j[None, :, :] - C_c[:, :, None]) * inv_sig)
        ell = jnp.einsum("bnm,nm->b", F_c, eta_j)
        return jnp.logaddexp(lse_acc, jax.nn.logsumexp(lw_c + ell)), None

    lse, _ = jax.lax.scan(pass1, jnp.float64(-jnp.inf), (C_chunks, lw_chunks))

    def pass2(mu_acc, inp):
        C_c, lw_c = inp
        F_c = jax.scipy.special.ndtr((u_j[None, :, :] - C_c[:, :, None]) * inv_sig)
        ell = jnp.einsum("bnm,nm->b", F_c, eta_j)
        wq = jnp.exp(lw_c + ell - lse)
        return mu_acc + jnp.einsum("b,bnm->nm", wq, F_c), None

    mu, _ = jax.lax.scan(
        pass2, jnp.zeros((n, M), dtype=jnp.float64), (C_chunks, lw_chunks)
    )
    return lse, mu


@jax.jit
def _jit_crps_wq_logq(C_chunks, lw_chunks, u_j, inv_sig, eta_j, lse):
    def body(_, inp):
        C_c, lw_c = inp
        F_c = jax.scipy.special.ndtr((u_j[None, :, :] - C_c[:, :, None]) * inv_sig)
        ell = jnp.einsum("bnm,nm->b", F_c, eta_j)
        lq = ell - lse
        return None, (jnp.exp(lw_c + lq), lq)

    _, (wq_c, lq_c) = jax.lax.scan(body, None, (C_chunks, lw_chunks))
    return wq_c.reshape(-1), lq_c.reshape(-1)


@jax.jit
def _jit_crps_mu_from_wq_batch(C_chunks, wq_chunks, u_j, inv_sig):
    n, M = u_j.shape
    B = wq_chunks.shape[2]

    def body(mu_acc, inp):
        C_c, wq_c = inp
        F_c = jax.scipy.special.ndtr((u_j[None, :, :] - C_c[:, :, None]) * inv_sig)
        return mu_acc + jnp.einsum("bk,bnm->knm", wq_c, F_c), None

    mu, _ = jax.lax.scan(
        body, jnp.zeros((B, n, M), dtype=jnp.float64), (C_chunks, wq_chunks)
    )
    return mu


# ---------------------------------------------------------------------------
# Generic Whitened Dual L-BFGS Solver on GPU
# ---------------------------------------------------------------------------

def _solve_quadratic_pro_dual(
    eval_lse_and_mu_fn,
    eval_wq_and_logq_fn,
    target_b_np: np.ndarray,
    W_diag_np: np.ndarray,
    lam: float,
    v_init: np.ndarray | None = None,
    gtol: float = 1e-11,
    maxiter: int = 200,
) -> Dict[str, Any]:
    """Solve min_Q { lam * (1/2) sum W (m_Q - b)^2 + KL(Q || Pi) } via L-BFGS-B on whitened dual Psi(v)."""
    feat_shape = target_b_np.shape
    scale_np = np.sqrt(lam * W_diag_np)

    def obj_and_grad(v_flat: np.ndarray) -> Tuple[float, np.ndarray]:
        v = v_flat.reshape(feat_shape)
        eta = v * scale_np
        lse_j, mu_j = eval_lse_and_mu_fn(jnp.asarray(eta, dtype=jnp.float64))
        lse = float(lse_j)
        mu = np.asarray(mu_j, dtype=np.float64)
        psi = lse - float(np.sum(eta * target_b_np)) + 0.5 * float(np.sum(v * v))
        g_v = scale_np * (mu - target_b_np) + v
        return psi, g_v.ravel()

    x0 = np.zeros(int(np.prod(feat_shape)), dtype=np.float64) if v_init is None else v_init.ravel().copy()
    res = minimize(
        obj_and_grad,
        x0,
        method="L-BFGS-B",
        jac=True,
        options={"ftol": 1e-15, "gtol": gtol, "maxiter": maxiter},
    )
    v_opt = res.x.reshape(feat_shape)
    eta_opt = v_opt * scale_np
    eta_j = jnp.asarray(eta_opt, dtype=jnp.float64)
    lse_j, mu_j = eval_lse_and_mu_fn(eta_j)
    wq_j, lq_j = eval_wq_and_logq_fn(eta_j, lse_j)

    lse = float(lse_j)
    mu_star = np.asarray(mu_j, dtype=np.float64)
    wq_star = np.asarray(wq_j, dtype=np.float64)
    log_q_star = np.asarray(lq_j, dtype=np.float64)

    g_v_final = scale_np * (mu_star - target_b_np) + v_opt
    gap_final = 0.5 * float(np.sum(g_v_final * g_v_final))
    grad_inf = float(np.max(np.abs(g_v_final)))

    z_star = mu_star.copy()
    diff_zb = z_star - target_b_np
    L_star = 0.5 * float(np.sum(W_diag_np * (diff_zb * diff_zb)))
    kl_star_pi = float(np.sum(eta_opt * mu_star) - lse)
    J_star = float(lam * L_star + kl_star_pi)

    return {
        "v_star": v_opt,
        "eta_star": eta_opt,
        "z_star": z_star,
        "mu_star": mu_star,
        "A_eta_star": lse,
        "wq_star": wq_star,
        "log_q_star": log_q_star,
        "L_star": L_star,
        "kl_star_pi": kl_star_pi,
        "J_star": J_star,
        "gap_final": gap_final,
        "grad_inf": grad_inf,
        "nit": int(res.nit),
    }


def _extract_marginals_and_w1(
    wq: np.ndarray,
    g_shape: Tuple[int, int, int],
    nodes_1d: Sequence[np.ndarray],
    w1_x_grids: Sequence[np.ndarray],
    F_ref_grids: Sequence[np.ndarray] | None = None,
) -> Dict[str, Any]:
    wq_3d = wq.reshape(g_shape)
    p_ka = np.sum(wq_3d, axis=(1, 2))
    p_ke = np.sum(wq_3d, axis=(0, 2))
    p_V = np.sum(wq_3d, axis=(0, 1))
    F_grids = [
        _theoph_gl_marginal_cdf_on_grid(nodes_1d[0], p_ka, w1_x_grids[0]),
        _theoph_gl_marginal_cdf_on_grid(nodes_1d[1], p_ke, w1_x_grids[1]),
        _theoph_gl_marginal_cdf_on_grid(nodes_1d[2], p_V, w1_x_grids[2]),
    ]
    out: Dict[str, Any] = {
        "p_ka": p_ka,
        "p_ke": p_ke,
        "p_V": p_V,
        "F_grids": F_grids,
    }
    if F_ref_grids is not None:
        out["W1_ka"] = float(np.trapezoid(np.abs(F_grids[0] - F_ref_grids[0]), w1_x_grids[0]))
        out["W1_ke"] = float(np.trapezoid(np.abs(F_grids[1] - F_ref_grids[1]), w1_x_grids[1]))
        out["W1_V"] = float(np.trapezoid(np.abs(F_grids[2] - F_ref_grids[2]), w1_x_grids[2]))
    return out


# ---------------------------------------------------------------------------
# Reference Builder & Cache for MMD and CRPS on GL 240x80x80 (or GH for tests)
# ---------------------------------------------------------------------------

def build_or_load_theoph_score_reference(
    score: TheophRFFMMDScore | TheophGridCRPSScore,
    grid: str = "gl",
    grid_shape: Tuple[int, int, int] = (240, 80, 80),
    n_gh: int = 40,
    data_dir: Path = DATA_DIR,
    pre: Dict[str, Any] | None = None,
    force_recompute: bool = False,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Solve or load BOTH Exact (Q*_exact) and Surrogate (Q*_surr: RFF-MMD or Grid-CRPS)
    plus N=1 Exact Tempered (q_temp) references on the 3D quadrature grid.
    """
    model = score.model
    tier_norm = model.tier
    score_name = score.score_name
    grid_norm = grid.lower()
    ds = get_theoph_dataset(data_dir=data_dir)

    if grid_norm == "gl":
        n1, n2, n3 = int(grid_shape[0]), int(grid_shape[1]), int(grid_shape[2])
        suffix = "_gl" if (n1, n2, n3) == (240, 80, 80) else f"_gl_{n1}x{n2}x{n3}"
    else:
        suffix = f"_gh{n_gh}"

    if score_name == "mmd":
        tag = f"mmd_ell{score.ell:g}_k{score.kappa:g}_R{score.n_rff}_s{score.rff_seed}"
    else:
        tag = f"crps_G{score.n_grid}_a{score.a_lo:g}_b{score.b_hi:g}"
    lam_tag = f"lam{score.lam:.4f}".replace(".", "p")
    ref_path = data_dir / f"ref_theoph_{tier_norm}_{tag}_{lam_tag}{suffix}.npz"

    if pre is None:
        if grid_norm == "gl":
            pre = _theoph_fine_grid_precompute(ds, tier=tier_norm, mode="pointwise", grid_shape=grid_shape)
        else:
            pre = _theoph_grid_precompute(ds, tier=tier_norm, mode="pointwise", n_gh=n_gh)

    if ref_path.exists() and not force_recompute:
        ref = _attach_theoph_ref_lists(load_dataset(ref_path))
        return ref, pre

    t0 = time.perf_counter()
    C_grid_np = pre["C_grid"]
    log_w_np = pre["log_w"]
    Psi_grid_np = pre["Psi_grid"]
    in_A_mask = pre["in_A_mask"]
    g_shape = tuple(int(x) for x in pre["grid_shape"])
    nodes_1d = pre["nodes_1d"]
    w_1d = pre["w_1d"]
    y_np = np.asarray(ds["conc"], dtype=np.float64)
    sigma = float(score.sigma)
    inv_sig = jnp.float64(1.0 / sigma)
    n = int(score.n)
    lam = float(score.lam)
    G = C_grid_np.shape[0]
    chunk_g = _pick_chunk_g(G, max_chunk=1600)
    n_chunks = G // chunk_g

    C_chunks = jnp.asarray(C_grid_np, dtype=jnp.float64).reshape(n_chunks, chunk_g, n)
    lw_chunks = jnp.asarray(log_w_np, dtype=jnp.float64).reshape(n_chunks, chunk_g)
    y_j = jnp.asarray(y_np, dtype=jnp.float64)

    mu_0 = np.asarray(ds["mu_0"], dtype=np.float64)
    sigma_0 = np.asarray(ds["sigma_0"], dtype=np.float64)
    w1_x_grids = [
        np.linspace(mu_0[j] - 5.0 * sigma_0[j], mu_0[j] + 5.0 * sigma_0[j], 2000, dtype=np.float64)
        for j in range(3)
    ]

    if score_name == "mmd":
        om_ex, wt_ex = score.get_exact_spectral_spec()
        R_ex = len(om_ex)
        damp_ex = np.sqrt(wt_ex) * np.exp(-0.5 * (om_ex ** 2) * (sigma ** 2))
        b_ex = np.zeros((n, 2 * R_ex), dtype=np.float64)
        b_ex[:, :R_ex] = np.sqrt(wt_ex)[None, :]
        W_ex = np.full((n, 2 * R_ex), 2.0 * score.kappa / float(n), dtype=np.float64)

        om_ex_j = jnp.asarray(om_ex, dtype=jnp.float64)
        dp_ex_j = jnp.asarray(damp_ex, dtype=jnp.float64)
        om_sr_j = jnp.asarray(score.omegas_np, dtype=jnp.float64)
        dp_sr_j = jnp.asarray(score.damp_np, dtype=jnp.float64)

        ex_lse_mu = lambda eta: _jit_mmd_1d_lse_mu(C_chunks, lw_chunks, y_j, om_ex_j, dp_ex_j, eta)
        ex_wq_lq = lambda eta, lse: _jit_mmd_1d_wq_logq(C_chunks, lw_chunks, y_j, om_ex_j, dp_ex_j, eta, lse)
        sr_lse_mu = lambda eta: _jit_mmd_2d_lse_mu(C_chunks, lw_chunks, y_j, om_sr_j, dp_sr_j, eta)
        sr_wq_lq = lambda eta, lse: _jit_mmd_2d_wq_logq(C_chunks, lw_chunks, y_j, om_sr_j, dp_sr_j, eta, lse)
        ex_mu_batch = lambda wq_b: _jit_mmd_1d_mu_from_wq_batch(
            C_chunks, wq_b.reshape(n_chunks, chunk_g, -1), y_j, om_ex_j, dp_ex_j
        )
        b_sr = score.target_b_np
        W_sr = score.W_diag_np

        v1 = score.ell_sq + score.sigma_sq
        pref1 = math.sqrt(score.ell_sq / v1)
        ell_temp = np.empty(G, dtype=np.float64)
        for s in range(0, G, 16000):
            e = min(s + 16000, G)
            diff = C_grid_np[s:e] - y_np[None, :]
            k1 = pref1 * np.exp(-0.5 * (diff * diff) / v1)
            ell_temp[s:e] = (2.0 * score.kappa * lam / float(n)) * np.sum(k1, axis=1)

        extra_meta = {
            "ell": np.float64(score.ell),
            "kappa": np.float64(score.kappa),
            "n_rff": np.int64(score.n_rff),
            "rff_seed": np.int64(score.rff_seed),
            "om_exact": om_ex,
            "wt_exact": wt_ex,
            "damp_exact": damp_ex,
            "target_b_exact": b_ex,
            "W_diag_exact": W_ex,
        }
    else:  # crps
        u_ex, w_ex, b_ex = score.get_exact_grid_spec()
        W_ex = (2.0 / float(n)) * w_ex

        u_ex_j = jnp.asarray(u_ex, dtype=jnp.float64)
        u_sr_j = jnp.asarray(score.u_grid_np, dtype=jnp.float64)

        ex_lse_mu = lambda eta: _jit_crps_lse_mu(C_chunks, lw_chunks, u_ex_j, inv_sig, eta)
        ex_wq_lq = lambda eta, lse: _jit_crps_wq_logq(C_chunks, lw_chunks, u_ex_j, inv_sig, eta, lse)
        sr_lse_mu = lambda eta: _jit_crps_lse_mu(C_chunks, lw_chunks, u_sr_j, inv_sig, eta)
        sr_wq_lq = lambda eta, lse: _jit_crps_wq_logq(C_chunks, lw_chunks, u_sr_j, inv_sig, eta, lse)
        ex_mu_batch = lambda wq_b: _jit_crps_mu_from_wq_batch(
            C_chunks, wq_b.reshape(n_chunks, chunk_g, -1), u_ex_j, inv_sig
        )
        b_sr = score.target_b_np
        W_sr = score.W_diag_np

        ell_temp = np.empty(G, dtype=np.float64)
        c_self = sigma / math.sqrt(math.pi)
        for s in range(0, G, 16000):
            e = min(s + 16000, G)
            diff = C_grid_np[s:e] - y_np[None, :]
            u_s = diff / sigma
            phi_s = INV_SQRT_2PI * np.exp(-0.5 * u_s * u_s)
            a1 = 2.0 * sigma * phi_s + diff * erf(u_s / SQRT_2)
            ell_temp[s:e] = -(lam / float(n)) * np.sum(a1 - c_self, axis=1)

        extra_meta = {
            "crps_n_lo": np.int64(score.n_lo),
            "crps_n_hi": np.int64(score.n_hi),
            "crps_a_lo": np.float64(score.a_lo),
            "crps_b_hi": np.float64(score.b_hi),
            "u_exact": u_ex,
            "w_exact": w_ex,
            "target_b_exact": b_ex,
            "W_diag_exact": W_ex,
        }

    # Optional warm-start from bateman reference when solving mm_ode (cuts L-BFGS iters ~2x)
    v_ex_init = None
    v_sr_init = None
    if tier_norm == "mm_ode":
        bateman_ref_path = data_dir / f"ref_theoph_bateman_{tag}_{lam_tag}{suffix}.npz"
        if bateman_ref_path.exists():
            b_ref = load_dataset(bateman_ref_path)
            if "eta_exact_star" in b_ref and b_ref["eta_exact_star"].shape == b_ex.shape:
                sc_ex = np.sqrt(lam * W_ex)
                v_ex_init = np.where(sc_ex > 1e-30, b_ref["eta_exact_star"] / np.maximum(sc_ex, 1e-30), 0.0)
            if "eta_surr_star" in b_ref and b_ref["eta_surr_star"].shape == b_sr.shape:
                sc_sr = np.sqrt(lam * W_sr)
                v_sr_init = np.where(sc_sr > 1e-30, b_ref["eta_surr_star"] / np.maximum(sc_sr, 1e-30), 0.0)

    # 1. Exact reference Q*_exact
    sol_ex = _solve_quadratic_pro_dual(ex_lse_mu, ex_wq_lq, b_ex, W_ex, lam=lam, v_init=v_ex_init)
    # 2. Surrogate reference Q*_surr (RFF-MMD or Split-GL-CRPS)
    sol_sr = _solve_quadratic_pro_dual(sr_lse_mu, sr_wq_lq, b_sr, W_sr, lam=lam, v_init=v_sr_init)

    # 3. N=1 Exact Tempered posterior q_temp
    log_Z_temp = float(logsumexp(log_w_np + ell_temp))
    log_q_temp = ell_temp - log_Z_temp
    wq_temp = np.exp(log_w_np + log_q_temp)
    kl_temp_pi = float(np.sum(wq_temp * log_q_temp))

    wq_ex = sol_ex["wq_star"]
    log_q_ex = sol_ex["log_q_star"]
    wq_sr = sol_sr["wq_star"]
    log_q_sr = sol_sr["log_q_star"]

    m_ex = _extract_marginals_and_w1(wq_ex, g_shape, nodes_1d, w1_x_grids)
    m_sr = _extract_marginals_and_w1(wq_sr, g_shape, nodes_1d, w1_x_grids, F_ref_grids=m_ex["F_grids"])
    m_tp = _extract_marginals_and_w1(wq_temp, g_shape, nodes_1d, w1_x_grids, F_ref_grids=m_ex["F_grids"])

    w_star_A_exact = float(np.sum(wq_ex[in_A_mask]))
    w_star_A_surr = float(np.sum(wq_sr[in_A_mask]))
    w_temp_A = float(np.sum(wq_temp[in_A_mask]))

    F_obs_exact = Psi_grid_np.T @ wq_ex
    F_obs_surr = Psi_grid_np.T @ wq_sr
    F_obs_temp = Psi_grid_np.T @ wq_temp
    cov_90_exact = float(np.mean((F_obs_exact >= 0.05) & (F_obs_exact <= 0.95)))
    cov_90_surr = float(np.mean((F_obs_surr >= 0.05) & (F_obs_surr <= 0.95)))
    cov_90_temp = float(np.mean((F_obs_temp >= 0.05) & (F_obs_temp <= 0.95)))

    kl_surr_to_exact = float(np.sum(wq_sr * (log_q_sr - log_q_ex)))
    kl_exact_to_surr = float(np.sum(wq_ex * (log_q_ex - log_q_sr)))

    wq_pair_j = jnp.asarray(np.stack([wq_sr, wq_temp], axis=1), dtype=jnp.float64)
    mu_pair = np.asarray(ex_mu_batch(wq_pair_j), dtype=np.float64)
    mu_ex_of_surr = mu_pair[0]
    mu_ex_of_temp = mu_pair[1]
    V_surr_to_exact = 0.5 * float(np.sum(W_ex * ((mu_ex_of_surr - sol_ex["mu_star"]) ** 2)))
    V_temp_to_exact = 0.5 * float(np.sum(W_ex * ((mu_ex_of_temp - sol_ex["mu_star"]) ** 2)))
    L_exact_of_surr = 0.5 * float(np.sum(W_ex * ((mu_ex_of_surr - b_ex) ** 2)))
    L_exact_of_temp = 0.5 * float(np.sum(W_ex * ((mu_ex_of_temp - b_ex) ** 2)))

    payload: Dict[str, Any] = {
        "experiment": f"theoph_{score_name}",
        "score_name": score_name,
        "tier": tier_norm,
        "grid_type": grid_norm,
        "grid_shape": np.array(g_shape, dtype=np.int64),
        "n_gh": np.int64(g_shape[0]),
        "lam": np.float64(lam),
        "nodes_1d_0": np.asarray(nodes_1d[0], dtype=np.float64),
        "nodes_1d_1": np.asarray(nodes_1d[1], dtype=np.float64),
        "nodes_1d_2": np.asarray(nodes_1d[2], dtype=np.float64),
        "w_1d_0": np.asarray(w_1d[0], dtype=np.float64),
        "w_1d_1": np.asarray(w_1d[1], dtype=np.float64),
        "w_1d_2": np.asarray(w_1d[2], dtype=np.float64),
        "w1_x_grid_0": w1_x_grids[0],
        "w1_x_grid_1": w1_x_grids[1],
        "w1_x_grid_2": w1_x_grids[2],
        # Exact reference Q*_exact
        "mu_exact_star": sol_ex["mu_star"],
        "eta_exact_star": sol_ex["eta_star"],
        "A_eta_exact_star": np.float64(sol_ex["A_eta_star"]),
        "wq_exact_star": wq_ex,
        "log_q_exact_star": log_q_ex,
        "L_exact_star": np.float64(sol_ex["L_star"]),
        "kl_exact_star_pi": np.float64(sol_ex["kl_star_pi"]),
        "J_exact_star": np.float64(sol_ex["J_star"]),
        "gap_exact_final": np.float64(sol_ex["gap_final"]),
        "grad_inf_exact": np.float64(sol_ex["grad_inf"]),
        "w_star_A": np.float64(w_star_A_exact),
        "w_star_A_exact": np.float64(w_star_A_exact),
        "cov_90_exact": np.float64(cov_90_exact),
        "F_obs_exact": F_obs_exact,
        "p_ka_exact": m_ex["p_ka"],
        "p_ke_exact": m_ex["p_ke"],
        "p_V_exact": m_ex["p_V"],
        "F_star_grid_0": m_ex["F_grids"][0],
        "F_star_grid_1": m_ex["F_grids"][1],
        "F_star_grid_2": m_ex["F_grids"][2],
        # Surrogate reference Q*_surr (RFF-MMD / Grid-CRPS)
        "z_surr_star": sol_sr["z_star"],
        "eta_surr_star": sol_sr["eta_star"],
        "A_eta_surr_star": np.float64(sol_sr["A_eta_star"]),
        "wq_surr_star": wq_sr,
        "log_q_surr_star": log_q_sr,
        "L_surr_star": np.float64(sol_sr["L_star"]),
        "kl_surr_star_pi": np.float64(sol_sr["kl_star_pi"]),
        "J_surr_star": np.float64(sol_sr["J_star"]),
        "gap_surr_final": np.float64(sol_sr["gap_final"]),
        "grad_inf_surr": np.float64(sol_sr["grad_inf"]),
        "w_star_A_surr": np.float64(w_star_A_surr),
        "cov_90_surr": np.float64(cov_90_surr),
        "F_obs_surr": F_obs_surr,
        "p_ka_surr": m_sr["p_ka"],
        "p_ke_surr": m_sr["p_ke"],
        "p_V_surr": m_sr["p_V"],
        "F_surr_grid_0": m_sr["F_grids"][0],
        "F_surr_grid_1": m_sr["F_grids"][1],
        "F_surr_grid_2": m_sr["F_grids"][2],
        # Surrogate vs Exact approximation diagnostics
        "kl_surr_to_exact": np.float64(kl_surr_to_exact),
        "kl_exact_to_surr": np.float64(kl_exact_to_surr),
        "V_surr_to_exact": np.float64(V_surr_to_exact),
        "L_exact_of_surr": np.float64(L_exact_of_surr),
        "W1_surr_vs_exact_ka": np.float64(m_sr["W1_ka"]),
        "W1_surr_vs_exact_ke": np.float64(m_sr["W1_ke"]),
        "W1_surr_vs_exact_V": np.float64(m_sr["W1_V"]),
        "subpop_err_surr_vs_exact": np.float64(abs(w_star_A_surr - w_star_A_exact)),
        # N=1 Tempered Gibbs posterior q_temp
        "wq_temp": wq_temp,
        "log_q_temp": log_q_temp,
        "kl_temp_pi": np.float64(kl_temp_pi),
        "w_temp_A": np.float64(w_temp_A),
        "cov_90_temp": np.float64(cov_90_temp),
        "F_obs_temp": F_obs_temp,
        "p_ka_temp": m_tp["p_ka"],
        "p_ke_temp": m_tp["p_ke"],
        "p_V_temp": m_tp["p_V"],
        "V_temp_to_exact": np.float64(V_temp_to_exact),
        "L_exact_of_temp": np.float64(L_exact_of_temp),
        "W1_temp_vs_exact_ka": np.float64(m_tp["W1_ka"]),
        "W1_temp_vs_exact_ke": np.float64(m_tp["W1_ke"]),
        "W1_temp_vs_exact_V": np.float64(m_tp["W1_V"]),
        "solve_time_s": np.float64(time.perf_counter() - t0),
        **extra_meta,
    }
    saved = _attach_theoph_ref_lists(save_dataset(ref_path, payload))
    return saved, pre


# ---------------------------------------------------------------------------
# GPU-Scanned Batched Tilt Evaluator (Runtime Arguments — Zero Large Closures)
# ---------------------------------------------------------------------------

def _make_tilt_batch_jit(score_name: str, n1: int, n2: int, n3: int):
    @jax.jit
    def eval_mmd_batch(
        eta_b,
        C_chunks, lw_chunks, Psi_chunks, inA_chunks,
        lq_sr_chunks, wq_sr_chunks, lq_ex_chunks, wq_ex_chunks,
        i1_chunks, i2_chunks, i3_chunks,
        y_j, om_sr, dp_sr, om_ex, dp_ex,
    ):
        Bc = eta_b.shape[0]
        n, R_sr = om_sr.shape
        R_ex = om_ex.shape[0]
        ec = eta_b[:, :, :R_sr]
        es = eta_b[:, :, R_sr:]

        def pass1(lse_acc, inp):
            C_c, lw_c = inp
            cv, sv = _mmd_cos_sin_2d(C_c, y_j, om_sr, dp_sr)
            ell = jnp.einsum("bnr,knr->bk", cv, ec) + jnp.einsum("bnr,knr->bk", sv, es)
            return jnp.logaddexp(lse_acc, jax.nn.logsumexp(lw_c[:, None] + ell, axis=0)), None

        lse_b, _ = jax.lax.scan(
            pass1, jnp.full((Bc,), -jnp.inf, dtype=jnp.float64), (C_chunks, lw_chunks)
        )

        def pass2(carry, inp):
            (
                mc_sr, ms_sr, mc_ex, ms_ex,
                kf_sr, kr_sr, kf_ex, kr_ex,
                wA_acc, F_obs_acc, p_ka_acc, p_ke_acc, p_V_acc,
            ) = carry
            C_c, lw_c, Psi_c, inA_c, lqs_c, wqs_c, lqe_c, wqe_c, i1_c, i2_c, i3_c = inp

            cv_sr, sv_sr = _mmd_cos_sin_2d(C_c, y_j, om_sr, dp_sr)
            ell = jnp.einsum("bnr,knr->bk", cv_sr, ec) + jnp.einsum("bnr,knr->bk", sv_sr, es)
            lq_c = ell - lse_b[None, :]
            wq_c = jnp.exp(lw_c[:, None] + lq_c)

            mc_sr = mc_sr + jnp.einsum("bk,bnr->knr", wq_c, cv_sr)
            ms_sr = ms_sr + jnp.einsum("bk,bnr->knr", wq_c, sv_sr)

            cv_ex, sv_ex = _mmd_cos_sin_1d(C_c, y_j, om_ex, dp_ex)
            mc_ex = mc_ex + jnp.einsum("bk,bnr->knr", wq_c, cv_ex)
            ms_ex = ms_ex + jnp.einsum("bk,bnr->knr", wq_c, sv_ex)

            kf_sr = kf_sr + jnp.sum(wq_c * (lq_c - lqs_c[:, None]), axis=0)
            kr_sr = kr_sr + jnp.sum(wqs_c[:, None] * (lqs_c[:, None] - lq_c), axis=0)
            kf_ex = kf_ex + jnp.sum(wq_c * (lq_c - lqe_c[:, None]), axis=0)
            kr_ex = kr_ex + jnp.sum(wqe_c[:, None] * (lqe_c[:, None] - lq_c), axis=0)
            wA_acc = wA_acc + jnp.sum(wq_c * inA_c[:, None], axis=0)
            F_obs_acc = F_obs_acc + (Psi_c.T @ wq_c)
            p_ka_acc = p_ka_acc.at[i1_c].add(wq_c)
            p_ke_acc = p_ke_acc.at[i2_c].add(wq_c)
            p_V_acc = p_V_acc.at[i3_c].add(wq_c)
            return (
                mc_sr, ms_sr, mc_ex, ms_ex,
                kf_sr, kr_sr, kf_ex, kr_ex,
                wA_acc, F_obs_acc, p_ka_acc, p_ke_acc, p_V_acc,
            ), None

        init2 = (
            jnp.zeros((Bc, n, R_sr), dtype=jnp.float64),
            jnp.zeros((Bc, n, R_sr), dtype=jnp.float64),
            jnp.zeros((Bc, n, R_ex), dtype=jnp.float64),
            jnp.zeros((Bc, n, R_ex), dtype=jnp.float64),
            jnp.zeros((Bc,), dtype=jnp.float64),
            jnp.zeros((Bc,), dtype=jnp.float64),
            jnp.zeros((Bc,), dtype=jnp.float64),
            jnp.zeros((Bc,), dtype=jnp.float64),
            jnp.zeros((Bc,), dtype=jnp.float64),
            jnp.zeros((n, Bc), dtype=jnp.float64),
            jnp.zeros((n1, Bc), dtype=jnp.float64),
            jnp.zeros((n2, Bc), dtype=jnp.float64),
            jnp.zeros((n3, Bc), dtype=jnp.float64),
        )
        (
            mc_sr, ms_sr, mc_ex, ms_ex,
            kf_sr, kr_sr, kf_ex, kr_ex,
            wA_acc, F_obs_acc, p_ka_acc, p_ke_acc, p_V_acc,
        ), _ = jax.lax.scan(
            pass2,
            init2,
            (
                C_chunks, lw_chunks, Psi_chunks, inA_chunks,
                lq_sr_chunks, wq_sr_chunks, lq_ex_chunks, wq_ex_chunks,
                i1_chunks, i2_chunks, i3_chunks,
            ),
        )
        return (
            lse_b,
            jnp.concatenate([mc_sr, ms_sr], axis=-1),
            jnp.concatenate([mc_ex, ms_ex], axis=-1),
            kf_sr, kr_sr, kf_ex, kr_ex,
            wA_acc, F_obs_acc, p_ka_acc, p_ke_acc, p_V_acc,
        )

    @jax.jit
    def eval_crps_batch(
        eta_b,
        C_chunks, lw_chunks, Psi_chunks, inA_chunks,
        lq_sr_chunks, wq_sr_chunks, lq_ex_chunks, wq_ex_chunks,
        i1_chunks, i2_chunks, i3_chunks,
        u_sr, u_ex, inv_sig,
    ):
        Bc = eta_b.shape[0]
        n, M_sr = u_sr.shape
        M_ex = u_ex.shape[1]

        def pass1(lse_acc, inp):
            C_c, lw_c = inp
            F_c = jax.scipy.special.ndtr((u_sr[None, :, :] - C_c[:, :, None]) * inv_sig)
            ell = jnp.einsum("bnm,knm->bk", F_c, eta_b)
            return jnp.logaddexp(lse_acc, jax.nn.logsumexp(lw_c[:, None] + ell, axis=0)), None

        lse_b, _ = jax.lax.scan(
            pass1, jnp.full((Bc,), -jnp.inf, dtype=jnp.float64), (C_chunks, lw_chunks)
        )

        def pass2(carry, inp):
            (
                mu_sr, mu_ex,
                kf_sr, kr_sr, kf_ex, kr_ex,
                wA_acc, F_obs_acc, p_ka_acc, p_ke_acc, p_V_acc,
            ) = carry
            C_c, lw_c, Psi_c, inA_c, lqs_c, wqs_c, lqe_c, wqe_c, i1_c, i2_c, i3_c = inp

            F_sr = jax.scipy.special.ndtr((u_sr[None, :, :] - C_c[:, :, None]) * inv_sig)
            ell = jnp.einsum("bnm,knm->bk", F_sr, eta_b)
            lq_c = ell - lse_b[None, :]
            wq_c = jnp.exp(lw_c[:, None] + lq_c)

            mu_sr = mu_sr + jnp.einsum("bk,bnm->knm", wq_c, F_sr)
            F_ex = jax.scipy.special.ndtr((u_ex[None, :, :] - C_c[:, :, None]) * inv_sig)
            mu_ex = mu_ex + jnp.einsum("bk,bnm->knm", wq_c, F_ex)

            kf_sr = kf_sr + jnp.sum(wq_c * (lq_c - lqs_c[:, None]), axis=0)
            kr_sr = kr_sr + jnp.sum(wqs_c[:, None] * (lqs_c[:, None] - lq_c), axis=0)
            kf_ex = kf_ex + jnp.sum(wq_c * (lq_c - lqe_c[:, None]), axis=0)
            kr_ex = kr_ex + jnp.sum(wqe_c[:, None] * (lqe_c[:, None] - lq_c), axis=0)
            wA_acc = wA_acc + jnp.sum(wq_c * inA_c[:, None], axis=0)
            F_obs_acc = F_obs_acc + (Psi_c.T @ wq_c)
            p_ka_acc = p_ka_acc.at[i1_c].add(wq_c)
            p_ke_acc = p_ke_acc.at[i2_c].add(wq_c)
            p_V_acc = p_V_acc.at[i3_c].add(wq_c)
            return (
                mu_sr, mu_ex,
                kf_sr, kr_sr, kf_ex, kr_ex,
                wA_acc, F_obs_acc, p_ka_acc, p_ke_acc, p_V_acc,
            ), None

        init2 = (
            jnp.zeros((Bc, n, M_sr), dtype=jnp.float64),
            jnp.zeros((Bc, n, M_ex), dtype=jnp.float64),
            jnp.zeros((Bc,), dtype=jnp.float64),
            jnp.zeros((Bc,), dtype=jnp.float64),
            jnp.zeros((Bc,), dtype=jnp.float64),
            jnp.zeros((Bc,), dtype=jnp.float64),
            jnp.zeros((Bc,), dtype=jnp.float64),
            jnp.zeros((n, Bc), dtype=jnp.float64),
            jnp.zeros((n1, Bc), dtype=jnp.float64),
            jnp.zeros((n2, Bc), dtype=jnp.float64),
            jnp.zeros((n3, Bc), dtype=jnp.float64),
        )
        out2, _ = jax.lax.scan(
            pass2,
            init2,
            (
                C_chunks, lw_chunks, Psi_chunks, inA_chunks,
                lq_sr_chunks, wq_sr_chunks, lq_ex_chunks, wq_ex_chunks,
                i1_chunks, i2_chunks, i3_chunks,
            ),
        )
        return (lse_b,) + out2

    return eval_mmd_batch if score_name == "mmd" else eval_crps_batch


_TILT_JIT_CACHE: Dict[Tuple[Any, ...], Any] = {}
_GPU_GRID_CACHE: Dict[Tuple[Any, ...], Any] = {}


def clear_gpu_ref_cache() -> None:
    """Release cached GPU 3D-grid arrays when switching between tiers."""
    _GPU_GRID_CACHE.clear()
    _CLOUD_FN_CACHE.clear()


def _get_gpu_grid_arrays(pre: Dict[str, Any], ref: Dict[str, Any]):
    """Cache GPU copies of the 3D grid arrays (shared across MMD & CRPS for the same tier)."""
    key_pre = id(pre)
    key_ref = id(ref)
    g_shape = tuple(int(x) for x in ref["grid_shape"])
    n1, n2, n3 = g_shape
    G = n1 * n2 * n3
    n = pre["C_grid"].shape[1]
    slice_size = n2 * n3
    chunk_g = _pick_chunk_g(slice_size, max_chunk=1600)
    n_chunks = G // chunk_g

    if ("pre", key_pre) not in _GPU_GRID_CACHE:
        # Keep only one tier's base grid on GPU at a time (~3 GB)
        for k in list(_GPU_GRID_CACHE.keys()):
            if k[0] == "pre":
                del _GPU_GRID_CACHE[k]
        idx_flat = np.arange(G, dtype=np.int64)
        rem = idx_flat % slice_size
        _GPU_GRID_CACHE[("pre", key_pre)] = (
            jnp.asarray(pre["C_grid"], dtype=jnp.float64).reshape(n_chunks, chunk_g, n),
            jnp.asarray(pre["log_w"], dtype=jnp.float64).reshape(n_chunks, chunk_g),
            jnp.asarray(pre["Psi_grid"], dtype=jnp.float64).reshape(n_chunks, chunk_g, n),
            jnp.asarray(pre["in_A_mask"], dtype=jnp.float64).reshape(n_chunks, chunk_g),
            jnp.asarray((idx_flat // slice_size).reshape(n_chunks, chunk_g)),
            jnp.asarray((rem // n3).reshape(n_chunks, chunk_g)),
            jnp.asarray((rem % n3).reshape(n_chunks, chunk_g)),
        )
    if ("ref", key_ref) not in _GPU_GRID_CACHE:
        _GPU_GRID_CACHE[("ref", key_ref)] = (
            jnp.asarray(ref["log_q_surr_star"], dtype=jnp.float64).reshape(n_chunks, chunk_g),
            jnp.asarray(ref["wq_surr_star"], dtype=jnp.float64).reshape(n_chunks, chunk_g),
            jnp.asarray(ref["log_q_exact_star"], dtype=jnp.float64).reshape(n_chunks, chunk_g),
            jnp.asarray(ref["wq_exact_star"], dtype=jnp.float64).reshape(n_chunks, chunk_g),
        )
    return _GPU_GRID_CACHE[("pre", key_pre)], _GPU_GRID_CACHE[("ref", key_ref)]


def evaluate_score_tilts_batched(
    z_batch: np.ndarray,
    score: TheophRFFMMDScore | TheophGridCRPSScore,
    ref: Dict[str, Any],
    pre: Dict[str, Any],
) -> List[Dict[str, float]]:
    """Batch-evaluate exact 3D quadrature metrics for B surrogate tilts Q_{z_b}
    against BOTH Q*_surr (exact duality gap G_bar, V_surr, S_surr) AND Q*_exact
    (V_exact, S_exact, W1_ka/ke/V, subpop_wt_err, cov_90, exact score).
    """
    z_arr = np.asarray(z_batch, dtype=np.float64)
    B = z_arr.shape[0]
    lam = float(score.lam)
    g_shape = tuple(int(x) for x in ref["grid_shape"])
    n1, n2, n3 = g_shape
    nodes_1d = ref["nodes_1d"]

    w1_x_grids = [ref["w1_x_grid_0"], ref["w1_x_grid_1"], ref["w1_x_grid_2"]]
    F_exact_grids = [ref["F_star_grid_0"], ref["F_star_grid_1"], ref["F_star_grid_2"]]
    F_surr_grids = [ref["F_surr_grid_0"], ref["F_surr_grid_1"], ref["F_surr_grid_2"]]

    z_surr_star = ref["z_surr_star"]
    mu_exact_star = ref["mu_exact_star"]
    J_surr_star = float(ref["J_surr_star"])
    J_exact_star = float(ref["J_exact_star"])
    w_star_A_exact = float(ref["w_star_A_exact"])
    w_star_A_surr = float(ref["w_star_A_surr"])

    W_sr = score.W_diag_np
    b_sr = score.target_b_np
    W_ex = ref["W_diag_exact"]
    b_ex = ref["target_b_exact"]

    eta_batch_np = -(lam * W_sr[None, :, :]) * (z_arr - b_sr[None, :, :])

    jit_key = (score.score_name, n1, n2, n3)
    if jit_key not in _TILT_JIT_CACHE:
        _TILT_JIT_CACHE[jit_key] = _make_tilt_batch_jit(score.score_name, n1, n2, n3)
    eval_fn = _TILT_JIT_CACHE[jit_key]

    (
        C_chunks, lw_chunks, Psi_chunks, inA_chunks, i1_chunks, i2_chunks, i3_chunks
    ), (
        lq_sr_chunks, wq_sr_chunks, lq_ex_chunks, wq_ex_chunks
    ) = _get_gpu_grid_arrays(pre, ref)

    if score.score_name == "mmd":
        score_args = (
            jnp.asarray(score.model.y, dtype=jnp.float64),
            jnp.asarray(score.omegas_np, dtype=jnp.float64),
            jnp.asarray(score.damp_np, dtype=jnp.float64),
            jnp.asarray(ref["om_exact"], dtype=jnp.float64),
            jnp.asarray(ref["damp_exact"], dtype=jnp.float64),
        )
    else:
        score_args = (
            jnp.asarray(score.u_grid_np, dtype=jnp.float64),
            jnp.asarray(ref["u_exact"], dtype=jnp.float64),
            jnp.float64(1.0 / float(score.sigma)),
        )

    max_b = 25
    results: List[Dict[str, float]] = []

    for b_start in range(0, B, max_b):
        b_end = min(b_start + max_b, B)
        Bc = b_end - b_start
        eta_c = jnp.asarray(eta_batch_np[b_start:b_end], dtype=jnp.float64)
        (
            lse_j, mu_sr_j, mu_ex_j,
            kf_sr_j, kr_sr_j, kf_ex_j, kr_ex_j,
            wA_j, F_obs_j, p_ka_j, p_ke_j, p_V_j,
        ) = eval_fn(
            eta_c,
            C_chunks, lw_chunks, Psi_chunks, inA_chunks,
            lq_sr_chunks, wq_sr_chunks, lq_ex_chunks, wq_ex_chunks,
            i1_chunks, i2_chunks, i3_chunks,
            *score_args,
        )

        lse_c = np.asarray(lse_j, dtype=np.float64)
        mu_sr_acc = np.asarray(mu_sr_j, dtype=np.float64)
        mu_ex_acc = np.asarray(mu_ex_j, dtype=np.float64)
        kl_fwd_sr = np.asarray(kf_sr_j, dtype=np.float64)
        kl_rev_sr = np.asarray(kr_sr_j, dtype=np.float64)
        kl_fwd_ex = np.asarray(kf_ex_j, dtype=np.float64)
        kl_rev_ex = np.asarray(kr_ex_j, dtype=np.float64)
        wA_acc = np.asarray(wA_j, dtype=np.float64)
        F_obs_acc = np.asarray(F_obs_j, dtype=np.float64)
        p_ka_acc = np.asarray(p_ka_j, dtype=np.float64).T
        p_ke_acc = np.asarray(p_ke_j, dtype=np.float64).T
        p_V_acc = np.asarray(p_V_j, dtype=np.float64).T

        for local_i in range(Bc):
            idx = b_start + local_i
            z_b = z_arr[idx]
            eta_b = eta_batch_np[idx]
            mu_sr_b = mu_sr_acc[local_i]
            mu_ex_b = mu_ex_acc[local_i]

            V_surr = 0.5 * float(np.sum(W_sr * ((z_b - z_surr_star) ** 2)))
            G_bar = 0.5 * float(np.sum(W_sr * ((mu_sr_b - z_b) ** 2)))
            G_val = float(lam * G_bar)
            L_sr_mu = 0.5 * float(np.sum(W_sr * ((mu_sr_b - b_sr) ** 2)))
            kl_z_pi = float(np.sum(eta_b * mu_sr_b) - lse_c[local_i])
            J_sr_z = float(lam * L_sr_mu + kl_z_pi)
            J_gap_surr = float(J_sr_z - J_surr_star)
            kf_sr = float(kl_fwd_sr[local_i])
            kr_sr = float(kl_rev_sr[local_i])
            S_surr = max(kf_sr, kr_sr, J_gap_surr)

            V_exact = 0.5 * float(np.sum(W_ex * ((mu_ex_b - mu_exact_star) ** 2)))
            L_ex_mu = 0.5 * float(np.sum(W_ex * ((mu_ex_b - b_ex) ** 2)))
            J_ex_z = float(lam * L_ex_mu + kl_z_pi)
            J_gap_exact = float(J_ex_z - J_exact_star)
            kf_ex = float(kl_fwd_ex[local_i])
            kr_ex = float(kl_rev_ex[local_i])
            S_exact = max(kf_ex, kr_ex, J_gap_exact)

            F_b = [
                _theoph_gl_marginal_cdf_on_grid(nodes_1d[0], p_ka_acc[local_i], w1_x_grids[0]),
                _theoph_gl_marginal_cdf_on_grid(nodes_1d[1], p_ke_acc[local_i], w1_x_grids[1]),
                _theoph_gl_marginal_cdf_on_grid(nodes_1d[2], p_V_acc[local_i], w1_x_grids[2]),
            ]
            w1_ex = [
                float(np.trapezoid(np.abs(F_b[j] - F_exact_grids[j]), w1_x_grids[j]))
                for j in range(3)
            ]
            w1_sr = [
                float(np.trapezoid(np.abs(F_b[j] - F_surr_grids[j]), w1_x_grids[j]))
                for j in range(3)
            ]

            tmA = float(wA_acc[local_i])
            F_obs_b = F_obs_acc[:, local_i]
            cov_90 = float(np.mean((F_obs_b >= 0.05) & (F_obs_b <= 0.95)))

            results.append(
                {
                    "V": V_exact,
                    "V_exact": V_exact,
                    "V_surr": V_surr,
                    "G_bar": G_bar,
                    "G": G_val,
                    "S": S_exact,
                    "S_exact": S_exact,
                    "S_surr": S_surr,
                    "kl_fwd": kf_ex,
                    "kl_rev": kr_ex,
                    "J_gap": J_gap_exact,
                    "kl_fwd_surr": kf_sr,
                    "kl_rev_surr": kr_sr,
                    "J_gap_surr": J_gap_surr,
                    "W1_ka": w1_ex[0],
                    "W1_ke": w1_ex[1],
                    "W1_V": w1_ex[2],
                    "W1_surr_ka": w1_sr[0],
                    "W1_surr_ke": w1_sr[1],
                    "W1_surr_V": w1_sr[2],
                    "subpop_wt_err": abs(tmA - w_star_A_exact),
                    "subpop_wt_err_surr": abs(tmA - w_star_A_surr),
                    "tilt_mass_A": tmA,
                    "cov_90": cov_90,
                    "score_exact": L_ex_mu,
                    "score_surr": L_sr_mu,
                }
            )
    return results


# ---------------------------------------------------------------------------
# Batched Cloud Metric Evaluator (for Exact-MMD / Exact-CRPS WGF & 2026-HMC-MEADS)
# ---------------------------------------------------------------------------

_CLOUD_FN_CACHE: Dict[Tuple[Any, ...], Any] = {}


def _get_cloud_exact_mu_fn(score: TheophRFFMMDScore | TheophGridCRPSScore, ref: Dict[str, Any]):
    key = ("cloud_ex", id(score), id(ref))
    if key in _CLOUD_FN_CACHE:
        return _CLOUD_FN_CACHE[key]
    model = score.model
    y_j = jnp.asarray(model.y, dtype=jnp.float64)
    inv_sig = jnp.float64(1.0 / float(score.sigma))

    if score.score_name == "mmd":
        om_j = jnp.asarray(ref["om_exact"], dtype=jnp.float64)
        damp_j = jnp.asarray(ref["damp_exact"], dtype=jnp.float64)

        @jax.jit
        def chunk_fn(th_c: jnp.ndarray, om_a: jnp.ndarray, dp_a: jnp.ndarray) -> Tuple[jnp.ndarray, jnp.ndarray]:
            c_pred = jax.vmap(model.predict_conc)(th_c)
            psi_sum = jnp.sum(jax.scipy.special.ndtr((y_j[None, :] - c_pred) * inv_sig), axis=0)
            arg = (c_pred - y_j[None, :])[:, :, None] * om_a[None, None, :]
            mu_c = jnp.sum(jnp.cos(arg) * dp_a[None, None, :], axis=0)
            mu_s = jnp.sum(jnp.sin(arg) * dp_a[None, None, :], axis=0)
            return psi_sum, jnp.concatenate([mu_c, mu_s], axis=-1)

        fn = lambda th_c: chunk_fn(th_c, om_j, damp_j)
    else:
        u_ex_j = jnp.asarray(ref["u_exact"], dtype=jnp.float64)

        @jax.jit
        def chunk_fn(th_c: jnp.ndarray, u_a: jnp.ndarray) -> Tuple[jnp.ndarray, jnp.ndarray]:
            c_pred = jax.vmap(model.predict_conc)(th_c)
            psi_sum = jnp.sum(jax.scipy.special.ndtr((y_j[None, :] - c_pred) * inv_sig), axis=0)
            F_c = jax.scipy.special.ndtr((u_a[None, :, :] - c_pred[:, :, None]) * inv_sig)
            return psi_sum, jnp.sum(F_c, axis=0)

        fn = lambda th_c: chunk_fn(th_c, u_ex_j)

    _CLOUD_FN_CACHE[key] = fn
    return fn


def evaluate_score_clouds_batched(
    clouds: np.ndarray,
    score: TheophRFFMMDScore | TheophGridCRPSScore,
    ref: Dict[str, Any],
    max_eval_pts: int = 16384,
) -> List[Dict[str, float]]:
    """Batch-evaluate exact metrics against Q*_exact for empirical particle clouds
    (WGF and 2026-HMC-MEADS trailing-half pooled trajectories).
    """
    pts = np.asarray(clouds, dtype=np.float64)
    S_seeds, M, _ = pts.shape
    w1_x_grids = [ref["w1_x_grid_0"], ref["w1_x_grid_1"], ref["w1_x_grid_2"]]
    F_exact_grids = [ref["F_star_grid_0"], ref["F_star_grid_1"], ref["F_star_grid_2"]]
    w_star_A_exact = float(ref["w_star_A_exact"])
    mu_exact_star = ref["mu_exact_star"]
    W_ex = ref["W_diag_exact"]
    b_ex = ref["target_b_exact"]

    chunk_fn = _get_cloud_exact_mu_fn(score, ref)

    if M > max_eval_pts:
        thin_idx = np.linspace(0, M - 1, max_eval_pts, dtype=np.int64)
        pts_ev = pts[:, thin_idx, :]
    else:
        pts_ev = pts
    M_ev = pts_ev.shape[1]
    chunk_m = 1024

    results: List[Dict[str, float]] = []
    for s in range(S_seeds):
        th_s = pts[s]
        w_hat_A = float(np.mean(th_s[:, 0] > THRESH_A))
        subpop_err = abs(w_hat_A - w_star_A_exact)

        w1_vals = []
        for j in range(3):
            pts_sorted = np.sort(th_s[:, j])
            F_cloud_j = np.searchsorted(pts_sorted, w1_x_grids[j], side="right").astype(np.float64) / float(M)
            w1_vals.append(float(np.trapezoid(np.abs(F_cloud_j - F_exact_grids[j]), w1_x_grids[j])))

        psi_sum = np.zeros(score.n, dtype=np.float64)
        mu_ex_sum = np.zeros(b_ex.shape, dtype=np.float64)
        for start in range(0, M_ev, chunk_m):
            end = min(start + chunk_m, M_ev)
            th_c = jnp.asarray(pts_ev[s, start:end, :], dtype=jnp.float64)
            ps_c, ms_c = chunk_fn(th_c)
            psi_sum += np.asarray(ps_c, dtype=np.float64)
            mu_ex_sum += np.asarray(ms_c, dtype=np.float64)

        F_obs = psi_sum / float(M_ev)
        cov_90 = float(np.mean((F_obs >= 0.05) & (F_obs <= 0.95)))
        mu_ex_hat = mu_ex_sum / float(M_ev)

        V_exact = 0.5 * float(np.sum(W_ex * ((mu_ex_hat - mu_exact_star) ** 2)))
        score_exact = 0.5 * float(np.sum(W_ex * ((mu_ex_hat - b_ex) ** 2)))

        results.append(
            {
                "V": V_exact,
                "V_exact": V_exact,
                "V_surr": float("nan"),
                "G_bar": float("nan"),
                "G": float("nan"),
                "S": float("nan"),
                "S_exact": float("nan"),
                "S_surr": float("nan"),
                "kl_fwd": float("nan"),
                "kl_rev": float("nan"),
                "J_gap": float("nan"),
                "kl_fwd_surr": float("nan"),
                "kl_rev_surr": float("nan"),
                "J_gap_surr": float("nan"),
                "W1_ka": w1_vals[0],
                "W1_ke": w1_vals[1],
                "W1_V": w1_vals[2],
                "W1_surr_ka": float("nan"),
                "W1_surr_ke": float("nan"),
                "W1_surr_V": float("nan"),
                "subpop_wt_err": subpop_err,
                "subpop_wt_err_surr": float("nan"),
                "tilt_mass_A": float("nan"),
                "bank_frac_A": w_hat_A,
                "cov_90": cov_90,
                "score_exact": score_exact,
                "score_surr": float("nan"),
            }
        )
    return results
