"""Sinogram-space Gaussian Process (`GP-Sinogram`) and Predictively Oriented
Gaussian Process (`PrO-GP`, Lau, Knoblauch & Sharrock, 2026, arXiv:2610.03201)
baselines plus the exact Poisson-augmentation EFP cross-check (Section 2.2).

All operations run in strict IEEE float64.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import time
from typing import Dict, List, Optional, Tuple

import pro_efp.config  # noqa: F401
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
from scipy.optimize import minimize

from pro_efp.tomography.model import TomographyDataset, TomographyModel, dct2_ortho


# ---------------------------------------------------------------------------
# Parallel-Beam Symmetrized Sinogram Kernel (Section 2.2 Step 2)
# ---------------------------------------------------------------------------


def sinogram_kernel_np(
    X1: np.ndarray,
    X2: np.ndarray,
    amp: float,
    ell_a: float,
    ell_r: float,
    symmetrize: bool = True,
) -> np.ndarray:
    """Compute k(x, x') = k0(x, x') + k0(x, R x') with R(alpha, r) = (alpha+pi, -r)."""
    a1, r1 = X1[:, 0:1], X1[:, 1:2]
    a2, r2 = X2[None, :, 0], X2[None, :, 1]
    a2_sq = amp * amp
    inv_la2 = 1.0 / (ell_a * ell_a)
    inv_2lr2 = 0.5 / (ell_r * ell_r)

    k1 = a2_sq * np.exp(-2.0 * (np.sin(0.5 * (a1 - a2)) ** 2) * inv_la2) * np.exp(
        -((r1 - r2) ** 2) * inv_2lr2
    )
    if not symmetrize:
        return k1
    k2 = a2_sq * np.exp(-2.0 * (np.sin(0.5 * (a1 - (a2 + math.pi))) ** 2) * inv_la2) * np.exp(
        -((r1 + r2) ** 2) * inv_2lr2
    )
    return k1 + k2


# ---------------------------------------------------------------------------
# Closed-Form GP-Sinogram Baseline (Section 2.2 Step 3)
# ---------------------------------------------------------------------------


@dataclass
class GPSinogramResult:
    amp: float
    ell_a: float
    ell_r: float
    sigma_gp: float
    m0: float
    jitter: float
    symmetrize: bool
    # Predictive mean and total std at val/test rays: shape (J,)
    mu_val: np.ndarray
    std_val: np.ndarray
    mu_test: np.ndarray
    std_test: np.ndarray
    # Cached Cholesky & prediction weights for PrO-GP
    L_prior: np.ndarray        # (J_tr, J_tr) lower Cholesky of G = k(X, X) + jitter*I
    b_val: np.ndarray          # (J_tr, J_val) = G^{-1} k(X, X_val)
    s_val: np.ndarray          # (J_val,) conditional prior variance at val
    b_test: np.ndarray         # (J_tr, J_test) = G^{-1} k(X, X_test)
    s_test: np.ndarray         # (J_test,) conditional prior variance at test
    wall_time: float
    # Optional ray-dependent prior means (used by Radon-induced linear GP)
    m0_tr: Optional[np.ndarray] = None    # (J_tr,)
    m0_val: Optional[np.ndarray] = None   # (J_val,)
    m0_test: Optional[np.ndarray] = None  # (J_test,)


def fit_gp_radon_linear(
    model: TomographyModel,
    dataset: TomographyDataset,
    jitter_rel: float = 1e-6,
) -> GPSinogramResult:
    """Exact conjugate linear Radon-induced GP matching `forward_mode='linear_signed'`.

    Prior: theta ~ N(0, C_0), F = mu0 * W @ (1 + theta) ~ N(mu0 * W @ 1, mu0^2 W C_0 W^T).
    Allows PrO-GP Replica-Gibbs to use the EXACT same Radon geometry W and Matern prior C_0
    as EFP-GHMC (differing only in dropping nonlinear exp(theta) positivity, or 100% identical
    to `forward_mode='linear_signed'`).
    """
    t0 = time.perf_counter()
    M = model.M
    y_tr = dataset.y_train  # (S, J_tr)
    S, J = y_tr.shape
    sqrt_lam = np.asarray(model.sqrt_lam, dtype=np.float64)

    @jax.jit
    def _rows_to_L_T(rows_2d: jnp.ndarray) -> jnp.ndarray:
        return float(M) * jnp.asarray(sqrt_lam, dtype=jnp.float64)[None, :, :] * dct2_ortho(rows_2d)

    def _build_B(W_csr) -> np.ndarray:
        J_cur = W_csr.shape[0]
        B = np.empty((J_cur, M * M), dtype=np.float64)
        batch = 128
        for s in range(0, J_cur, batch):
            e = min(J_cur, s + batch)
            dense = W_csr[s:e].toarray().reshape((e - s, M, M))
            out = np.asarray(_rows_to_L_T(jnp.asarray(dense, dtype=jnp.float64)))
            B[s:e] = out.reshape((e - s, M * M))
        return model.mu0 * B

    B_tr = _build_B(model.W_train_csr)
    B_va = _build_B(model.W_val_csr)
    B_te = _build_B(model.W_test_csr)

    m0_tr = model.mu0 * np.asarray(model.W_train_csr.sum(axis=1)).ravel()
    m0_va = model.mu0 * np.asarray(model.W_val_csr.sum(axis=1)).ravel()
    m0_te = model.mu0 * np.asarray(model.W_test_csr.sum(axis=1)).ravel()

    G_base = B_tr @ B_tr.T
    G_base = 0.5 * (G_base + G_base.T)
    diag_scale = max(float(np.mean(np.diag(G_base))), 1e-8)

    ybar = np.mean(y_tr, axis=0)
    ss = float(np.sum((y_tr - ybar[None, :]) ** 2))
    diff = ybar - m0_tr

    # Optimize noise sigma_gp (and optional prior scale a=1 fixed to exact Matern prior)
    def _neg_mll_sig(log_sig: np.ndarray) -> float:
        sgp = float(np.exp(np.clip(log_sig[0], -10.0, 2.0)))
        jit = max(jitter_rel * diag_scale, 1e-10)
        C = G_base + (sgp * sgp / float(S) + jit) * np.eye(J, dtype=np.float64)
        try:
            L = np.linalg.cholesky(C)
        except np.linalg.LinAlgError:
            return 1e12
        sol = np.linalg.solve(L, diff)
        logdet = 2.0 * float(np.sum(np.log(np.diag(L))))
        ll_bar = -0.5 * (float(np.dot(sol, sol)) + logdet + J * math.log(2.0 * math.pi))
        ll_rep = (
            -0.5 * J * (S - 1) * math.log(2.0 * math.pi * sgp * sgp)
            - 0.5 * J * math.log(float(S))
            - ss / (2.0 * sgp * sgp)
        )
        return -(ll_bar + ll_rep)

    res = minimize(
        _neg_mll_sig,
        np.array([math.log(max(dataset.sigma, 0.01))]),
        method="L-BFGS-B",
        bounds=[(math.log(1e-4), math.log(2.0))],
    )
    sgp = float(np.exp(res.x[0]))
    jit = max(jitter_rel * diag_scale, 1e-10)

    G_jit = G_base + jit * np.eye(J, dtype=np.float64)
    L_prior = np.linalg.cholesky(G_jit)
    A_mat = G_jit + (sgp * sgp / float(S)) * np.eye(J, dtype=np.float64)
    L_A = np.linalg.cholesky(A_mat)

    def _predict_radon(B_star: np.ndarray, m0_star: np.ndarray):
        K_xs = B_tr @ B_star.T
        K_ss = np.sum(B_star * B_star, axis=1)
        alpha = np.linalg.solve(L_A.T, np.linalg.solve(L_A, diff))
        mu = m0_star + K_xs.T @ alpha
        v_A = np.linalg.solve(L_A, K_xs)
        var = np.maximum(K_ss - np.sum(v_A * v_A, axis=0), 0.0) + sgp * sgp
        v_G = np.linalg.solve(L_prior, K_xs)
        b_star = np.linalg.solve(L_prior.T, v_G)
        s_star = np.maximum(K_ss - np.sum(v_G * v_G, axis=0), 0.0)
        return mu, np.sqrt(var), b_star, s_star

    mu_va, std_va, b_va, s_va = _predict_radon(B_va, m0_va)
    mu_te, std_te, b_te, s_te = _predict_radon(B_te, m0_te)
    wall = time.perf_counter() - t0

    return GPSinogramResult(
        amp=1.0,
        ell_a=0.0,
        ell_r=0.0,
        sigma_gp=sgp,
        m0=float(np.mean(m0_tr)),
        jitter=float(jit),
        symmetrize=False,
        mu_val=mu_va,
        std_val=std_va,
        mu_test=mu_te,
        std_test=std_te,
        L_prior=L_prior,
        b_val=b_va,
        s_val=s_va,
        b_test=b_te,
        s_test=s_te,
        wall_time=wall,
        m0_tr=m0_tr,
        m0_val=m0_va,
        m0_test=m0_te,
    )


def fit_gp_sinogram(
    dataset: TomographyDataset,
    symmetrize: bool = True,
    jitter_rel: float = 1e-7,
) -> GPSinogramResult:
    """Maximize exact closed-form replicate marginal likelihood (Section 2.2 Step 3)."""
    t0 = time.perf_counter()
    y_tr = dataset.y_train  # (S, J)
    S, J = y_tr.shape
    X_tr = dataset.x_train
    X_va = dataset.x_val
    X_te = dataset.x_test

    m0 = float(np.mean(y_tr))
    ybar = np.mean(y_tr, axis=0)
    ss = float(np.sum((y_tr - ybar[None, :]) ** 2))
    diff = ybar - m0

    def _neg_mll(log_params: np.ndarray) -> float:
        amp, la, lr, sgp = np.exp(np.clip(log_params, -10.0, 4.0))
        G = sinogram_kernel_np(X_tr, X_tr, amp, la, lr, symmetrize=symmetrize)
        jit = max(jitter_rel * amp * amp, 1e-10)
        C = G + (sgp * sgp / float(S) + jit) * np.eye(J, dtype=np.float64)
        try:
            L = np.linalg.cholesky(C)
        except np.linalg.LinAlgError:
            return 1e12
        sol = np.linalg.solve(L, diff)
        logdet = 2.0 * float(np.sum(np.log(np.diag(L))))
        ll_bar = -0.5 * (float(np.dot(sol, sol)) + logdet + J * math.log(2.0 * math.pi))
        ll_rep = (
            -0.5 * J * (S - 1) * math.log(2.0 * math.pi * sgp * sgp)
            - 0.5 * J * math.log(float(S))
            - ss / (2.0 * sgp * sgp)
        )
        return -(ll_bar + ll_rep)

    # Multi-start Nelder-Mead / L-BFGS-B for robust global optimum
    best_res = None
    inits = [
        np.log([0.10, 0.30, 0.12, max(dataset.sigma, 0.02)]),
        np.log([0.15, 0.60, 0.20, max(dataset.sigma * 1.5, 0.03)]),
    ]
    bounds = [(math.log(1e-3), math.log(2.0)), (math.log(0.03), math.log(5.0)),
              (math.log(0.02), math.log(2.0)), (math.log(1e-3), math.log(1.0))]
    for x0 in inits:
        res = minimize(_neg_mll, x0, method="L-BFGS-B", bounds=bounds, options={"maxiter": 200})
        if best_res is None or res.fun < best_res.fun:
            best_res = res

    amp, la, lr, sgp = np.exp(best_res.x)
    jit = max(jitter_rel * amp * amp, 1e-10)

    G = sinogram_kernel_np(X_tr, X_tr, amp, la, lr, symmetrize=symmetrize)
    G_jit = G + jit * np.eye(J, dtype=np.float64)
    L_prior = np.linalg.cholesky(G_jit)

    A_mat = G_jit + (sgp * sgp / float(S)) * np.eye(J, dtype=np.float64)
    L_A = np.linalg.cholesky(A_mat)

    def _predict_gp(X_star: np.ndarray):
        K_xs = sinogram_kernel_np(X_tr, X_star, amp, la, lr, symmetrize=symmetrize)  # (J_tr, J_s)
        K_ss = np.diag(sinogram_kernel_np(X_star, X_star, amp, la, lr, symmetrize=symmetrize))
        # Closed-form Bayes GP predictive
        alpha = np.linalg.solve(L_A.T, np.linalg.solve(L_A, diff))
        mu = m0 + K_xs.T @ alpha
        v_A = np.linalg.solve(L_A, K_xs)
        var = np.maximum(K_ss - np.sum(v_A * v_A, axis=0), 0.0) + sgp * sgp
        # PrO-GP conditional linear weights b_* = G^{-1} k(X, x_*) and s_* = k(x_*,x_*) - k^T G^{-1} k
        v_G = np.linalg.solve(L_prior, K_xs)
        b_star = np.linalg.solve(L_prior.T, v_G)
        s_star = np.maximum(K_ss - np.sum(v_G * v_G, axis=0), 0.0)
        return mu, np.sqrt(var), b_star, s_star

    mu_va, std_va, b_va, s_va = _predict_gp(X_va)
    mu_te, std_te, b_te, s_te = _predict_gp(X_te)
    wall = time.perf_counter() - t0

    return GPSinogramResult(
        amp=float(amp),
        ell_a=float(la),
        ell_r=float(lr),
        sigma_gp=float(sgp),
        m0=m0,
        jitter=float(jit),
        symmetrize=symmetrize,
        mu_val=mu_va,
        std_val=std_va,
        mu_test=mu_te,
        std_test=std_te,
        L_prior=L_prior,
        b_val=b_va,
        s_val=s_va,
        b_test=b_te,
        s_test=s_te,
        wall_time=wall,
    )


# ---------------------------------------------------------------------------
# PrO-GP Replica-Gibbs Sampler (Section 2.2 Steps 4-7)
# ---------------------------------------------------------------------------


@dataclass
class ProGPResult:
    name: str
    K_p: int
    sigma: float
    n_burn: int
    n_keep: int
    # Mixture components for Section 3.2 evaluation: mu (M_draw, J), std (M_draw, J)
    mu_val_draws: np.ndarray
    std_val_draws: np.ndarray
    mu_test_draws: np.ndarray
    std_test_draws: np.ndarray
    z_bar: np.ndarray          # (S_tr, J_tr) averaged normalized feature mean
    val_nll: float
    wall_time: float


def _mix_nll_np(y: np.ndarray, mu_draws: np.ndarray, std_draws: np.ndarray) -> float:
    """Exact marginal mixture NLL for y (S, J), mu_draws (M, J), std_draws (M, J)."""
    # Compute in chunks over S for low RAM
    from scipy.special import logsumexp

    M_d = mu_draws.shape[0]
    log_M = math.log(float(M_d))
    var = std_draws * std_draws
    log_norm = -0.5 * np.log(2.0 * math.pi * var)  # (M, J)
    total = 0.0
    for s in range(y.shape[0]):
        diff = y[s : s + 1, :] - mu_draws  # (M, J)
        lp = log_norm - 0.5 * (diff * diff) / var  # (M, J)
        total -= float(np.sum(logsumexp(lp, axis=0) - log_M))
    return total / float(y.size)


def run_pro_gp_replica_gibbs(
    dataset: TomographyDataset,
    gp_fit: GPSinogramResult,
    sigma: float,
    K_p: int = 64,
    n_burn: int = 300,
    n_keep: int = 300,
    lam: Optional[float] = None,
    m_draw: int = 512,
    fast_f32_chol: Optional[bool] = None,
    seed: int = 0,
    name: Optional[str] = None,
) -> ProGPResult:
    """Exact Replica-Gibbs for PrO-GP (Lau, Knoblauch & Sharrock 2026, Section 2.2 Step 5).

    Supports scalar or per-ray prior means (for Radon-induced linear GPs). When J >= 1000
    (e.g., STEMPO J=2,170), auto-enables chunked IEEE float32 Cholesky (Precision.HIGHEST)
    with float64 likelihood weights to avoid FP64 consumer-GPU bottlenecks and OOM.
    """
    t0 = time.perf_counter()
    y_tr = jnp.asarray(dataset.y_train, dtype=jnp.float64)  # (S, J)
    S, J = y_tr.shape
    if lam is None:
        lam = float(S * J)
    r_float = float(K_p) * float(lam) / float(S * J)
    r_int = max(1, int(round(r_float)))
    if abs(r_float - r_int) > 1e-6:
        raise ValueError(
            f"Replica-Gibbs requires integer r = K_p*lam/n, got {r_float:.4f} (K_p={K_p}, lam={lam}, n={S*J})"
        )

    if fast_f32_chol is None:
        fast_f32_chol = J >= 1000

    chol_dtype = jnp.float32 if fast_f32_chol else jnp.float64
    L = jnp.asarray(gp_fit.L_prior, dtype=chol_dtype)  # (J, J)
    m0_tr_np = (
        np.asarray(gp_fit.m0_tr, dtype=np.float64)
        if gp_fit.m0_tr is not None
        else np.full((J,), float(gp_fit.m0), dtype=np.float64)
    )
    m0_va_np = (
        np.asarray(gp_fit.m0_val, dtype=np.float64)
        if gp_fit.m0_val is not None
        else np.full((dataset.j_val,), float(gp_fit.m0), dtype=np.float64)
    )
    m0_te_np = (
        np.asarray(gp_fit.m0_test, dtype=np.float64)
        if gp_fit.m0_test is not None
        else np.full((dataset.j_test,), float(gp_fit.m0), dtype=np.float64)
    )
    m0_tr_j = jnp.asarray(m0_tr_np, dtype=jnp.float64)  # (J,)
    m0_tr_c = jnp.asarray(m0_tr_np, dtype=chol_dtype)
    inv_s2 = 1.0 / (sigma * sigma)
    inv_2s2 = 0.5 * inv_s2
    eye_J = jnp.eye(J, dtype=chol_dtype)

    key = jr.PRNGKey(seed)
    k_init, k_run = jr.split(key)
    w0 = jr.normal(k_init, shape=(K_p, J), dtype=chol_dtype)
    u0 = m0_tr_j[None, :] + jnp.matmul(w0, L.T, precision=jax.lax.Precision.HIGHEST).astype(jnp.float64)

    # Chunk particle Cholesky updates when J is large to keep VRAM < 1 GB
    chunk_k = 8 if (J >= 1000 and K_p >= 8 and K_p % 8 == 0) else K_p
    n_k_chunks = K_p // chunk_k

    @jax.jit
    def _sweep(carry, _):
        u_bank, k = carry  # u_bank: (K_p, J) float64
        k, k_cat, k_xi = jr.split(k, 3)

        diff = y_tr[:, :, None] - u_bank.T[None, :, :]
        log_g = -inv_2s2 * (diff * diff)  # (S, J, K_p) float64
        draws = jr.categorical(k_cat, log_g, axis=-1, shape=(r_int, S, J))

        def _agg_one_k(k_idx):
            mask = (draws == k_idx).astype(jnp.float64)  # (r_int, S, J)
            c_sj = jnp.sum(mask, axis=0)                 # (S, J)
            c_j = jnp.sum(c_sj, axis=0)                  # (J,)
            t_j = jnp.sum(c_sj * y_tr, axis=0)           # (J,)
            return c_j, t_j

        c_bank, t_bank = jax.vmap(_agg_one_k)(jnp.arange(K_p))
        xi_bank = jr.normal(k_xi, shape=(K_p, J), dtype=chol_dtype)

        def _draw_one_particle(c_k, t_k, xi_k):
            ck = c_k.astype(chol_dtype)
            tk = t_k.astype(chol_dtype)
            inv_s2_c = jnp.asarray(inv_s2, dtype=chol_dtype)
            sqrt_c = jnp.sqrt(ck * inv_s2_c)
            A_k = L * sqrt_c[:, None]
            P_k = eye_J + jnp.matmul(A_k.T, A_k, precision=jax.lax.Precision.HIGHEST)
            R_k = jnp.linalg.cholesky(P_k)
            rhs = inv_s2_c * jnp.matmul(L.T, tk - m0_tr_c * ck, precision=jax.lax.Precision.HIGHEST)
            y1 = jax.scipy.linalg.solve_triangular(R_k, rhs, lower=True)
            w_mean = jax.scipy.linalg.solve_triangular(R_k.T, y1, lower=False)
            w_noise = jax.scipy.linalg.solve_triangular(R_k.T, xi_k, lower=False)
            w_k = w_mean + w_noise
            return m0_tr_j + jnp.matmul(L, w_k, precision=jax.lax.Precision.HIGHEST).astype(jnp.float64)

        if n_k_chunks == 1:
            u_new = jax.vmap(_draw_one_particle)(c_bank, t_bank, xi_bank)
        else:
            c_ch = c_bank.reshape((n_k_chunks, chunk_k, J))
            t_ch = t_bank.reshape((n_k_chunks, chunk_k, J))
            x_ch = xi_bank.reshape((n_k_chunks, chunk_k, J))

            def _do_chunk(_, xs):
                cc, tc, xc = xs
                return None, jax.vmap(_draw_one_particle)(cc, tc, xc)

            _, u_ch = jax.lax.scan(_do_chunk, None, (c_ch, t_ch, x_ch))
            u_new = u_ch.reshape((K_p, J))

        diff_n = y_tr[:, :, None] - u_new.T[None, :, :]
        mu_hat = jnp.mean(jnp.exp(-inv_2s2 * (diff_n * diff_n)), axis=-1)  # (S, J)
        return (u_new, k), (u_new, mu_hat)

    @jax.jit
    def _run_burn(u_in, k_in):
        def _b(carry, _):
            nc, _ = _sweep(carry, None)
            return nc, None

        (uf, kf), _ = jax.lax.scan(_b, (u_in, k_in), None, length=n_burn)
        return uf, kf

    @jax.jit
    def _run_keep(u_in, k_in):
        _, (u_hist, mu_hist) = jax.lax.scan(_sweep, (u_in, k_in), None, length=n_keep)
        return u_hist, jnp.mean(mu_hist, axis=0)

    u_b, k_b = _run_burn(u0, k_run)
    u_hist, z_bar = _run_keep(u_b, k_b)
    z_bar.block_until_ready()
    wall = time.perf_counter() - t0

    u_flat = np.asarray(u_hist, dtype=np.float64).reshape((-1, J))
    if len(u_flat) > m_draw:
        idx = np.linspace(0, len(u_flat) - 1, m_draw).astype(int)
        u_sub = u_flat[idx]
    else:
        u_sub = u_flat

    # Predictive mixture components (Section 2.2 Step 7)
    mu_val_draws = m0_va_np[None, :] + (u_sub - m0_tr_np[None, :]) @ gp_fit.b_val
    std_val_draws = np.broadcast_to(
        np.sqrt(gp_fit.s_val + sigma * sigma)[None, :], mu_val_draws.shape
    ).copy()
    mu_test_draws = m0_te_np[None, :] + (u_sub - m0_tr_np[None, :]) @ gp_fit.b_test
    std_test_draws = np.broadcast_to(
        np.sqrt(gp_fit.s_test + sigma * sigma)[None, :], mu_test_draws.shape
    ).copy()

    val_nll = _mix_nll_np(dataset.y_val, mu_val_draws, std_val_draws)
    return ProGPResult(
        name=name or f"PrO-GP(K={K_p},sig={sigma:.4f})",
        K_p=int(K_p),
        sigma=float(sigma),
        n_burn=int(n_burn),
        n_keep=int(n_keep),
        mu_val_draws=mu_val_draws,
        std_val_draws=std_val_draws,
        mu_test_draws=mu_test_draws,
        std_test_draws=std_test_draws,
        z_bar=np.asarray(z_bar, dtype=np.float64),
        val_nll=float(val_nll),
        wall_time=wall,
    )


def select_and_run_pro_gp(
    dataset: TomographyDataset,
    gp_fit: GPSinogramResult,
    K_p: int = 64,
    n_burn: int = 300,
    n_keep: int = 300,
    lam: Optional[float] = None,
    m_draw: int = 512,
    fast_f32_chol: Optional[bool] = None,
    seed: int = 0,
    sigma_mults: Tuple[float, ...] = (1.0, 0.5, 0.25, 0.125),
) -> Tuple[ProGPResult, List[Dict[str, float]]]:
    """Validate PrO-GP noise level sigma in sigma_GP * {1, 1/2, 1/4, 1/8} on val angles."""
    records = []
    best: Optional[ProGPResult] = None
    for idx, mult in enumerate(sigma_mults):
        sig = gp_fit.sigma_gp * mult
        res = run_pro_gp_replica_gibbs(
            dataset,
            gp_fit,
            sigma=sig,
            K_p=K_p,
            n_burn=n_burn,
            n_keep=n_keep,
            lam=lam,
            m_draw=m_draw,
            fast_f32_chol=fast_f32_chol,
            seed=seed + 17 * idx,
            name=f"PrO-GP(mult={mult:g})",
        )
        records.append({"mult": mult, "sigma": sig, "val_nll": res.val_nll, "wall_s": res.wall_time})
        if best is None or res.val_nll < best.val_nll:
            best = res
    assert best is not None
    return best, records


# ---------------------------------------------------------------------------
# Exact Poisson-Augmentation EFP Cross-Check on PrO-GP (Section 2.2 Step 8)
# ---------------------------------------------------------------------------


def run_efp_gp_poisson(
    dataset: TomographyDataset,
    gp_fit: GPSinogramResult,
    sigma: float,
    N: int = 16,
    T: int = 2000,
    lam: Optional[float] = None,
    gain_c: float = 2.0,
    gain_b: float = 500.0,
    z_floor: float = 1e-4,
    m_draw: int = 512,
    seed: int = 0,
) -> ProGPResult:
    """Exact Poisson-augmented EFP kernel for PrO-GP (Section 2.2 Step 8).

    Targets tau_z(du) proportional to exp((lam/n) * sum g_{s,j}(u)/z_{s,j}) N(m0 1, G)
    via exact auxiliary counts C_{s,j} ~ Poisson((lam/n) * g_{s,j}(u)/max(z_{s,j}, z_floor)).
    Notice that g/z = phi_tilde/z_tilde is invariant to normalizing by sqrt(2*pi)*sigma!
    """
    t0 = time.perf_counter()
    y_tr = jnp.asarray(dataset.y_train, dtype=jnp.float64)
    S, J = y_tr.shape
    n_obs = float(S * J)
    if lam is None:
        lam = n_obs
    L = jnp.asarray(gp_fit.L_prior, dtype=jnp.float64)
    m0 = float(gp_fit.m0)
    inv_s2 = 1.0 / (sigma * sigma)
    inv_2s2 = 0.5 * inv_s2
    eye_J = jnp.eye(J, dtype=jnp.float64)

    key = jr.PRNGKey(seed)
    k_z0, k_init, k_run = jr.split(key, 3)
    w_pr = jr.normal(k_z0, shape=(64, J), dtype=jnp.float64)
    u_pr = m0 + w_pr @ L.T
    diff_pr = y_tr[:, :, None] - u_pr.T[None, :, :]
    z0 = jnp.mean(jnp.exp(-inv_2s2 * (diff_pr * diff_pr)), axis=-1)  # (S, J)

    w0 = jr.normal(k_init, shape=(N, J), dtype=jnp.float64)
    u0 = m0 + w0 @ L.T

    t_ramp = max(1, int(0.10 * T))
    t_tail = int((2 * T) // 3)

    @jax.jit
    def _step(carry, t_idx):
        u_bank, z_dual, k = carry
        k, k_pois, k_xi = jr.split(k, 3)
        frac = jnp.minimum(1.0, (t_idx.astype(jnp.float64) + 1.0) / float(t_ramp))
        lam_t = lam * (0.2 + 0.8 * frac)

        diff = y_tr[None, :, :] - u_bank[:, None, :]          # (N, S, J)
        phi = jnp.exp(-inv_2s2 * (diff * diff))               # (N, S, J)
        rate = (lam_t / n_obs) * phi / jnp.maximum(z_dual[None, :, :], z_floor)
        # Clip extreme Poisson rates only as safety guard against overflow
        rate = jnp.minimum(rate, 1e6)
        C = jr.poisson(k_pois, rate).astype(jnp.float64)      # (N, S, J)
        c_bank = jnp.sum(C, axis=1)                           # (N, J)
        t_bank = jnp.sum(C * y_tr[None, :, :], axis=1)        # (N, J)
        xi_bank = jr.normal(k_xi, shape=(N, J), dtype=jnp.float64)

        def _draw_one(c_k, t_k, xi_k):
            sqrt_c = jnp.sqrt(c_k * inv_s2)
            A_k = L * sqrt_c[:, None]
            P_k = eye_J + A_k.T @ A_k
            R_k = jnp.linalg.cholesky(P_k)
            rhs = inv_s2 * (L.T @ (t_k - m0 * c_k))
            y1 = jax.scipy.linalg.solve_triangular(R_k, rhs, lower=True)
            w_mean = jax.scipy.linalg.solve_triangular(R_k.T, y1, lower=False)
            w_noise = jax.scipy.linalg.solve_triangular(R_k.T, xi_k, lower=False)
            return m0 + L @ (w_mean + w_noise)

        u_new = jax.vmap(_draw_one)(c_bank, t_bank, xi_bank)
        diff_n = y_tr[None, :, :] - u_new[:, None, :]
        mu_hat = jnp.mean(jnp.exp(-inv_2s2 * (diff_n * diff_n)), axis=0)
        gamma_t = jnp.minimum(1.0, gain_c / (t_idx.astype(jnp.float64) + gain_b))
        z_new = (1.0 - gamma_t) * z_dual + gamma_t * mu_hat
        return (u_new, z_new, k), (u_new, z_new)

    @jax.jit
    def _run(u_in, z_in, k_in):
        def _pref(carry, t_idx):
            nc, _ = _step(carry, t_idx)
            return nc, None

        (up, zp, kp), _ = jax.lax.scan(_pref, (u_in, z_in, k_in), jnp.arange(t_tail, dtype=jnp.int64))
        _, (u_hist, z_hist) = jax.lax.scan(
            _step, (up, zp, kp), jnp.arange(t_tail, T, dtype=jnp.int64)
        )
        return u_hist, jnp.mean(z_hist, axis=0)

    u_hist, z_bar = _run(u0, z0, k_run)
    z_bar.block_until_ready()
    wall = time.perf_counter() - t0

    u_flat = np.asarray(u_hist, dtype=np.float64).reshape((-1, J))
    if len(u_flat) > m_draw:
        idx = np.linspace(0, len(u_flat) - 1, m_draw).astype(int)
        u_sub = u_flat[idx]
    else:
        u_sub = u_flat

    mu_val_draws = m0 + (u_sub - m0) @ gp_fit.b_val
    std_val_draws = np.broadcast_to(
        np.sqrt(gp_fit.s_val + sigma * sigma)[None, :], mu_val_draws.shape
    ).copy()
    mu_test_draws = m0 + (u_sub - m0) @ gp_fit.b_test
    std_test_draws = np.broadcast_to(
        np.sqrt(gp_fit.s_test + sigma * sigma)[None, :], mu_test_draws.shape
    ).copy()

    val_nll = _mix_nll_np(dataset.y_val, mu_val_draws, std_val_draws)
    return ProGPResult(
        name=f"EFP-GP-Poisson(N={N},T={T})",
        K_p=int(N),
        sigma=float(sigma),
        n_burn=int(t_tail),
        n_keep=int(T - t_tail),
        mu_val_draws=mu_val_draws,
        std_val_draws=std_val_draws,
        mu_test_draws=mu_test_draws,
        std_test_draws=std_test_draws,
        z_bar=np.asarray(z_bar, dtype=np.float64),
        val_nll=float(val_nll),
        wall_time=wall,
    )
