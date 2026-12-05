"""Non-conjugate PrO-EFP (`EFP-GHMC`, adaptive-ladder `PT-EFP`, and ballistic `DEO-NRPT`
certifier) directly on the exact 2D Sinogram GP statistical model used by `PrO-GP(Sinogram)`.

Allows an apples-to-apples algorithm comparison (`PrO-EFP` vs. `PrO-GP` Replica-Gibbs)
with 100% identical prior (G_sinogram), mean (m0), likelihood noise (sigma), strength (lam),
and test predictive conditional (b_test, s_test) — without using conjugacy inside EFP.

Uses exact spectral whitening G_jit = U diag(Lambda) U^T so that:
  - f_tr(zeta) = m0_tr + U (sqrt(Lambda) * zeta), zeta ~ N(0, I_J) has EXACT covariance G_jit,
  - the constant Gauss-Newton Hessian H_GN = (S / sigma^2) diag(Lambda) is STRICTLY DIAGONAL
    across ALL J modes (zero rank truncation, O(J) exact-prior-split rotation!).

All states, momenta, dual coordinates, log-densities, Hamiltonians, and MH tests run in
strict IEEE float64. For large J >= 1000 (Full STEMPO J = 2,170), optional `fast_f32_ops`
runs only the orthogonal basis matmuls with U in exact IEEE float32 (`Precision.HIGHEST`,
TF32 disabled) cast immediately to float64 — matching `TomographyModel.fast_f32_ops` and
`run_pro_gp_replica_gibbs`'s `fast_f32_chol`.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import time
from typing import Callable, Literal, Optional, Tuple

import pro_efp.config  # noqa: F401
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np

from pro_efp.tomography.certify import (
    CertResult,
    _adapt_ladder_taus,
    compute_ess_1d,
    compute_gap_summary,
)
from pro_efp.tomography.kernels import (
    DualAvgState,
    _adapt_pt_ladder_taus,
    compute_split_rhat,
    init_dual_avg,
    update_dual_avg,
)
from pro_efp.tomography.model import TomographyDataset
from pro_efp.tomography.pro_gp import GPSinogramResult


@dataclass
class SinogramGPModel:
    """Exact spectrally whitened representation of a 2D Sinogram GP for non-conjugate PrO-EFP.

    Prior: zeta ~ N(0, I_J), f_tr(zeta) = m0_tr + U @ (sqrt_lam_g * zeta) ~ N(m0_tr, G_jit).
    Exact constant Gauss-Newton Hessian: H_GN = diag(eigvals), where eigvals = (S / sigma^2) * lam_g
    sorted in descending order, so exact-prior-split inf-GHMC mass preconditioning is O(J) exact!
    """

    J: int
    s_train: int
    n_train: int
    sigma: float
    fast_f32_ops: bool
    y_train: jnp.ndarray      # (S, J) float64
    m0_tr: jnp.ndarray        # (J,) float64
    m0_val: np.ndarray        # (J_val,) float64
    m0_test: np.ndarray       # (J_test,) float64
    U: jnp.ndarray            # (J, J) orthogonal eigenvectors of G_jit (f64 or f32)
    U_np: np.ndarray          # (J, J) float64 copy for exact predictive evaluation
    sqrt_lam_g: jnp.ndarray   # (J,) float64 sqrt eigenvalues of G_jit (descending)
    eigvals: jnp.ndarray      # (J,) float64 = (S / sigma^2) * lam_g (descending)
    b_val: np.ndarray         # (J, J_val) float64
    s_val: np.ndarray         # (J_val,) float64
    b_test: np.ndarray        # (J, J_test) float64
    s_test: np.ndarray        # (J_test,) float64
    zeta_map: jnp.ndarray     # (J,) exact closed-form Bayes MAP in whitened coords

    def _matvec_U_T(self, x: jnp.ndarray) -> jnp.ndarray:
        """Compute U @ x (1D) or x @ U.T (batched) returning float64."""
        if self.fast_f32_ops:
            x32 = x.astype(jnp.float32)
            if x32.ndim == 1:
                out = jnp.matmul(self.U, x32, precision=jax.lax.Precision.HIGHEST)
            else:
                out = jnp.matmul(x32, self.U.T, precision=jax.lax.Precision.HIGHEST)
            return out.astype(jnp.float64)
        if x.ndim == 1:
            return self.U @ x
        return x @ self.U.T

    def _matvec_U(self, v: jnp.ndarray) -> jnp.ndarray:
        """Compute U.T @ v (1D) or v @ U (batched) returning float64."""
        if self.fast_f32_ops:
            v32 = v.astype(jnp.float32)
            if v32.ndim == 1:
                out = jnp.matmul(self.U.T, v32, precision=jax.lax.Precision.HIGHEST)
            else:
                out = jnp.matmul(v32, self.U, precision=jax.lax.Precision.HIGHEST)
            return out.astype(jnp.float64)
        if v.ndim == 1:
            return self.U.T @ v
        return v @ self.U

    def f_tr_from_zeta(self, zeta: jnp.ndarray) -> jnp.ndarray:
        """Compute f_tr = m0_tr + U @ (sqrt_lam_g * zeta) for shape (J,) or (B, J)."""
        if zeta.ndim == 1:
            return self.m0_tr + self._matvec_U_T(zeta * self.sqrt_lam_g)
        return self.m0_tr[None, :] + self._matvec_U_T(zeta * self.sqrt_lam_g[None, :])

    def normalized_phi_from_F(self, F: jnp.ndarray) -> jnp.ndarray:
        """Dimensionless Gaussian kernel exp(-0.5*((y_train - F)/sigma)^2) in (0, 1]."""
        inv_2s2 = 0.5 / (self.sigma * self.sigma)
        if F.ndim == 1:
            diff = self.y_train - F[None, :]
        else:
            diff = self.y_train[None, :, :] - F[:, None, :]
        return jnp.exp(-inv_2s2 * (diff * diff))

    def efp_tilt_and_grad(
        self,
        zeta: jnp.ndarray,
        z_tilde: jnp.ndarray,
        lam: float,
        z_floor: float = 1e-4,
    ) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
        """Exact PrO tilt psi_z(zeta), grad_zeta psi_z(zeta), and phi_tilde(zeta)."""
        F = self.f_tr_from_zeta(zeta)
        inv_s2 = 1.0 / (self.sigma * self.sigma)
        inv_z = (lam / float(self.n_train)) / jnp.maximum(z_tilde, z_floor)
        if F.ndim == 1:
            diff = self.y_train - F[None, :]
            phi = jnp.exp(-0.5 * inv_s2 * (diff * diff))
            weighted = phi * inv_z
            psi = jnp.sum(weighted)
            dpsi_dF = inv_s2 * jnp.sum(weighted * diff, axis=0)
            g_zeta = self._matvec_U(dpsi_dF) * self.sqrt_lam_g
        else:
            diff = self.y_train[None, :, :] - F[:, None, :]
            phi = jnp.exp(-0.5 * inv_s2 * (diff * diff))
            weighted = phi * inv_z[None, :, :]
            psi = jnp.sum(weighted, axis=(-1, -2))
            dpsi_dF = inv_s2 * jnp.sum(weighted * diff, axis=-2)  # (B, J)
            g_zeta = self._matvec_U(dpsi_dF) * self.sqrt_lam_g[None, :]
        return psi, g_zeta, phi

    def efp_tilt_only(
        self,
        zeta: jnp.ndarray,
        z_tilde: jnp.ndarray,
        lam: float,
        z_floor: float = 1e-4,
    ) -> jnp.ndarray:
        """Exact PrO tilt psi_z(zeta) only."""
        F = self.f_tr_from_zeta(zeta)
        inv_s2 = 1.0 / (self.sigma * self.sigma)
        inv_z = (lam / float(self.n_train)) / jnp.maximum(z_tilde, z_floor)
        if F.ndim == 1:
            diff = self.y_train - F[None, :]
            return jnp.sum(jnp.exp(-0.5 * inv_s2 * (diff * diff)) * inv_z)
        diff = self.y_train[None, :, :] - F[:, None, :]
        return jnp.sum(jnp.exp(-0.5 * inv_s2 * (diff * diff)) * inv_z[None, :, :], axis=(-1, -2))

    def predict_val_test_from_zetas(
        self, zetas_np: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Exact conditional predictive mixture components (mu_val, std_val, mu_test, std_test)."""
        sl_np = np.asarray(self.sqrt_lam_g, dtype=np.float64)
        df = (zetas_np * sl_np[None, :]) @ self.U_np.T  # (M_draw, J) = u - m0_tr
        mu_val = self.m0_val[None, :] + df @ self.b_val
        std_val = np.broadcast_to(
            np.sqrt(self.s_val + self.sigma * self.sigma)[None, :], mu_val.shape
        ).copy()
        mu_test = self.m0_test[None, :] + df @ self.b_test
        std_test = np.broadcast_to(
            np.sqrt(self.s_test + self.sigma * self.sigma)[None, :], mu_test.shape
        ).copy()
        return mu_val, std_val, mu_test, std_test

    def sample_exact_tempered_bayes(
        self, lam_ratio: float, n_draws: int = 64, seed: int = 0
    ) -> np.ndarray:
        """Exact diagonal whitened draws from Tempered-Bayes posterior at lam_ratio (for Two-Start)."""
        y_np = np.asarray(self.y_train, dtype=np.float64)
        m0_np = np.asarray(self.m0_tr, dtype=np.float64)
        sl_np = np.asarray(self.sqrt_lam_g, dtype=np.float64)
        ev_np = np.asarray(self.eigvals, dtype=np.float64)

        post_var = 1.0 / (1.0 + float(lam_ratio) * ev_np)
        sum_resid = np.sum(y_np - m0_np[None, :], axis=0)
        rhs = (float(lam_ratio) / (self.sigma * self.sigma)) * sl_np * (self.U_np.T @ sum_resid)
        mean_z = post_var * rhs
        rng = np.random.default_rng(seed)
        xi = rng.normal(size=(n_draws, self.J))
        return mean_z[None, :] + xi * np.sqrt(post_var)[None, :]


def build_sinogram_gp_efp_model(
    dataset: TomographyDataset,
    gp_fit: GPSinogramResult,
    sigma: float,
    fast_f32_ops: Optional[bool] = None,
) -> SinogramGPModel:
    """Build exact spectrally whitened SinogramGPModel with diagonal Gauss-Newton preconditioner."""
    y_tr = np.asarray(dataset.y_train, dtype=np.float64)
    S, J = y_tr.shape
    if fast_f32_ops is None:
        fast_f32_ops = J >= 1000

    L_np = np.asarray(gp_fit.L_prior, dtype=np.float64)
    G_jit = L_np @ L_np.T
    G_jit = 0.5 * (G_jit + G_jit.T)
    lam_g, U_np = np.linalg.eigh(G_jit)
    order = np.argsort(-lam_g)
    lam_g = np.maximum(lam_g[order], 0.0)
    U_np = U_np[:, order].copy()
    sqrt_lam_g = np.sqrt(lam_g)
    eigvals = (float(S) / (sigma * sigma)) * lam_g

    m0_tr = (
        np.asarray(gp_fit.m0_tr, dtype=np.float64)
        if gp_fit.m0_tr is not None
        else np.full((J,), float(gp_fit.m0), dtype=np.float64)
    )
    m0_va = (
        np.asarray(gp_fit.m0_val, dtype=np.float64)
        if gp_fit.m0_val is not None
        else np.full((dataset.j_val,), float(gp_fit.m0), dtype=np.float64)
    )
    m0_te = (
        np.asarray(gp_fit.m0_test, dtype=np.float64)
        if gp_fit.m0_test is not None
        else np.full((dataset.j_test,), float(gp_fit.m0), dtype=np.float64)
    )

    # Exact closed-form Bayes MAP in spectrally whitened coords (lam_scale=1.0)
    sum_resid = np.sum(y_tr - m0_tr[None, :], axis=0)
    zeta_map = ((1.0 / (sigma * sigma)) * sqrt_lam_g * (U_np.T @ sum_resid)) / (1.0 + eigvals)

    u_dtype = jnp.float32 if fast_f32_ops else jnp.float64
    return SinogramGPModel(
        J=int(J),
        s_train=int(S),
        n_train=int(S * J),
        sigma=float(sigma),
        fast_f32_ops=bool(fast_f32_ops),
        y_train=jnp.asarray(y_tr, dtype=jnp.float64),
        m0_tr=jnp.asarray(m0_tr, dtype=jnp.float64),
        m0_val=m0_va,
        m0_test=m0_te,
        U=jnp.asarray(U_np, dtype=u_dtype),
        U_np=U_np,
        sqrt_lam_g=jnp.asarray(sqrt_lam_g, dtype=jnp.float64),
        eigvals=jnp.asarray(eigvals, dtype=jnp.float64),
        b_val=np.asarray(gp_fit.b_val, dtype=np.float64),
        s_val=np.asarray(gp_fit.s_val, dtype=np.float64),
        b_test=np.asarray(gp_fit.b_test, dtype=np.float64),
        s_test=np.asarray(gp_fit.s_test, dtype=np.float64),
        zeta_map=jnp.asarray(zeta_map, dtype=jnp.float64),
    )


# ---------------------------------------------------------------------------
# Diagonal Exact-Prior-Split Preconditioned inf-GHMC Primitives (O(J) exact!)
# ---------------------------------------------------------------------------


def _diag_prior_exact_rotation(
    zeta: jnp.ndarray,
    p: jnp.ndarray,
    delta: jnp.ndarray,
    omega: jnp.ndarray,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Exact diagonal Hamiltonian flow of H_0 = 0.5*(||zeta||^2 + ||p||^2) at frequencies omega."""
    ang = delta * omega
    c = jnp.cos(ang)
    s = jnp.sin(ang)
    return c * zeta + s * p, -s * zeta + c * p


def inf_ghmc_step_diag(
    zeta: jnp.ndarray,  # (B, J)
    p: jnp.ndarray,     # (B, J)
    pot_grad_fn: Callable[[jnp.ndarray], Tuple[jnp.ndarray, jnp.ndarray]],
    delta: jnp.ndarray,
    eigvals: jnp.ndarray,
    scale: jnp.ndarray,
    key: jax.Array,
    l_lf: int = 5,
    gamma_mom: float = 0.0,
    step_jitter: float = 0.15,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Exact-prior-split preconditioned inf-GHMC with exact O(J) diagonal mass matrix."""
    k_ref, k_mh, k_jit = jr.split(key, 3)
    xi = jr.normal(k_ref, shape=p.shape, dtype=jnp.float64)
    p0 = gamma_mom * p + math.sqrt(max(0.0, 1.0 - gamma_mom * gamma_mom)) * xi

    omega = 1.0 / jnp.sqrt(1.0 + scale * eigvals)  # (J,) = M(scale)^{-1/2} diagonal
    psi0, g0 = pot_grad_fn(zeta)
    h0 = 0.5 * jnp.sum(zeta * zeta + p0 * p0, axis=-1) - psi0

    d = jnp.asarray(delta, dtype=jnp.float64)
    if step_jitter > 0.0:
        jf = jr.uniform(
            k_jit,
            shape=(zeta.shape[0],),
            minval=1.0 - float(step_jitter),
            maxval=1.0 + float(step_jitter),
            dtype=jnp.float64,
        )
        d = d * jf
    d_grid = d if d.ndim == 0 else d[:, None]

    z_cur = zeta
    p_cur = p0 + 0.5 * d_grid * (g0 * omega[None, :])

    def _mid(carry, _):
        zc, pc = carry
        zc, pc = _diag_prior_exact_rotation(zc, pc, d_grid, omega[None, :])
        _, gc = pot_grad_fn(zc)
        pc = pc + d_grid * (gc * omega[None, :])
        return (zc, pc), None

    if l_lf > 1:
        (z_cur, p_cur), _ = jax.lax.scan(_mid, (z_cur, p_cur), None, length=l_lf - 1)

    z_prop, p_prop = _diag_prior_exact_rotation(z_cur, p_cur, d_grid, omega[None, :])
    psi_p, g_p = pot_grad_fn(z_prop)
    p_prop = p_prop + 0.5 * d_grid * (g_p * omega[None, :])

    h_p = 0.5 * jnp.sum(z_prop * z_prop + p_prop * p_prop, axis=-1) - psi_p
    log_acc = jnp.where(
        jnp.isfinite(h0 - h_p) & jnp.all(jnp.isfinite(z_prop), axis=-1), h0 - h_p, -jnp.inf
    )
    acc_p = jnp.exp(jnp.minimum(0.0, log_acc))
    acc = jr.uniform(k_mh, shape=(zeta.shape[0],), dtype=jnp.float64) < acc_p
    zn = jnp.where(acc[:, None], z_prop, zeta)
    pn = jnp.where(acc[:, None], p_prop, -p0)
    return zn, pn, acc_p


# ---------------------------------------------------------------------------
# Sinogram-GP Non-Conjugate EFP-GHMC, Adaptive PT-EFP, and Ballistic DEO-NRPT
# ---------------------------------------------------------------------------


@dataclass
class SinogramEFPResult:
    name: str
    N: int
    T: int
    lam: float
    gain_c: float
    gain_beta: float
    init_mode: str
    z_bar: np.ndarray
    z_final: np.ndarray
    mu_val_draws: np.ndarray
    std_val_draws: np.ndarray
    mu_test_draws: np.ndarray
    std_test_draws: np.ndarray
    delta_frozen: float
    accept_tail: float
    pt_swap: float
    min_z_bar: float
    n_floored_z_bar: int
    wall_time: float


def _init_z0_prior_vec(model: SinogramGPModel, key: jax.Array, n_draws: int = 64) -> jnp.ndarray:
    zp = jr.normal(key, shape=(n_draws, model.J), dtype=jnp.float64)
    return jnp.mean(model.normalized_phi_from_F(model.f_tr_from_zeta(zp)), axis=0)


def run_sinogram_efp_ghmc(
    model: SinogramGPModel,
    N: int = 8,
    T: int = 5000,
    lam: float = 52.5,
    gain_c: float = 0.5,
    gain_beta: float = 0.75,
    gain_b: float = 500.0,
    z_floor: float = 1e-4,
    l_lf: int = 5,
    gamma_mom: float = 0.0,
    n_inner: int = 4,
    step_jitter: float = 0.15,
    post_ramp_adapt: bool = True,
    m_draw: int = 512,
    init_mode: Literal["prior", "bayes"] = "prior",
    bayes_init_zetas: Optional[np.ndarray] = None,
    seed: int = 0,
    name: Optional[str] = None,
) -> SinogramEFPResult:
    """Non-conjugate EFP-GHMC directly on the exact 2D Sinogram GP model."""
    t0 = time.perf_counter()
    lam_ratio = jnp.asarray(float(lam) / float(model.n_train), dtype=jnp.float64)
    n_in = max(1, int(n_inner))

    key = jr.PRNGKey(seed)
    k_z0, k_init, k_p, k_run = jr.split(key, 4)
    z0_prior = _init_z0_prior_vec(model, k_z0)
    if init_mode == "prior":
        zeta0 = jr.normal(k_init, shape=(N, model.J), dtype=jnp.float64)
        z0 = z0_prior
    else:
        assert bayes_init_zetas is not None and len(bayes_init_zetas) > 0
        idx = np.arange(N) % len(bayes_init_zetas)
        zeta0 = jnp.asarray(bayes_init_zetas[idx], dtype=jnp.float64)
        z0_b = jnp.mean(
            model.normalized_phi_from_F(
                model.f_tr_from_zeta(jnp.asarray(bayes_init_zetas, dtype=jnp.float64))
            ),
            axis=0,
        )
        z0 = 0.5 * z0_b + 0.5 * z0_prior

    p0 = jr.normal(k_p, shape=(N, model.J), dtype=jnp.float64)
    da0 = init_dual_avg(0.45)

    t_ramp = max(1, int(0.10 * T))
    t_adapt = max(1, int(0.40 * T)) if post_ramp_adapt else max(1, int(0.20 * T))
    t_tail_start = int((2 * T) // 3)
    t_tail_len = T - t_tail_start
    n_snaps = max(1, (m_draw + N - 1) // N)
    tail_stride = max(1, t_tail_len // n_snaps)
    n_tail_chunks = max(1, t_tail_len // tail_stride)
    t_prefix = T - n_tail_chunks * tail_stride

    eigvals = model.eigvals

    def _step_one(carry, t_idx):
        zc, pm, zd, da, k = carry
        k, ks = jr.split(k)
        frac = jnp.minimum(1.0, (t_idx.astype(jnp.float64) + 1.0) / float(t_ramp))
        lam_t = lam * (0.2 + 0.8 * frac)
        if post_ramp_adapt:
            da_reset = DualAvgState(
                log_eps=da.log_eps,
                log_eps_bar=da.log_eps,
                H_bar=jnp.asarray(0.0, dtype=jnp.float64),
                mu=da.log_eps + math.log(10.0),
                t=jnp.asarray(0, dtype=jnp.int64),
            )
            da = jax.tree.map(lambda a, b: jnp.where(t_idx == t_ramp, a, b), da_reset, da)
        eps = jnp.where(t_idx < t_adapt, jnp.exp(da.log_eps), jnp.exp(da.log_eps_bar))

        def _pg(zb):
            psi, g, _ = model.efp_tilt_and_grad(zb, zd, lam_t, z_floor=z_floor)
            return psi, g

        def _inner(ic, _):
            za, pa, ki, mu_acc, a_acc = ic
            ki, k_st = jr.split(ki)
            zb, pb, ap = inf_ghmc_step_diag(
                za, pa, _pg, eps, eigvals, lam_ratio, k_st,
                l_lf=l_lf, gamma_mom=gamma_mom, step_jitter=step_jitter,
            )
            mb = jnp.mean(model.normalized_phi_from_F(model.f_tr_from_zeta(zb)), axis=0)
            return (zb, pb, ki, mu_acc + mb, a_acc + jnp.mean(ap)), None

        (zn, pn, _, mu_tot, acc_tot), _ = jax.lax.scan(
            _inner,
            (zc, pm, ks, jnp.zeros_like(zd), jnp.asarray(0.0, dtype=jnp.float64)),
            None,
            length=n_in,
        )
        mu_hat = mu_tot / float(n_in)
        mean_acc = acc_tot / float(n_in)

        gamma_t = jnp.minimum(1.0, gain_c * ((t_idx.astype(jnp.float64) + gain_b) ** (-gain_beta)))
        zd_new = (1.0 - gamma_t) * zd + gamma_t * mu_hat
        da_new = update_dual_avg(da, mean_acc, target_accept=0.65)
        da = jax.tree.map(lambda a, b: jnp.where(t_idx < t_adapt, a, b), da_new, da)
        return (zn, pn, zd_new, da, k), mean_acc

    @jax.jit
    def _run_prefix(zc, pm, zd, da, k):
        (zf, pf, zdf, daf, kf), _ = jax.lax.scan(
            _step_one, (zc, pm, zd, da, k), jnp.arange(t_prefix, dtype=jnp.int64)
        )
        return zf, pf, zdf, daf, kf

    @jax.jit
    def _run_tail(zc, pm, zd, da, k):
        def _chunk(carry, c_idx):
            zi, pi, zdi, dai, ki, zs = carry
            t_start = t_prefix + c_idx * tail_stride

            def _in(ic, off):
                za, pa, zda, daa, ka, zsa = ic
                (zb, pb, zdb, dab, kb), am = _step_one((za, pa, zda, daa, ka), t_start + off)
                return (zb, pb, zdb, dab, kb, zsa + zdb), am

            (zf, pf, zdf, daf, kf, zsf), accs = jax.lax.scan(
                _in, (zi, pi, zdi, dai, ki, zs), jnp.arange(tail_stride, dtype=jnp.int64)
            )
            return (zf, pf, zdf, daf, kf, zsf), (zf, jnp.mean(accs))

        (_, _, zdf, daf, _, z_sum), (z_snaps, accs) = jax.lax.scan(
            _chunk,
            (zc, pm, zd, da, k, jnp.zeros_like(zd)),
            jnp.arange(n_tail_chunks, dtype=jnp.int64),
        )
        z_bar = z_sum / float(n_tail_chunks * tail_stride)
        return zdf, z_bar, jnp.exp(daf.log_eps_bar), z_snaps, jnp.mean(accs)

    zp, pp, zdp, dap, kp = _run_prefix(zeta0, p0, z0, da0, k_run)
    zdf, z_bar, delta_f, z_snaps, acc_tail = _run_tail(zp, pp, zdp, dap, kp)
    z_bar.block_until_ready()
    wall = time.perf_counter() - t0

    z_all = np.asarray(z_snaps, dtype=np.float64).reshape((-1, model.J))
    if len(z_all) > m_draw:
        z_all = z_all[np.linspace(0, len(z_all) - 1, m_draw).astype(int)]
    mu_v, std_v, mu_t, std_t = model.predict_val_test_from_zetas(z_all)
    z_bar_np = np.asarray(z_bar, dtype=np.float64)
    return SinogramEFPResult(
        name=name or f"PrO-EFP(Sino,N={N})",
        N=int(N),
        T=int(T),
        lam=float(lam),
        gain_c=float(gain_c),
        gain_beta=float(gain_beta),
        init_mode=init_mode,
        z_bar=z_bar_np,
        z_final=np.asarray(zdf, dtype=np.float64),
        mu_val_draws=mu_v,
        std_val_draws=std_v,
        mu_test_draws=mu_t,
        std_test_draws=std_t,
        delta_frozen=float(delta_f),
        accept_tail=float(acc_tail),
        pt_swap=0.0,
        min_z_bar=float(np.min(z_bar_np)),
        n_floored_z_bar=int(np.sum(z_bar_np < z_floor)),
        wall_time=wall,
    )


def run_sinogram_pt_efp(
    model: SinogramGPModel,
    n_cold: int = 4,
    n_rungs: int = 16,
    T: int = 3000,
    lam: float = 210.0,
    gain_c: float = 0.5,
    gain_beta: float = 0.75,
    gain_b: float = 500.0,
    z_floor: float = 1e-4,
    l_lf: int = 5,
    gamma_mom: float = 0.0,
    n_inner: int = 4,
    step_jitter: float = 0.15,
    adapt_ladder: bool = True,
    n_ladder_rounds: int = 5,
    m_draw: int = 512,
    init_mode: Literal["prior", "bayes"] = "prior",
    bayes_init_zetas: Optional[np.ndarray] = None,
    seed: int = 0,
    name: Optional[str] = None,
) -> SinogramEFPResult:
    """Adaptive-ladder DEO-NRPT PT-EFP directly on the exact 2D Sinogram GP model."""
    t0 = time.perf_counter()
    lam_ratio = float(lam) / float(model.n_train)
    R = int(n_rungs)
    L_lad = int(n_cold)
    n_in = max(1, int(n_inner))

    u_grid = np.linspace(0.0, 1.0, R)
    taus_np = u_grid**2.5
    taus_np[0], taus_np[-1] = 0.0, 1.0

    key = jr.PRNGKey(seed)
    k_z0, k_init, k_p, k_run = jr.split(key, 4)
    z0_prior = _init_z0_prior_vec(model, k_z0)
    zeta0 = jr.normal(k_init, shape=(L_lad, R, model.J), dtype=jnp.float64)
    if init_mode == "bayes":
        assert bayes_init_zetas is not None and len(bayes_init_zetas) > 0
        idx = np.arange(L_lad) % len(bayes_init_zetas)
        zeta0 = zeta0.at[:, R - 1].set(jnp.asarray(bayes_init_zetas[idx], dtype=jnp.float64))
        z0_b = jnp.mean(
            model.normalized_phi_from_F(
                model.f_tr_from_zeta(jnp.asarray(bayes_init_zetas, dtype=jnp.float64))
            ),
            axis=0,
        )
        z0 = 0.5 * z0_b + 0.5 * z0_prior
    else:
        z0 = z0_prior

    p0 = jr.normal(k_p, shape=(L_lad, R, model.J), dtype=jnp.float64)
    log_eps0 = jnp.full((R,), math.log(0.45), dtype=jnp.float64)

    t_ramp = max(1, int(0.10 * T))
    t_adapt = max(1, int(0.40 * T)) if adapt_ladder else max(1, int(0.20 * T))
    t_tail_start = int((2 * T) // 3)
    t_tail_len = T - t_tail_start
    n_snaps = max(1, (m_draw + L_lad - 1) // L_lad)
    tail_stride = max(1, t_tail_len // n_snaps)
    n_tail_chunks = max(1, t_tail_len // tail_stride)
    t_prefix = T - n_tail_chunks * tail_stride

    pair_idx = jnp.arange(R - 1)
    base_idx = jnp.broadcast_to(jnp.arange(R)[None, :], (L_lad, R))
    lad_rows = jnp.arange(L_lad)[:, None]
    eigvals = model.eigvals

    def _step_one(taus_in, carry, t_idx):
        zeta_lr, p_lr, zd, log_eps_r, k = carry
        k, k_reg, k_hmc, k_sw = jr.split(k, 4)
        frac = jnp.minimum(1.0, (t_idx.astype(jnp.float64) + 1.0) / float(t_ramp))
        lam_t = lam * (0.2 + 0.8 * frac)
        eps_r = jnp.exp(log_eps_r)

        zeta_lr = zeta_lr.at[:, 0].set(jr.normal(k_reg, shape=(L_lad, model.J), dtype=jnp.float64))
        keys_r = jr.split(k_hmc, R)

        def _upd_rung(z_l, p_l, tau_r, d_r, kr):
            scale_r = tau_r * lam_ratio

            def _pot_r(zb):
                psi, g, _ = model.efp_tilt_and_grad(zb, zd, lam_t, z_floor=z_floor)
                return tau_r * psi, tau_r * g

            def _in_r(ic, _):
                za, pa, ki, a_acc = ic
                ki, ks = jr.split(ki)
                zb, pb, ap = inf_ghmc_step_diag(
                    za, pa, _pot_r, d_r, eigvals, scale_r, ks,
                    l_lf=l_lf, gamma_mom=gamma_mom, step_jitter=step_jitter,
                )
                return (zb, pb, ki, a_acc + jnp.mean(ap)), None

            (zn, pn, _, a_tot), _ = jax.lax.scan(
                _in_r, (z_l, p_l, kr, jnp.asarray(0.0, dtype=jnp.float64)), None, length=n_in
            )
            is_zero = tau_r == 0.0
            zn = jnp.where(is_zero, z_l, zn)
            acc_out = jnp.where(is_zero, jnp.asarray(1.0, dtype=jnp.float64), a_tot / float(n_in))
            psi_base = model.efp_tilt_only(zn, zd, lam_t, z_floor=z_floor)
            return zn, pn, psi_base, acc_out

        zn_rl, pn_rl, psi_rl, acc_r = jax.vmap(_upd_rung)(
            jnp.swapaxes(zeta_lr, 0, 1), jnp.swapaxes(p_lr, 0, 1), taus_in, eps_r, keys_r
        )
        zeta_lr = jnp.swapaxes(zn_rl, 0, 1)
        p_lr = jnp.swapaxes(pn_rl, 0, 1)
        psi_lr = jnp.swapaxes(psi_rl, 0, 1)

        d_tau = taus_in[1:] - taus_in[:-1]
        parity = t_idx % 2
        log_alpha = d_tau[None, :] * (psi_lr[:, :-1] - psi_lr[:, 1:])
        sw_prob = jnp.exp(jnp.minimum(0.0, log_alpha))
        active = (pair_idx % 2) == parity
        do_swap = (
            jr.uniform(k_sw, shape=(L_lad, R - 1), dtype=jnp.float64) < sw_prob
        ) & active[None, :]
        left_sw = jnp.pad(do_swap, ((0, 0), (0, 1)), constant_values=False)
        right_sw = jnp.pad(do_swap, ((0, 0), (1, 0)), constant_values=False)
        perm = jnp.where(left_sw, base_idx + 1, jnp.where(right_sw, base_idx - 1, base_idx))
        zeta_lr = zeta_lr[lad_rows, perm]
        p_lr = p_lr[lad_rows, perm]

        z_cold = zeta_lr[:, R - 1]
        mu_hat = jnp.mean(model.normalized_phi_from_F(model.f_tr_from_zeta(z_cold)), axis=0)
        gamma_t = jnp.minimum(1.0, gain_c * ((t_idx.astype(jnp.float64) + gain_b) ** (-gain_beta)))
        zd_new = (1.0 - gamma_t) * zd + gamma_t * mu_hat

        eta = 0.08 / jnp.sqrt(1.0 + jnp.maximum(0.0, (t_idx - t_ramp).astype(jnp.float64)) / 25.0)
        le_cand = jnp.clip(log_eps_r + eta * (acc_r - 0.65), math.log(1e-4), math.log(2.5))
        le_new = jnp.where(t_idx < t_adapt, le_cand, log_eps_r)
        mean_sw = jnp.sum(jnp.mean(sw_prob, axis=0) * active.astype(jnp.float64)) / jnp.maximum(
            jnp.sum(active.astype(jnp.float64)), 1.0
        )
        return (zeta_lr, p_lr, zd_new, le_new, k), (
            acc_r[R - 1],
            mean_sw,
            jnp.mean(sw_prob, axis=0),
            active.astype(jnp.float64),
        )

    @jax.jit
    def _run_seg(zc, pm, zd, le, k, t_start, n_arr, taus_in):
        (zf, pf, zdf, lef, kf), (_, _, sw_h, act_h) = jax.lax.scan(
            lambda c, off: _step_one(taus_in, c, t_start + off), (zc, pm, zd, le, k), n_arr
        )
        sw_pair = jnp.sum(sw_h * act_h, axis=0) / jnp.maximum(jnp.sum(act_h, axis=0), 1.0)
        return zf, pf, zdf, lef, kf, sw_pair

    @jax.jit
    def _run_tail(zc, pm, zd, le, k, taus_in):
        def _chunk(carry, c_idx):
            zi, pi, zdi, lei, ki, zs = carry
            t_start = t_prefix + c_idx * tail_stride

            def _in(ic, off):
                za, pa, zda, lea, ka, zsa = ic
                (zb, pb, zdb, leb, kb), (ac, swm, _, _) = _step_one(
                    taus_in, (za, pa, zda, lea, ka), t_start + off
                )
                return (zb, pb, zdb, leb, kb, zsa + zdb), (ac, swm)

            (zf, pf, zdf, lef, kf, zsf), (accs, sws) = jax.lax.scan(
                _in, (zi, pi, zdi, lei, ki, zs), jnp.arange(tail_stride, dtype=jnp.int64)
            )
            return (zf, pf, zdf, lef, kf, zsf), (zf[:, R - 1], jnp.mean(accs), jnp.mean(sws))

        (_, _, zdf, lef, _, z_sum), (z_snaps, accs, sws) = jax.lax.scan(
            _chunk,
            (zc, pm, zd, le, k, jnp.zeros_like(zd)),
            jnp.arange(n_tail_chunks, dtype=jnp.int64),
        )
        z_bar = z_sum / float(n_tail_chunks * tail_stride)
        return zdf, z_bar, jnp.exp(lef[R - 1]), z_snaps, jnp.mean(accs), jnp.mean(sws)

    zp, pp, zdp, lep, kp = zeta0, p0, z0, log_eps0, k_run
    if adapt_ladder and t_adapt > t_ramp:
        zp, pp, zdp, lep, kp, _ = _run_seg(
            zp, pp, zdp, lep, kp, jnp.asarray(0, dtype=jnp.int64),
            jnp.arange(t_ramp, dtype=jnp.int64), jnp.asarray(taus_np, dtype=jnp.float64),
        )
        rd_steps = max(20, (t_adapt - t_ramp) // n_ladder_rounds)
        t_cur = t_ramp
        for rd in range(n_ladder_rounds):
            n_st = rd_steps if rd < n_ladder_rounds - 1 else (t_adapt - t_cur)
            if n_st <= 0:
                break
            zp, pp, zdp, lep, kp, sw_pair = _run_seg(
                zp, pp, zdp, lep, kp, jnp.asarray(t_cur, dtype=jnp.int64),
                jnp.arange(n_st, dtype=jnp.int64), jnp.asarray(taus_np, dtype=jnp.float64),
            )
            t_cur += n_st
            if rd < n_ladder_rounds - 1:
                taus_np = _adapt_pt_ladder_taus(taus_np, 1.0 - np.asarray(sw_pair, dtype=np.float64))
        rem = t_prefix - t_cur
        if rem > 0:
            zp, pp, zdp, lep, kp, _ = _run_seg(
                zp, pp, zdp, lep, kp, jnp.asarray(t_cur, dtype=jnp.int64),
                jnp.arange(rem, dtype=jnp.int64), jnp.asarray(taus_np, dtype=jnp.float64),
            )
    else:
        zp, pp, zdp, lep, kp, _ = _run_seg(
            zp, pp, zdp, lep, kp, jnp.asarray(0, dtype=jnp.int64),
            jnp.arange(t_prefix, dtype=jnp.int64), jnp.asarray(taus_np, dtype=jnp.float64),
        )

    zdf, z_bar, delta_f, z_snaps, acc_t, sw_t = _run_tail(
        zp, pp, zdp, lep, kp, jnp.asarray(taus_np, dtype=jnp.float64)
    )
    z_bar.block_until_ready()
    wall = time.perf_counter() - t0

    z_all = np.asarray(z_snaps, dtype=np.float64).reshape((-1, model.J))
    if len(z_all) > m_draw:
        z_all = z_all[np.linspace(0, len(z_all) - 1, m_draw).astype(int)]
    mu_v, std_v, mu_t, std_t = model.predict_val_test_from_zetas(z_all)
    z_bar_np = np.asarray(z_bar, dtype=np.float64)
    return SinogramEFPResult(
        name=name or f"PT-EFP(Sino,{L_lad}x{R})",
        N=L_lad,
        T=int(T),
        lam=float(lam),
        gain_c=float(gain_c),
        gain_beta=float(gain_beta),
        init_mode=init_mode,
        z_bar=z_bar_np,
        z_final=np.asarray(zdf, dtype=np.float64),
        mu_val_draws=mu_v,
        std_val_draws=std_v,
        mu_test_draws=mu_t,
        std_test_draws=std_t,
        delta_frozen=float(delta_f),
        accept_tail=float(acc_t),
        pt_swap=float(sw_t),
        min_z_bar=float(np.min(z_bar_np)),
        n_floored_z_bar=int(np.sum(z_bar_np < z_floor)),
        wall_time=wall,
    )


def certify_sinogram_deo_nrpt(
    model: SinogramGPModel,
    z_target: np.ndarray,
    lam: float,
    z_floor: float = 1e-4,
    n_ladders: int = 4,
    n_rungs: int = 16,
    n_adapt: int = 600,
    n_keep: int = 1500,
    n_ladder_rounds: int = 5,
    l_lf: int = 5,
    gamma_mom: float = 0.0,
    n_inner: int = 4,
    step_jitter: float = 0.15,
    m_draw: int = 512,
    seed: int = 0,
    target_name: str = "target",
) -> Tuple[CertResult, np.ndarray, np.ndarray]:
    """Ballistic DEO-NRPT certifier on the exact 2D Sinogram GP model.

    Returns `(CertResult, mu_test_draws, std_test_draws)` so frozen-Q_z evaluation uses
    the identical Rao-Blackwellized test predictive std `sqrt(s_test + sigma^2)` as PrO-GP.
    """
    t0 = time.perf_counter()
    lam_ratio = float(lam) / float(model.n_train)
    R = int(n_rungs)
    L_lad = int(n_ladders)
    n_in = max(1, int(n_inner))
    z_j = jnp.asarray(z_target, dtype=jnp.float64)
    eigvals = model.eigvals
    k_diag = min(16, int(model.J))

    u_grid = np.linspace(0.0, 1.0, R)
    taus_np = u_grid**2.5
    taus_np[0], taus_np[-1] = 0.0, 1.0

    key = jr.PRNGKey(seed)
    k_init, k_p, k_run = jr.split(key, 3)
    zeta0 = jr.normal(k_init, shape=(L_lad, R, model.J), dtype=jnp.float64)
    p0 = jr.normal(k_p, shape=(L_lad, R, model.J), dtype=jnp.float64)
    log_eps0 = jnp.full((R,), math.log(0.45), dtype=jnp.float64)

    pair_idx = jnp.arange(R - 1)
    base_idx = jnp.broadcast_to(jnp.arange(R)[None, :], (L_lad, R))
    lad_rows = jnp.arange(L_lad)[:, None]

    def _one_sweep(zeta_lr, p_lr, taus, eps_r, parity, dir_lr, rt_count, ks):
        k_reg, k_hmc, k_sw = jr.split(ks, 3)
        zeta_lr = zeta_lr.at[:, 0].set(jr.normal(k_reg, shape=(L_lad, model.J), dtype=jnp.float64))
        keys_r = jr.split(k_hmc, R)

        def _upd(z_l, p_l, tau_r, d_r, kr):
            scale_r = tau_r * lam_ratio

            def _pr(zb):
                psi, g, _ = model.efp_tilt_and_grad(zb, z_j, lam, z_floor=z_floor)
                return tau_r * psi, tau_r * g

            def _in(ic, _):
                za, pa, ki, aa = ic
                ki, ks_i = jr.split(ki)
                zb, pb, ap = inf_ghmc_step_diag(
                    za, pa, _pr, d_r, eigvals, scale_r, ks_i,
                    l_lf=l_lf, gamma_mom=gamma_mom, step_jitter=step_jitter,
                )
                return (zb, pb, ki, aa + jnp.mean(ap)), None

            (zn, pn, _, at), _ = jax.lax.scan(
                _in, (z_l, p_l, kr, jnp.asarray(0.0, dtype=jnp.float64)), None, length=n_in
            )
            is_z = tau_r == 0.0
            zn = jnp.where(is_z, z_l, zn)
            acc_o = jnp.where(is_z, jnp.asarray(1.0, dtype=jnp.float64), at / float(n_in))
            psi_b = model.efp_tilt_only(zn, z_j, lam, z_floor=z_floor)
            return zn, pn, psi_b, acc_o

        zn_rl, pn_rl, psi_rl, acc_r = jax.vmap(_upd)(
            jnp.swapaxes(zeta_lr, 0, 1), jnp.swapaxes(p_lr, 0, 1), taus, eps_r, keys_r
        )
        zeta_lr = jnp.swapaxes(zn_rl, 0, 1)
        p_lr = jnp.swapaxes(pn_rl, 0, 1)
        psi_lr = jnp.swapaxes(psi_rl, 0, 1)

        d_tau = taus[1:] - taus[:-1]
        sw_p = jnp.exp(jnp.minimum(0.0, d_tau[None, :] * (psi_lr[:, :-1] - psi_lr[:, 1:])))
        active = (pair_idx % 2) == parity
        do_sw = (jr.uniform(k_sw, shape=(L_lad, R - 1), dtype=jnp.float64) < sw_p) & active[None, :]
        lsw = jnp.pad(do_sw, ((0, 0), (0, 1)), constant_values=False)
        rsw = jnp.pad(do_sw, ((0, 0), (1, 0)), constant_values=False)
        perm = jnp.where(lsw, base_idx + 1, jnp.where(rsw, base_idx - 1, base_idx))

        zeta_lr = zeta_lr[lad_rows, perm]
        p_lr = p_lr[lad_rows, perm]
        dir_lr = dir_lr[lad_rows, perm]

        rt_count = rt_count + (dir_lr[:, 0] == -1).astype(jnp.int64)
        dir_lr = dir_lr.at[:, 0].set(1)
        dir_lr = dir_lr.at[:, R - 1].set(jnp.where(dir_lr[:, R - 1] == 1, -1, dir_lr[:, R - 1]))
        return zeta_lr, p_lr, dir_lr, rt_count, acc_r, sw_p, active

    steps_per_round = max(20, n_adapt // n_ladder_rounds)

    @jax.jit
    def _adapt_rd(z_in, p_in, taus_in, le_in, k_in, rd_idx):
        dir0 = jnp.zeros((L_lad, R), dtype=jnp.int8).at[:, 0].set(1)
        rt0 = jnp.zeros((L_lad,), dtype=jnp.int64)

        def _body(carry, si):
            zc, pm, dc, rtc, le, k = carry
            k, ks = jr.split(k)
            zn, pn, dn, rtn, acc_r, sw_p, act = _one_sweep(
                zc, pm, taus_in, jnp.exp(le), si % 2, dc, rtc, ks
            )
            eta = 0.08 / jnp.sqrt(1.0 + (rd_idx * steps_per_round + si).astype(jnp.float64) / 20.0)
            le_n = jnp.clip(le + eta * (acc_r - 0.65), math.log(1e-4), math.log(2.5))
            return (zn, pn, dn, rtn, le_n, k), (sw_p, act.astype(jnp.float64))

        (zf, pf, _, _, lef, kf), (sw_h, act_h) = jax.lax.scan(
            _body, (z_in, p_in, dir0, rt0, le_in, k_in), jnp.arange(steps_per_round, dtype=jnp.int64)
        )
        mean_sw = jnp.sum(sw_h * act_h[:, None, :], axis=(0, 1)) / jnp.maximum(
            jnp.sum(act_h, axis=0) * float(L_lad), 1.0
        )
        return zf, pf, lef, kf, mean_sw

    z_cur, p_cur, le_cur, k_cur = zeta0, p0, log_eps0, k_run
    for rd in range(n_ladder_rounds):
        z_cur, p_cur, le_cur, k_cur, mean_sw = _adapt_rd(
            z_cur, p_cur, jnp.asarray(taus_np, dtype=jnp.float64), le_cur, k_cur, rd
        )
        if rd < n_ladder_rounds - 1:
            taus_np = _adapt_ladder_taus(taus_np, 1.0 - np.asarray(mean_sw, dtype=np.float64))

    taus_f = jnp.asarray(taus_np, dtype=jnp.float64)
    eps_f = jnp.exp(le_cur)
    n_snaps = min(n_keep, max(32, (m_draw + L_lad - 1) // L_lad))
    stride = max(1, n_keep // n_snaps)
    actual_keep = n_snaps * stride

    @jax.jit
    def _run_keep(z_in, p_in, taus_in, eps_in, kk):
        dir0 = jnp.zeros((L_lad, R), dtype=jnp.int8).at[:, 0].set(1)
        rt0 = jnp.zeros((L_lad,), dtype=jnp.int64)
        phi0 = jnp.zeros((L_lad, model.s_train, model.J), dtype=jnp.float64)
        sws0 = jnp.zeros((R - 1,), dtype=jnp.float64)
        swc0 = jnp.zeros((R - 1,), dtype=jnp.float64)

        def _chunk(carry, ci):
            zc, pm, dc, rtc, k, ps, sws, swc = carry
            sbase = ci * stride

            def _in(ic, off):
                zi, pi, di, rti, ki, pa, swa, cnta = ic
                ki, ks = jr.split(ki)
                zn, pn, dn, rtn, acc_r, sw_p, act = _one_sweep(
                    zi, pi, taus_in, eps_in, (sbase + off) % 2, di, rti, ks
                )
                z_c = zn[:, R - 1]
                phi_c = model.normalized_phi_from_F(model.f_tr_from_zeta(z_c))
                swa = swa + jnp.mean(sw_p, axis=0) * act.astype(jnp.float64)
                cnta = cnta + act.astype(jnp.float64)
                return (zn, pn, dn, rtn, ki, pa + phi_c, swa, cnta), acc_r[R - 1]

            (zf, pf, df, rtf, kf, psf, swsf, swcf), accs = jax.lax.scan(
                _in, (zc, pm, dc, rtc, k, ps, sws, swc), jnp.arange(stride, dtype=jnp.int64)
            )
            z_cf = zf[:, R - 1]
            psi_cf = model.efp_tilt_only(z_cf, z_j, lam, z_floor=z_floor)
            lq_c = psi_cf - 0.5 * jnp.sum(z_cf * z_cf, axis=-1)
            diag16 = z_cf[:, :k_diag]  # Already ordered by descending Gauss-Newton eigenvalue!
            return (zf, pf, df, rtf, kf, psf, swsf, swcf), (lq_c, diag16, z_cf, jnp.mean(accs))

        (_, _, _, rt_tot, _, phi_tot, sw_sum, sw_cnt), (lq_h, d16_h, zc_h, acc_h) = jax.lax.scan(
            _chunk,
            (z_in, p_in, dir0, rt0, kk, phi0, sws0, swc0),
            jnp.arange(n_snaps, dtype=jnp.int64),
        )
        return (
            phi_tot / float(actual_keep),
            rt_tot,
            sw_sum / jnp.maximum(sw_cnt, 1.0),
            lq_h,
            d16_h,
            zc_h,
            jnp.mean(acc_h),
        )

    mu_l, rt_tot, sw_r, lq_h, d16_h, zc_h, acc_c = _run_keep(z_cur, p_cur, taus_f, eps_f, k_cur)
    mu_l.block_until_ready()
    wall = time.perf_counter() - t0

    mu_l_np = np.asarray(mu_l, dtype=np.float64)
    gaps = compute_gap_summary(mu_l_np, z_target, z_floor=z_floor)
    lq_np = np.asarray(lq_h, dtype=np.float64).T
    d16_np = np.asarray(d16_h, dtype=np.float64)
    rhat_lq = compute_split_rhat(lq_np)
    rhats_16 = [compute_split_rhat(d16_np[:, :, m].T) for m in range(k_diag)]
    ess_16 = [compute_ess_1d(d16_np[:, :, m].T) for m in range(k_diag)]

    z_all = np.asarray(zc_h, dtype=np.float64).reshape((-1, model.J))
    if len(z_all) > m_draw:
        z_all = z_all[np.linspace(0, len(z_all) - 1, m_draw).astype(int)]
    mu_v, std_v, mu_t, std_t = model.predict_val_test_from_zetas(z_all)
    sw_np = np.asarray(sw_r, dtype=np.float64)

    cert = CertResult(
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
        delta_cold=float(eps_f[R - 1]),
        accept_cold=float(acc_c),
        min_swap=float(np.min(sw_np)),
        mean_swap=float(np.mean(sw_np)),
        total_round_trips=int(np.sum(np.asarray(rt_tot))),
        f_val_draws=mu_v,
        f_test_draws=mu_t,
        sigma_draws=std_t,
        mu_hat=np.mean(mu_l_np, axis=0),
        wall_time=wall,
    )
    return cert, mu_t, std_t
