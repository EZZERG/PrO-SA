"""General finite-dimensional quadratic PrO scores (RFF-MMD & Grid-CRPS) and exact
pairwise particle engines (WGF & McLatchie et al. 2026) for the Theophylline PK & ODE
experiment (`TheophModel`).

Mathematical summary
--------------------
Both RFF-MMD and Grid-CRPS induce a smooth convex quadratic loss on a finite-dimensional
feature expectation m_Q = E_{theta ~ Q}[Phi(theta)] in R^M (in linear space, NOT log space):
  L(z) = (1/2) sum_r W_r (z_r - b_r)^2,
  grad L(z) = W * (z - b),
  D_L(z', z) = (1/2) sum_r W_r (z'_r - z_r)^2,
  eta(z) = -lam * grad L(z) = -lam * W * (z - b),
  log q_tilde_z(theta) = log pi(theta) + <eta(z), Phi(theta)>.

Because Phi_i(theta) depends on theta in R^3 only through the scalar predicted concentration
c_i(theta) = C(t_i; theta, D_i), gradients nabla_theta log q_tilde_z(theta) are computed via a
fused scalar sensitivity s_i = d/dc_i <eta_i, Phi_i(c_i)> without materialising (n, M, 3) tensors.

For the interacting-particle baselines (WGF / McLatchie et al. 2025, and 2026-HMC-MEADS /
McLatchie et al. 2026), we provide the EXACT closed-form pairwise particle energies U_N(theta)
and gradients nabla_{theta^(j)} U_N(theta) (without RFF or grid approximation):
  - Exact MMD:  closed-form Gaussian convolutions tilde_k_1(c, y) and tilde_k_2(c, c').
  - Exact CRPS: closed-form energy-distance identity A(c - y, sigma) - (1/2) A(c - c', sqrt(2) sigma).
"""

from __future__ import annotations

from typing import Any, Dict, Sequence, Tuple
import math
import jax
import jax.numpy as jnp
import numpy as np
from numpy.polynomial.legendre import leggauss

from pro_efp.kernels import (
    DualAveragingState,
    current_step_size,
    init_dual_averaging,
    meads_determine_parameters,
    update_dual_averaging,
)
from pro_efp.models import TheophModel


INV_SQRT_2PI = 1.0 / math.sqrt(2.0 * math.pi)
INV_SQRT_2 = 1.0 / math.sqrt(2.0)
SQRT_2 = math.sqrt(2.0)

DEFAULT_SCORE_CHECKPOINTS = (1250, 2500, 5000, 10000, 20000)

MM_ODE_RK4_UNROLL = 10


def _predict_conc_fast(model: TheophModel, theta: jnp.ndarray) -> jnp.ndarray:
    """Bit-for-bit identical concentration prediction using unrolled RK4 on Tier 2 (`mm_ode`)
    to eliminate nested XLA `lax.scan` kernel-launch overhead on GPU.
    """
    if model.tier == "bateman":
        return model.predict_conc_bateman(theta)

    ka = jnp.exp(theta[0])
    ke = jnp.exp(theta[1])
    V = jnp.exp(theta[2])
    dt = model.dt_rk4
    gamma = model.gamma_mm
    doses = model.subject_dose
    inflow_scale = (doses * ka) / V
    exp_stages = jnp.exp(-ka * model._rk4_t_stages)

    def rhs_from_exp(e_val: jnp.ndarray, c_val: jnp.ndarray) -> jnp.ndarray:
        c_pos = jnp.maximum(c_val, 0.0)
        return inflow_scale * e_val - (ke * c_pos) / (1.0 + gamma * c_pos)

    def rk4_step(c_curr: jnp.ndarray, e_k: jnp.ndarray):
        k1 = rhs_from_exp(e_k[0], c_curr)
        k2 = rhs_from_exp(e_k[1], c_curr + 0.5 * dt * k1)
        k3 = rhs_from_exp(e_k[1], c_curr + 0.5 * dt * k2)
        k4 = rhs_from_exp(e_k[2], c_curr + dt * k3)
        c_next = c_curr + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        return c_next, (c_curr, k1)

    c0 = jnp.zeros((model.S,), dtype=jnp.float64)
    c_final, (c_hist, d_hist) = jax.lax.scan(
        rk4_step, c0, exp_stages, unroll=MM_ODE_RK4_UNROLL
    )
    d_final = rhs_from_exp(exp_stages[-1, 2], c_final)
    c_grid = jnp.concatenate([c_hist, c_final[None, :]], axis=0)
    d_grid = jnp.concatenate([d_hist, d_final[None, :]], axis=0)

    c0_i = c_grid[model._rk4_idx, model._rk4_s_idx]
    c1_i = c_grid[model._rk4_idx + 1, model._rk4_s_idx]
    d0_i = d_grid[model._rk4_idx, model._rk4_s_idx]
    d1_i = d_grid[model._rk4_idx + 1, model._rk4_s_idx]
    c_mat = (
        model._h00 * c0_i
        + model._h10 * d0_i
        + model._h01 * c1_i
        + model._h11 * d1_i
    )
    return c_mat.reshape(-1)


def _predict_conc_and_grad_fast(
    model: TheophModel, theta: jnp.ndarray
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Bit-for-bit identical concentration + sensitivity prediction using unrolled RK4 on Tier 2."""
    if model.tier == "bateman":
        return model.predict_conc_bateman_and_grad(theta)

    ka = jnp.exp(theta[0])
    ke = jnp.exp(theta[1])
    V = jnp.exp(theta[2])
    dt = model.dt_rk4
    gamma = model.gamma_mm
    doses = model.subject_dose
    inflow_scale = (doses * ka) / V
    exp_stages = jnp.exp(-ka * model._rk4_t_stages)
    one_minus_kat_stages = 1.0 - ka * model._rk4_t_stages

    def rhs_with_sens(
        e_val: jnp.ndarray, om_kat: jnp.ndarray, y_val: jnp.ndarray
    ) -> jnp.ndarray:
        c = y_val[:, 0]
        j1 = y_val[:, 1]
        j2 = y_val[:, 2]
        j3 = y_val[:, 3]

        inflow = inflow_scale * e_val
        pos_mask = c > 0.0
        c_pos = jnp.where(pos_mask, c, 0.0)
        inv_denom = 1.0 / (1.0 + gamma * c_pos)
        elim = ke * c_pos * inv_denom

        fc = inflow - elim
        df_dc = jnp.where(pos_mask, -ke * (inv_denom * inv_denom), 0.0)

        fj1 = om_kat * inflow + df_dc * j1
        fj2 = -elim + df_dc * j2
        fj3 = -inflow + df_dc * j3
        return jnp.stack([fc, fj1, fj2, fj3], axis=-1)

    def rk4_step(y_curr: jnp.ndarray, stage_inputs):
        e_k, om_k = stage_inputs
        k1 = rhs_with_sens(e_k[0], om_k[0], y_curr)
        k2 = rhs_with_sens(e_k[1], om_k[1], y_curr + 0.5 * dt * k1)
        k3 = rhs_with_sens(e_k[1], om_k[1], y_curr + 0.5 * dt * k2)
        k4 = rhs_with_sens(e_k[2], om_k[2], y_curr + dt * k3)
        y_next = y_curr + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        return y_next, (y_curr, k1)

    y0 = jnp.zeros((model.S, 4), dtype=jnp.float64)
    y_final, (y_hist, d_hist) = jax.lax.scan(
        rk4_step, y0, (exp_stages, one_minus_kat_stages), unroll=MM_ODE_RK4_UNROLL
    )
    d_final = rhs_with_sens(exp_stages[-1, 2], one_minus_kat_stages[-1, 2], y_final)
    y_grid = jnp.concatenate([y_hist, y_final[None, :, :]], axis=0)
    d_grid = jnp.concatenate([d_hist, d_final[None, :, :]], axis=0)

    y0_i = y_grid[model._rk4_idx, model._rk4_s_idx]
    y1_i = y_grid[model._rk4_idx + 1, model._rk4_s_idx]
    d0_i = d_grid[model._rk4_idx, model._rk4_s_idx]
    d1_i = d_grid[model._rk4_idx + 1, model._rk4_s_idx]
    y_mat = (
        model._h00[:, :, None] * y0_i
        + model._h10[:, :, None] * d0_i
        + model._h01[:, :, None] * y1_i
        + model._h11[:, :, None] * d1_i
    )
    y_flat = y_mat.reshape(-1, 4)
    return y_flat[:, 0], y_flat[:, 1:4]


# ---------------------------------------------------------------------------
# Score 1: Pointwise Conditional MMD (RFF for EFP, Exact Gaussian-convolved for 2026/WGF)
# ---------------------------------------------------------------------------

class TheophRFFMMDScore:
    """Pointwise conditional MMD^2 score on Theophylline:
      L_exact(Q) = (kappa / n) sum_{i=1}^n MMD_k^2(P_{Q,i}, delta_{y_i}),
    with 1D Gaussian RBF kernel k(y, y') = exp(-(y - y')^2 / (2 ell^2)), where
    P_{Q,i} = int N(c_i(theta), sigma^2) dQ(theta).

    EFP uses RFF approximation with R frequencies per observation i (2R cos/sin features):
      Phi_{i,r}^cos(theta) = R^{-1/2} exp(-0.5 * omega_{i,r}^2 * sigma^2) cos(omega_{i,r} (c_i(theta) - y_i)),
      Phi_{i,r}^sin(theta) = R^{-1/2} exp(-0.5 * omega_{i,r}^2 * sigma^2) sin(omega_{i,r} (c_i(theta) - y_i)),
      b_{i,r} = (R^{-1/2}, 0),  W = (2 * kappa / n) * I.

    WGF and 2026-HMC-MEADS use the exact closed-form pairwise MMD without RFF.
    """

    def __init__(
        self,
        model: TheophModel,
        ell: float = 1.4,
        n_rff: int = 64,
        kappa: float = 1.0,
        lam: float | None = None,
        rff_seed: int = 20261130,
        shared_rff: bool = False,
    ):
        self.score_name = "mmd"
        self.model = model
        self.n = int(model.n_obs)
        self.d = int(model.d)
        self.sigma = float(model.sigma_obs)
        self.sigma_sq = float(model.sigma_obs_sq)
        self.y = jnp.asarray(model.y, dtype=jnp.float64)
        self.ell = float(ell)
        self.ell_sq = self.ell ** 2
        self.kappa = float(kappa)
        self.lam = float(lam) if lam is not None else float(model.lam)
        self.n_rff = int(n_rff)
        self.rff_seed = int(rff_seed)
        self.shared_rff = bool(shared_rff)

        # Draw deterministic RFF frequencies omega ~ N(0, 1 / ell^2)
        rng = np.random.default_rng(self.rff_seed)
        if self.shared_rff:
            om_1d = rng.normal(0.0, 1.0 / self.ell, size=(self.n_rff,))
            om_np = np.broadcast_to(om_1d[None, :], (self.n, self.n_rff)).copy()
        else:
            om_np = rng.normal(0.0, 1.0 / self.ell, size=(self.n, self.n_rff))

        damp_np = (1.0 / math.sqrt(float(self.n_rff))) * np.exp(
            -0.5 * (om_np ** 2) * self.sigma_sq
        )
        b_np = np.zeros((self.n, 2 * self.n_rff), dtype=np.float64)
        b_np[:, : self.n_rff] = 1.0 / math.sqrt(float(self.n_rff))

        self.omegas_np = om_np
        self.damp_np = damp_np
        self.target_b_np = b_np
        self.W_scalar = 2.0 * self.kappa / float(self.n)
        self.W_diag_np = np.full((self.n, 2 * self.n_rff), self.W_scalar, dtype=np.float64)
        self.z_shape = (self.n, 2 * self.n_rff)

        self.omegas = jnp.asarray(om_np, dtype=jnp.float64)        # (n, R)
        self.damp = jnp.asarray(damp_np, dtype=jnp.float64)        # (n, R)
        self.om_damp = self.omegas * self.damp                     # (n, R)
        self.target_b = jnp.asarray(b_np, dtype=jnp.float64)       # (n, 2R)
        self.W_diag = jnp.asarray(self.W_diag_np, dtype=jnp.float64)

        # Exact Gaussian-convolution constants
        self._v1 = self.ell_sq + self.sigma_sq
        self._v2 = self.ell_sq + 2.0 * self.sigma_sq
        self._pref1 = math.sqrt(self.ell_sq / self._v1)
        self._pref2 = math.sqrt(self.ell_sq / self._v2)

    # ---- Surrogate (RFF) feature map, loss, Bregman, tilt ----

    def phi_from_conc(self, c: jnp.ndarray) -> jnp.ndarray:
        """Map predicted concentrations c (..., n) -> RFF features (..., n, 2R)."""
        diff = c - self.y  # (..., n)
        arg = diff[..., None] * self.omegas  # (..., n, R)
        c_part = jnp.cos(arg) * self.damp
        s_part = jnp.sin(arg) * self.damp
        return jnp.concatenate([c_part, s_part], axis=-1)

    def bank_mu_hat_from_conc(self, c_bank: jnp.ndarray) -> jnp.ndarray:
        """Mean RFF feature vector over particle bank c_bank (N, n) -> (n, 2R)."""
        return jnp.mean(self.phi_from_conc(c_bank), axis=0)

    def eta_from_z(self, z: jnp.ndarray) -> jnp.ndarray:
        """Natural tilt parameter eta(z) = -lam * grad L(z) = -(2*kappa*lam/n) * (z - b)."""
        return -(self.lam * self.W_scalar) * (z - self.target_b)

    def loss(self, z: jnp.ndarray) -> jnp.ndarray:
        """Surrogate RFF-MMD loss L(z) = (kappa / n) ||z - b||_2^2."""
        diff = z - self.target_b
        return (self.kappa / float(self.n)) * jnp.sum(diff * diff)

    def bregman_div(self, z_prime: jnp.ndarray, z: jnp.ndarray) -> jnp.ndarray:
        """Symmetric quadratic Bregman divergence D_L(z', z) = (kappa / n) ||z' - z||_2^2."""
        diff = z_prime - z
        return (self.kappa / float(self.n)) * jnp.sum(diff * diff)

    def tilt_potential_from_conc_eta(self, c: jnp.ndarray, eta: jnp.ndarray) -> jnp.ndarray:
        """Compute <eta, Phi(c)> for precomputed eta: (n, 2R)."""
        R = self.n_rff
        eta_c = eta[:, :R]
        eta_s = eta[:, R:]
        arg = (c - self.y)[:, None] * self.omegas  # (n, R)
        return jnp.sum((eta_c * jnp.cos(arg) + eta_s * jnp.sin(arg)) * self.damp)

    def tilt_potential_and_dc_from_conc_eta(
        self, c: jnp.ndarray, eta: jnp.ndarray
    ) -> Tuple[jnp.ndarray, jnp.ndarray]:
        """Fused <eta, Phi(c)> and d/dc_i <eta, Phi(c)> for precomputed eta: (n, 2R)."""
        R = self.n_rff
        eta_c = eta[:, :R]
        eta_s = eta[:, R:]
        arg = (c - self.y)[:, None] * self.omegas  # (n, R)
        cos_a = jnp.cos(arg)
        sin_a = jnp.sin(arg)
        pot = jnp.sum((eta_c * cos_a + eta_s * sin_a) * self.damp)
        dc = jnp.sum((-eta_c * sin_a + eta_s * cos_a) * self.om_damp, axis=-1)  # (n,)
        return pot, dc

    def tilt_potential_from_conc(self, c: jnp.ndarray, z: jnp.ndarray) -> jnp.ndarray:
        """Compute <eta(z), Phi(c)> for single particle c: (n,), z: (n, 2R)."""
        return self.tilt_potential_from_conc_eta(c, self.eta_from_z(z))

    def tilt_potential_and_dc_from_conc(
        self, c: jnp.ndarray, z: jnp.ndarray
    ) -> Tuple[jnp.ndarray, jnp.ndarray]:
        """Fused <eta(z), Phi(c)> and d/dc_i <eta(z), Phi(c)> for c: (n,), z: (n, 2R)."""
        return self.tilt_potential_and_dc_from_conc_eta(c, self.eta_from_z(z))

    def log_q_tilde_from_cached_conc_eta(
        self, theta: jnp.ndarray, c: jnp.ndarray, eta: jnp.ndarray
    ) -> jnp.ndarray:
        return self.model.log_prior(theta) + self.tilt_potential_from_conc_eta(c, eta)

    def tilt_dc_only_from_conc_eta(self, c: jnp.ndarray, eta: jnp.ndarray) -> jnp.ndarray:
        """Compute d/dc_i <eta, Phi(c)> without computing the scalar potential."""
        R = self.n_rff
        eta_c = eta[:, :R]
        eta_s = eta[:, R:]
        arg = (c - self.y)[:, None] * self.omegas
        return jnp.sum((-eta_c * jnp.sin(arg) + eta_s * jnp.cos(arg)) * self.om_damp, axis=-1)

    def grad_log_q_tilde_from_cached_conc_eta(
        self,
        grad_log_prior: jnp.ndarray,
        c: jnp.ndarray,
        grad_c: jnp.ndarray,
        eta: jnp.ndarray,
    ) -> jnp.ndarray:
        dc = self.tilt_dc_only_from_conc_eta(c, eta)
        return grad_log_prior + jnp.einsum("i,id->d", dc, grad_c)

    def predict_conc(self, theta: jnp.ndarray) -> jnp.ndarray:
        return _predict_conc_fast(self.model, theta)

    def predict_conc_and_grad(self, theta: jnp.ndarray) -> Tuple[jnp.ndarray, jnp.ndarray]:
        return _predict_conc_and_grad_fast(self.model, theta)

    def grad_log_q_tilde_only_eta(self, theta: jnp.ndarray, eta: jnp.ndarray) -> jnp.ndarray:
        _, glp = self.model.log_prior_and_grad(theta)
        c, grad_c = self.predict_conc_and_grad(theta)
        dc = self.tilt_dc_only_from_conc_eta(c, eta)
        return glp + jnp.einsum("i,id->d", dc, grad_c)

    def log_q_tilde_only_eta(
        self, theta: jnp.ndarray, eta: jnp.ndarray
    ) -> Tuple[jnp.ndarray, jnp.ndarray]:
        c = self.predict_conc(theta)
        lq = self.model.log_prior(theta) + self.tilt_potential_from_conc_eta(c, eta)
        return lq, c

    def log_q_tilde_and_grad_eta(
        self, theta: jnp.ndarray, eta: jnp.ndarray
    ) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
        lp, glp = self.model.log_prior_and_grad(theta)
        c, grad_c = self.predict_conc_and_grad(theta)
        pot, dc = self.tilt_potential_and_dc_from_conc_eta(c, eta)
        lq = lp + pot
        grad_lq = glp + jnp.einsum("i,id->d", dc, grad_c)
        return lq, grad_lq, c

    def log_q_tilde_from_cached_conc(
        self, theta: jnp.ndarray, c: jnp.ndarray, z: jnp.ndarray
    ) -> jnp.ndarray:
        return self.log_q_tilde_from_cached_conc_eta(theta, c, self.eta_from_z(z))

    def grad_log_q_tilde_from_cached_conc(
        self,
        grad_log_prior: jnp.ndarray,
        c: jnp.ndarray,
        grad_c: jnp.ndarray,
        z: jnp.ndarray,
    ) -> jnp.ndarray:
        return self.grad_log_q_tilde_from_cached_conc_eta(grad_log_prior, c, grad_c, self.eta_from_z(z))

    def log_q_tilde_only(
        self, theta: jnp.ndarray, z: jnp.ndarray
    ) -> Tuple[jnp.ndarray, jnp.ndarray]:
        return self.log_q_tilde_only_eta(theta, self.eta_from_z(z))

    def log_q_tilde_and_grad(
        self, theta: jnp.ndarray, z: jnp.ndarray
    ) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
        return self.log_q_tilde_and_grad_eta(theta, self.eta_from_z(z))

    # ---- Surrogate finite-particle energy U_N (for T2 identity verification) ----

    def surrogate_bank_energy_and_grad_U_N(
        self, theta_bank: jnp.ndarray
    ) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
        N = theta_bank.shape[0]
        lps, glps = jax.vmap(self.model.log_prior_and_grad)(theta_bank)
        c_bank, grad_c_bank = jax.vmap(self.predict_conc_and_grad)(theta_bank)
        mu_hat = self.bank_mu_hat_from_conc(c_bank)
        U_N = -jnp.sum(lps) + float(N) * self.lam * self.loss(mu_hat)
        grad_lq = jax.vmap(
            lambda glp, c, gc: self.grad_log_q_tilde_from_cached_conc(glp, c, gc, mu_hat)
        )(glps, c_bank, grad_c_bank)
        return U_N, -grad_lq, c_bank, mu_hat

    # ---- Exact MMD pairwise energy & gradient (NO RFF; for WGF & 2026-HMC-MEADS) ----

    def exact_mmd_loss_from_conc_bank(self, c_bank: jnp.ndarray) -> jnp.ndarray:
        """Exact L_MMD(hat_Q_N) = (kappa/n) sum_i [ (1/N^2) sum_{j,l} k2(c_{j,i}, c_{l,i})
                                                   - (2/N) sum_j k1(c_{j,i}, y_i) + 1 ].
        c_bank: shape (N, n).
        """
        diff1 = c_bank - self.y[None, :]  # (N, n)
        k1 = self._pref1 * jnp.exp(-0.5 * (diff1 * diff1) / self._v1)  # (N, n)
        diff2 = c_bank[:, None, :] - c_bank[None, :, :]  # (N, N, n)
        k2 = self._pref2 * jnp.exp(-0.5 * (diff2 * diff2) / self._v2)  # (N, N, n)
        per_obs = jnp.mean(k2, axis=(0, 1)) - 2.0 * jnp.mean(k1, axis=0) + 1.0  # (n,)
        return self.kappa * jnp.mean(per_obs)

    def exact_bank_grad_U_N_from_cached(
        self,
        grad_log_prior_bank: jnp.ndarray,
        c_bank: jnp.ndarray,
        grad_c_bank: jnp.ndarray,
    ) -> jnp.ndarray:
        """Exact gradient nabla_{theta^(j)} U_N^{MMD,exact}(theta_bank) from cached forward passes."""
        diff1 = c_bank - self.y[None, :]  # (N, n)
        k1 = self._pref1 * jnp.exp(-0.5 * (diff1 * diff1) / self._v1)
        term1 = (diff1 / self._v1) * k1  # (N, n)

        diff2 = c_bank[:, None, :] - c_bank[None, :, :]  # (N, N, n)
        k2 = self._pref2 * jnp.exp(-0.5 * (diff2 * diff2) / self._v2)
        term2 = jnp.mean((diff2 / self._v2) * k2, axis=1)  # (N, n)

        dU_dc = (2.0 * self.kappa * self.lam / float(self.n)) * (term1 - term2)  # (N, n)
        return -grad_log_prior_bank + jnp.einsum("ji,jid->jd", dU_dc, grad_c_bank)

    def exact_bank_grad_U_N_only(self, theta_bank: jnp.ndarray) -> jnp.ndarray:
        """Exact gradient nabla U_N^{MMD,exact}(theta_bank) without computing scalar U_N."""
        _, glps = jax.vmap(self.model.log_prior_and_grad)(theta_bank)
        c_bank, grad_c_bank = jax.vmap(self.predict_conc_and_grad)(theta_bank)
        return self.exact_bank_grad_U_N_from_cached(glps, c_bank, grad_c_bank)

    def exact_bank_energy_and_grad_U_N(
        self, theta_bank: jnp.ndarray
    ) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
        """Exact finite-particle Gibbs energy U_N and gradient for McLatchie et al. (2026)
        using direct pairwise particle interactions (no RFF).
        """
        N = theta_bank.shape[0]
        lps, glps = jax.vmap(self.model.log_prior_and_grad)(theta_bank)
        c_bank, grad_c_bank = jax.vmap(self.predict_conc_and_grad)(theta_bank)

        diff1 = c_bank - self.y[None, :]  # (N, n)
        k1 = self._pref1 * jnp.exp(-0.5 * (diff1 * diff1) / self._v1)  # (N, n)
        diff2 = c_bank[:, None, :] - c_bank[None, :, :]  # (N, N, n)
        k2 = self._pref2 * jnp.exp(-0.5 * (diff2 * diff2) / self._v2)  # (N, N, n)

        per_obs = jnp.mean(k2, axis=(0, 1)) - 2.0 * jnp.mean(k1, axis=0) + 1.0
        L_exact = self.kappa * jnp.mean(per_obs)
        U_N = -jnp.sum(lps) + float(N) * self.lam * L_exact

        term1 = (diff1 / self._v1) * k1
        term2 = jnp.mean((diff2 / self._v2) * k2, axis=1)
        dU_dc = (2.0 * self.kappa * self.lam / float(self.n)) * (term1 - term2)
        grad_U_N = -glps + jnp.einsum("ji,jid->jd", dU_dc, grad_c_bank)
        return U_N, grad_U_N, c_bank

    # ---- Exact spectral factorization for 3D quadrature reference (machine precision) ----

    def get_exact_spectral_spec(
        self, n_trap: int = 220, om_max: float | None = None
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Poisson-summation spectral trapezoidal nodes (omegas, weights) on [0, om_max]
        factoring tilde_k_1 and tilde_k_2 to ~1e-15 accuracy for all |delta c| <= 200 mg/L.
        """
        if om_max is None:
            om_max = 8.4 / self.ell  # = 6.0 at ell = 1.4
        h = float(om_max) / float(n_trap)
        om = np.arange(n_trap, dtype=np.float64) * h
        wt = h * (self.ell / math.sqrt(2.0 * math.pi)) * np.exp(-0.5 * (self.ell * om) ** 2)
        wt[1:] *= 2.0
        return om, wt


# ---------------------------------------------------------------------------
# Score 2: Pointwise CRPS (Split-GL Grid for EFP, Exact Energy-Distance for 2026/WGF)
# ---------------------------------------------------------------------------

def _abs_normal_mean_jnp(m: jnp.ndarray, s: float) -> jnp.ndarray:
    """Exact E[|Z|] for Z ~ N(m, s^2): 2*s*phi(m/s) + m*erf(m / (sqrt(2)*s))."""
    u = m / s
    phi = INV_SQRT_2PI * jnp.exp(-0.5 * u * u)
    return 2.0 * s * phi + m * jax.scipy.special.erf(u * INV_SQRT_2)


def build_split_gl_crps_grid(
    y: np.ndarray,
    n_lo: int = 50,
    n_hi: int = 50,
    a_lo: float = -4.0,
    b_hi: float = 30.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Construct per-observation Split Gauss-Legendre threshold grid [a_lo, y_i] U [y_i, b_hi].
    Returns (u_grid, u_weights, target_b) each of shape (n, n_lo + n_hi).
    """
    y_np = np.asarray(y, dtype=np.float64)
    n = y_np.shape[0]
    gx1, gw1 = leggauss(n_lo)
    gx2, gw2 = leggauss(n_hi)
    M = n_lo + n_hi
    u = np.empty((n, M), dtype=np.float64)
    w = np.empty((n, M), dtype=np.float64)
    b = np.zeros((n, M), dtype=np.float64)
    for i in range(n):
        yi = float(y_np[i])
        u[i, :n_lo] = 0.5 * (yi - a_lo) * gx1 + 0.5 * (yi + a_lo)
        w[i, :n_lo] = 0.5 * (yi - a_lo) * gw1
        u[i, n_lo:] = 0.5 * (b_hi - yi) * gx2 + 0.5 * (b_hi + yi)
        w[i, n_lo:] = 0.5 * (b_hi - yi) * gw2
        b[i, n_lo:] = 1.0
    return u, w, b


def build_exact_ref_crps_grid(
    y: np.ndarray,
    n_lo: int = 80,
    n_mid: int = 100,
    n_hi: int = 40,
    a_lo: float = -5.0,
    b_mid: float = 35.0,
    b_hi: float = 195.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Composite 3-segment Split Gauss-Legendre grid covering [a_lo, y_i] U [y_i, b_mid] U [b_mid, b_hi]
    for machine-precision exact CRPS reference solves across the full +-5*sigma_0 GL box.
    """
    y_np = np.asarray(y, dtype=np.float64)
    n = y_np.shape[0]
    gx1, gw1 = leggauss(n_lo)
    gx2, gw2 = leggauss(n_mid)
    gx3, gw3 = leggauss(n_hi)
    M = n_lo + n_mid + n_hi
    u = np.empty((n, M), dtype=np.float64)
    w = np.empty((n, M), dtype=np.float64)
    b = np.zeros((n, M), dtype=np.float64)
    for i in range(n):
        yi = float(y_np[i])
        u[i, :n_lo] = 0.5 * (yi - a_lo) * gx1 + 0.5 * (yi + a_lo)
        w[i, :n_lo] = 0.5 * (yi - a_lo) * gw1
        u[i, n_lo : n_lo + n_mid] = 0.5 * (b_mid - yi) * gx2 + 0.5 * (b_mid + yi)
        w[i, n_lo : n_lo + n_mid] = 0.5 * (b_mid - yi) * gw2
        u[i, n_lo + n_mid :] = 0.5 * (b_hi - b_mid) * gx3 + 0.5 * (b_hi + b_mid)
        w[i, n_lo + n_mid :] = 0.5 * (b_hi - b_mid) * gw3
        b[i, n_lo:] = 1.0
    return u, w, b


class TheophGridCRPSScore:
    """Pointwise CRPS score on Theophylline:
      L_exact(Q) = (1 / n) sum_{i=1}^n int_{-inf}^{inf} (F_{Q,i}(u) - 1{y_i <= u})^2 du
                 = (1 / n) sum_{i=1}^n [ E_{Y ~ P_{Q,i}}[|Y - y_i|] - 0.5 E_{Y,Y' ~ P_{Q,i}}[|Y - Y'|] ].

    EFP uses the threshold-CDF grid discretization on G = n_lo + n_hi = 100 Split Gauss-Legendre
    points per observation i on [a_lo, y_i] U [y_i, b_hi]:
      Phi_{i,g}(theta) = Phi_N((u_{i,g} - c_i(theta)) / sigma),
      L_grid(z) = (1 / n) sum_{i,g} w_{i,g} (z_{i,g} - b_{i,g})^2.

    WGF and 2026-HMC-MEADS use the exact closed-form pairwise energy-distance CRPS without grid.
    """

    def __init__(
        self,
        model: TheophModel,
        n_lo: int = 50,
        n_hi: int = 50,
        a_lo: float = -4.0,
        b_hi: float = 30.0,
        lam: float | None = None,
    ):
        self.score_name = "crps"
        self.model = model
        self.n = int(model.n_obs)
        self.d = int(model.d)
        self.sigma = float(model.sigma_obs)
        self.inv_sigma = 1.0 / self.sigma
        self.y = jnp.asarray(model.y, dtype=jnp.float64)
        self.lam = float(lam) if lam is not None else float(model.lam)
        self.n_lo = int(n_lo)
        self.n_hi = int(n_hi)
        self.n_grid = self.n_lo + self.n_hi
        self.a_lo = float(a_lo)
        self.b_hi = float(b_hi)

        u_np, w_np, b_np = build_split_gl_crps_grid(
            np.asarray(model.y, dtype=np.float64),
            n_lo=self.n_lo,
            n_hi=self.n_hi,
            a_lo=self.a_lo,
            b_hi=self.b_hi,
        )
        self.u_grid_np = u_np
        self.u_weights_np = w_np
        self.target_b_np = b_np
        self.W_diag_np = (2.0 / float(self.n)) * w_np
        self.z_shape = (self.n, self.n_grid)

        self.u_grid = jnp.asarray(u_np, dtype=jnp.float64)          # (n, G)
        self.u_weights = jnp.asarray(w_np, dtype=jnp.float64)       # (n, G)
        self.target_b = jnp.asarray(b_np, dtype=jnp.float64)        # (n, G)
        self.W_diag = jnp.asarray(self.W_diag_np, dtype=jnp.float64)  # (n, G)

    # ---- Surrogate (Grid) feature map, loss, Bregman, tilt ----

    def phi_from_conc(self, c: jnp.ndarray) -> jnp.ndarray:
        """Map predicted concentrations c (..., n) -> CDF features (..., n, G)."""
        return jax.scipy.special.ndtr((self.u_grid - c[..., None]) * self.inv_sigma)

    def bank_mu_hat_from_conc(self, c_bank: jnp.ndarray) -> jnp.ndarray:
        """Mean CDF grid vector over particle bank c_bank (N, n) -> (n, G)."""
        return jnp.mean(self.phi_from_conc(c_bank), axis=0)

    def eta_from_z(self, z: jnp.ndarray) -> jnp.ndarray:
        """Natural tilt parameter eta(z) = -lam * W * (z - b)."""
        return -(self.lam * self.W_diag) * (z - self.target_b)

    def loss(self, z: jnp.ndarray) -> jnp.ndarray:
        """Surrogate Grid-CRPS loss L(z) = (1/n) sum_{i,g} w_{i,g} (z_{i,g} - b_{i,g})^2."""
        diff = z - self.target_b
        return (1.0 / float(self.n)) * jnp.sum(self.u_weights * (diff * diff))

    def bregman_div(self, z_prime: jnp.ndarray, z: jnp.ndarray) -> jnp.ndarray:
        """Symmetric quadratic Bregman divergence D_L(z', z) = (1/n) sum w_{i,g} (z'_{i,g} - z_{i,g})^2."""
        diff = z_prime - z
        return (1.0 / float(self.n)) * jnp.sum(self.u_weights * (diff * diff))

    def tilt_potential_from_conc_eta(self, c: jnp.ndarray, eta: jnp.ndarray) -> jnp.ndarray:
        F = jax.scipy.special.ndtr((self.u_grid - c[:, None]) * self.inv_sigma)
        return jnp.sum(eta * F)

    def tilt_potential_and_dc_from_conc_eta(
        self, c: jnp.ndarray, eta: jnp.ndarray
    ) -> Tuple[jnp.ndarray, jnp.ndarray]:
        arg = (self.u_grid - c[:, None]) * self.inv_sigma  # (n, G)
        F = jax.scipy.special.ndtr(arg)
        pdf = INV_SQRT_2PI * jnp.exp(-0.5 * (arg * arg))
        pot = jnp.sum(eta * F)
        dc = -self.inv_sigma * jnp.sum(eta * pdf, axis=-1)  # (n,)
        return pot, dc

    def tilt_potential_from_conc(self, c: jnp.ndarray, z: jnp.ndarray) -> jnp.ndarray:
        return self.tilt_potential_from_conc_eta(c, self.eta_from_z(z))

    def tilt_potential_and_dc_from_conc(
        self, c: jnp.ndarray, z: jnp.ndarray
    ) -> Tuple[jnp.ndarray, jnp.ndarray]:
        return self.tilt_potential_and_dc_from_conc_eta(c, self.eta_from_z(z))

    def log_q_tilde_from_cached_conc_eta(
        self, theta: jnp.ndarray, c: jnp.ndarray, eta: jnp.ndarray
    ) -> jnp.ndarray:
        return self.model.log_prior(theta) + self.tilt_potential_from_conc_eta(c, eta)

    def tilt_dc_only_from_conc_eta(self, c: jnp.ndarray, eta: jnp.ndarray) -> jnp.ndarray:
        """Compute d/dc_i <eta, Phi(c)> using only Gaussian pdf (skipping ndtr/erfc)."""
        arg = (self.u_grid - c[:, None]) * self.inv_sigma
        pdf = INV_SQRT_2PI * jnp.exp(-0.5 * (arg * arg))
        return -self.inv_sigma * jnp.sum(eta * pdf, axis=-1)

    def grad_log_q_tilde_from_cached_conc_eta(
        self,
        grad_log_prior: jnp.ndarray,
        c: jnp.ndarray,
        grad_c: jnp.ndarray,
        eta: jnp.ndarray,
    ) -> jnp.ndarray:
        dc = self.tilt_dc_only_from_conc_eta(c, eta)
        return grad_log_prior + jnp.einsum("i,id->d", dc, grad_c)

    def predict_conc(self, theta: jnp.ndarray) -> jnp.ndarray:
        return _predict_conc_fast(self.model, theta)

    def predict_conc_and_grad(self, theta: jnp.ndarray) -> Tuple[jnp.ndarray, jnp.ndarray]:
        return _predict_conc_and_grad_fast(self.model, theta)

    def grad_log_q_tilde_only_eta(self, theta: jnp.ndarray, eta: jnp.ndarray) -> jnp.ndarray:
        _, glp = self.model.log_prior_and_grad(theta)
        c, grad_c = self.predict_conc_and_grad(theta)
        dc = self.tilt_dc_only_from_conc_eta(c, eta)
        return glp + jnp.einsum("i,id->d", dc, grad_c)

    def log_q_tilde_only_eta(
        self, theta: jnp.ndarray, eta: jnp.ndarray
    ) -> Tuple[jnp.ndarray, jnp.ndarray]:
        c = self.predict_conc(theta)
        lq = self.model.log_prior(theta) + self.tilt_potential_from_conc_eta(c, eta)
        return lq, c

    def log_q_tilde_and_grad_eta(
        self, theta: jnp.ndarray, eta: jnp.ndarray
    ) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
        lp, glp = self.model.log_prior_and_grad(theta)
        c, grad_c = self.predict_conc_and_grad(theta)
        pot, dc = self.tilt_potential_and_dc_from_conc_eta(c, eta)
        lq = lp + pot
        grad_lq = glp + jnp.einsum("i,id->d", dc, grad_c)
        return lq, grad_lq, c

    def log_q_tilde_from_cached_conc(
        self, theta: jnp.ndarray, c: jnp.ndarray, z: jnp.ndarray
    ) -> jnp.ndarray:
        return self.log_q_tilde_from_cached_conc_eta(theta, c, self.eta_from_z(z))

    def grad_log_q_tilde_from_cached_conc(
        self,
        grad_log_prior: jnp.ndarray,
        c: jnp.ndarray,
        grad_c: jnp.ndarray,
        z: jnp.ndarray,
    ) -> jnp.ndarray:
        return self.grad_log_q_tilde_from_cached_conc_eta(grad_log_prior, c, grad_c, self.eta_from_z(z))

    def log_q_tilde_only(
        self, theta: jnp.ndarray, z: jnp.ndarray
    ) -> Tuple[jnp.ndarray, jnp.ndarray]:
        return self.log_q_tilde_only_eta(theta, self.eta_from_z(z))

    def log_q_tilde_and_grad(
        self, theta: jnp.ndarray, z: jnp.ndarray
    ) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
        return self.log_q_tilde_and_grad_eta(theta, self.eta_from_z(z))

    # ---- Surrogate finite-particle energy U_N (for T2 identity verification) ----

    def surrogate_bank_energy_and_grad_U_N(
        self, theta_bank: jnp.ndarray
    ) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
        N = theta_bank.shape[0]
        lps, glps = jax.vmap(self.model.log_prior_and_grad)(theta_bank)
        c_bank, grad_c_bank = jax.vmap(self.predict_conc_and_grad)(theta_bank)
        mu_hat = self.bank_mu_hat_from_conc(c_bank)
        U_N = -jnp.sum(lps) + float(N) * self.lam * self.loss(mu_hat)
        grad_lq = jax.vmap(
            lambda glp, c, gc: self.grad_log_q_tilde_from_cached_conc(glp, c, gc, mu_hat)
        )(glps, c_bank, grad_c_bank)
        return U_N, -grad_lq, c_bank, mu_hat

    # ---- Exact CRPS pairwise energy & gradient (NO grid; for WGF & 2026-HMC-MEADS) ----

    def exact_crps_loss_from_conc_bank(self, c_bank: jnp.ndarray) -> jnp.ndarray:
        """Exact L_CRPS(hat_Q_N) = (1/n) sum_i [ (1/N) sum_j A(c_{j,i} - y_i, sigma)
                                                - (1/(2 N^2)) sum_{j,l} A(c_{j,i} - c_{l,i}, sqrt(2)*sigma) ].
        """
        diff1 = c_bank - self.y[None, :]  # (N, n)
        a1 = _abs_normal_mean_jnp(diff1, self.sigma)  # (N, n)
        diff2 = c_bank[:, None, :] - c_bank[None, :, :]  # (N, N, n)
        a2 = _abs_normal_mean_jnp(diff2, SQRT_2 * self.sigma)  # (N, N, n)
        per_obs = jnp.mean(a1, axis=0) - 0.5 * jnp.mean(a2, axis=(0, 1))
        return jnp.mean(per_obs)

    def exact_bank_grad_U_N_from_cached(
        self,
        grad_log_prior_bank: jnp.ndarray,
        c_bank: jnp.ndarray,
        grad_c_bank: jnp.ndarray,
    ) -> jnp.ndarray:
        """Exact gradient nabla_{theta^(j)} U_N^{CRPS,exact}(theta_bank) from cached forward passes."""
        diff1 = c_bank - self.y[None, :]  # (N, n)
        term1 = jax.scipy.special.erf(diff1 / (SQRT_2 * self.sigma))  # (N, n)
        diff2 = c_bank[:, None, :] - c_bank[None, :, :]  # (N, N, n)
        term2 = jnp.mean(jax.scipy.special.erf(diff2 / (2.0 * self.sigma)), axis=1)  # (N, n)
        dU_dc = (self.lam / float(self.n)) * (term1 - term2)  # (N, n)
        return -grad_log_prior_bank + jnp.einsum("ji,jid->jd", dU_dc, grad_c_bank)

    def exact_bank_grad_U_N_only(self, theta_bank: jnp.ndarray) -> jnp.ndarray:
        """Exact gradient nabla U_N^{CRPS,exact}(theta_bank) without computing scalar U_N."""
        _, glps = jax.vmap(self.model.log_prior_and_grad)(theta_bank)
        c_bank, grad_c_bank = jax.vmap(self.predict_conc_and_grad)(theta_bank)
        return self.exact_bank_grad_U_N_from_cached(glps, c_bank, grad_c_bank)

    def exact_bank_energy_and_grad_U_N(
        self, theta_bank: jnp.ndarray
    ) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
        """Exact finite-particle Gibbs energy U_N and gradient for McLatchie et al. (2026)
        using direct pairwise energy-distance interactions (no threshold grid).
        """
        N = theta_bank.shape[0]
        lps, glps = jax.vmap(self.model.log_prior_and_grad)(theta_bank)
        c_bank, grad_c_bank = jax.vmap(self.predict_conc_and_grad)(theta_bank)

        diff1 = c_bank - self.y[None, :]
        u1 = diff1 * self.inv_sigma
        erf1 = jax.scipy.special.erf(u1 * INV_SQRT_2)
        a1 = 2.0 * self.sigma * INV_SQRT_2PI * jnp.exp(-0.5 * u1 * u1) + diff1 * erf1

        diff2 = c_bank[:, None, :] - c_bank[None, :, :]
        s2 = SQRT_2 * self.sigma
        u2 = diff2 / s2
        erf2 = jax.scipy.special.erf(u2 * INV_SQRT_2)
        a2 = 2.0 * s2 * INV_SQRT_2PI * jnp.exp(-0.5 * u2 * u2) + diff2 * erf2

        L_exact = jnp.mean(jnp.mean(a1, axis=0) - 0.5 * jnp.mean(a2, axis=(0, 1)))
        U_N = -jnp.sum(lps) + float(N) * self.lam * L_exact

        term2 = jnp.mean(erf2, axis=1)
        dU_dc = (self.lam / float(self.n)) * (erf1 - term2)
        grad_U_N = -glps + jnp.einsum("ji,jid->jd", dU_dc, grad_c_bank)
        return U_N, grad_U_N, c_bank

    def get_exact_grid_spec(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        return build_exact_ref_crps_grid(np.asarray(self.model.y, dtype=np.float64))


def make_theoph_score(
    model: TheophModel,
    score_name: str,
    ell: float = 1.4,
    n_rff: int = 64,
    kappa: float = 1.0,
    rff_seed: int = 20261130,
    crps_n_lo: int = 50,
    crps_n_hi: int = 50,
    crps_a_lo: float = -4.0,
    crps_b_hi: float = 30.0,
    lam: float | None = None,
) -> TheophRFFMMDScore | TheophGridCRPSScore:
    s = score_name.lower()
    if s == "mmd":
        return TheophRFFMMDScore(
            model=model,
            ell=ell,
            n_rff=n_rff,
            kappa=kappa,
            lam=lam,
            rff_seed=rff_seed,
        )
    if s == "crps":
        return TheophGridCRPSScore(
            model=model,
            n_lo=crps_n_lo,
            n_hi=crps_n_hi,
            a_lo=crps_a_lo,
            b_hi=crps_b_hi,
            lam=lam,
        )
    raise ValueError(f"Unknown Theoph score_name: {score_name}")


# ---------------------------------------------------------------------------
# Linear-Space Markov Kernels (GHMC, Precond GHMC, Defensive Jump, Joint HMC)
# ---------------------------------------------------------------------------

def score_jump_step_single(
    key: jax.Array,
    theta: jnp.ndarray,
    c_curr: jnp.ndarray,
    z: jnp.ndarray,
    score: TheophRFFMMDScore | TheophGridCRPSScore,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Defensive independence jump move targeting Q_z using cached concentration c_curr.
    Costs 1 full-data forward evaluation.
    """
    model = score.model
    k_prop, k_acc = jax.random.split(key)
    theta_prop = model.sample_g(k_prop)

    log_q_curr = score.log_q_tilde_from_cached_conc(theta, c_curr, z)
    log_q_prop, c_prop = score.log_q_tilde_only(theta_prop, z)

    log_g_curr = model.log_g(theta)
    log_g_prop = model.log_g(theta_prop)

    log_alpha = (log_q_prop - log_q_curr) + (log_g_curr - log_g_prop)
    accept_prob = jnp.where(
        jnp.isnan(log_alpha),
        0.0,
        jnp.minimum(1.0, jnp.exp(jnp.minimum(log_alpha, 0.0))),
    )
    accepted = jax.random.uniform(k_acc, shape=(), dtype=jnp.float64) < accept_prob
    theta_next = jnp.where(accepted, theta_prop, theta)
    c_next = jnp.where(accepted, c_prop, c_curr)
    return theta_next, c_next, accept_prob, jnp.int64(1)


def score_ghmc_step_single(
    key: jax.Array,
    theta: jnp.ndarray,
    p: jnp.ndarray,
    z: jnp.ndarray,
    eps: jnp.ndarray,
    score: TheophRFFMMDScore | TheophGridCRPSScore,
    L_f: int = 5,
    rho: float = 0.9,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Persistent-momentum GHMC targeting Q_z with diagonal mass M = P^{-1} = Sigma_0^{-1}
    and momentum flip on rejection. Costs L_f + 1 full-data evaluations.
    """
    model = score.model
    eta = score.eta_from_z(z)
    k_ref, k_acc = jax.random.split(key)
    log_q_curr, grad_curr, c_curr = score.log_q_tilde_and_grad_eta(theta, eta)

    xi = jax.random.normal(k_ref, shape=p.shape, dtype=jnp.float64)
    p_ref = rho * p + math.sqrt(1.0 - rho * rho) * (model.P_inv_sqrt * xi)

    # First L_f - 1 leapfrog steps need only grad_log_q (skipping ndtr/erfc potential!)
    def mid_body(carry, _):
        th, mom, g_curr = carry
        mom_half = mom + 0.5 * eps * g_curr
        th_n = th + eps * (model.P_diag * mom_half)
        g_n = score.grad_log_q_tilde_only_eta(th_n, eta)
        mom_n = mom_half + 0.5 * eps * g_n
        return (th_n, mom_n, g_n), None

    if L_f > 1:
        (th_mid, p_mid, g_mid), _ = jax.lax.scan(
            mid_body, (theta, p_ref, grad_curr), None, length=L_f - 1
        )
    else:
        th_mid, p_mid, g_mid = theta, p_ref, grad_curr

    # Final leapfrog step evaluates both log_q_prop and grad (for MH accept/reject)
    p_half = p_mid + 0.5 * eps * g_mid
    theta_prop = th_mid + eps * (model.P_diag * p_half)
    log_q_prop, grad_prop, c_prop = score.log_q_tilde_and_grad_eta(theta_prop, eta)
    p_prop = p_half + 0.5 * eps * grad_prop

    kin_curr = 0.5 * jnp.sum((p_ref * p_ref) * model.P_diag)
    kin_prop = 0.5 * jnp.sum((p_prop * p_prop) * model.P_diag)
    H_curr = -log_q_curr + kin_curr
    H_prop = -log_q_prop + kin_prop

    log_alpha = H_curr - H_prop
    accept_prob = jnp.where(
        jnp.isnan(log_alpha),
        0.0,
        jnp.minimum(1.0, jnp.exp(jnp.minimum(log_alpha, 0.0))),
    )
    accepted = jax.random.uniform(k_acc, shape=(), dtype=jnp.float64) < accept_prob
    theta_next = jnp.where(accepted, theta_prop, theta)
    p_next = jnp.where(accepted, p_prop, -p_ref)
    c_next = jnp.where(accepted, c_prop, c_curr)
    return theta_next, p_next, c_next, accept_prob, jnp.int64(L_f + 1)


def score_ghmc_step_precond_single(
    key: jax.Array,
    theta: jnp.ndarray,
    u: jnp.ndarray,
    z: jnp.ndarray,
    eps: jnp.ndarray,
    rho: jnp.ndarray,
    pos_sigma: jnp.ndarray,
    score: TheophRFFMMDScore | TheophGridCRPSScore,
    L_f: int = 5,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """MEADS-preconditioned persistent-momentum GHMC targeting Q_z with P = diag(pos_sigma^2)
    and momentum flip on rejection. Costs L_f + 1 full-data evaluations.
    """
    eta = score.eta_from_z(z)
    k_ref, k_acc = jax.random.split(key)
    log_q_curr, grad_curr, c_curr = score.log_q_tilde_and_grad_eta(theta, eta)

    xi = jax.random.normal(k_ref, shape=u.shape, dtype=jnp.float64)
    u_ref = rho * u + jnp.sqrt(jnp.maximum(1.0 - rho * rho, 0.0)) * xi

    def mid_body(carry, _):
        th, mom, g_curr = carry
        mom_half = mom + 0.5 * eps * (pos_sigma * g_curr)
        th_n = th + eps * (pos_sigma * mom_half)
        g_n = score.grad_log_q_tilde_only_eta(th_n, eta)
        mom_n = mom_half + 0.5 * eps * (pos_sigma * g_n)
        return (th_n, mom_n, g_n), None

    if L_f > 1:
        (th_mid, u_mid, g_mid), _ = jax.lax.scan(
            mid_body, (theta, u_ref, grad_curr), None, length=L_f - 1
        )
    else:
        th_mid, u_mid, g_mid = theta, u_ref, grad_curr

    u_half = u_mid + 0.5 * eps * (pos_sigma * g_mid)
    theta_prop = th_mid + eps * (pos_sigma * u_half)
    log_q_prop, grad_prop, c_prop = score.log_q_tilde_and_grad_eta(theta_prop, eta)
    u_prop = u_half + 0.5 * eps * (pos_sigma * grad_prop)

    kin_curr = 0.5 * jnp.sum(u_ref * u_ref)
    kin_prop = 0.5 * jnp.sum(u_prop * u_prop)
    H_curr = -log_q_curr + kin_curr
    H_prop = -log_q_prop + kin_prop

    log_alpha = H_curr - H_prop
    accept_prob = jnp.where(
        jnp.isnan(log_alpha),
        0.0,
        jnp.minimum(1.0, jnp.exp(jnp.minimum(log_alpha, 0.0))),
    )
    accepted = jax.random.uniform(k_acc, shape=(), dtype=jnp.float64) < accept_prob
    theta_next = jnp.where(accepted, theta_prop, theta)
    u_next = jnp.where(accepted, u_prop, -u_ref)
    c_next = jnp.where(accepted, c_prop, c_curr)
    return theta_next, u_next, c_next, accept_prob, jnp.int64(L_f + 1)


def score_efp_ghmc_mixture_step_single(
    key: jax.Array,
    theta: jnp.ndarray,
    p: jnp.ndarray,
    c_curr: jnp.ndarray,
    z: jnp.ndarray,
    da_state: DualAveragingState,
    is_warmup: bool | jnp.ndarray,
    p_J: float | jnp.ndarray,
    score: TheophRFFMMDScore | TheophGridCRPSScore,
    L_f: int = 5,
    rho: float = 0.9,
    target_accept: float = 0.65,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, DualAveragingState, jnp.ndarray]:
    k_choice, k_move = jax.random.split(key)
    do_jump = jax.random.uniform(k_choice, shape=(), dtype=jnp.float64) < p_J
    eps = current_step_size(da_state, is_warmup)

    def run_jump(k):
        th_n, c_n, _, ev = score_jump_step_single(k, theta, c_curr, z, score)
        return th_n, p, c_n, da_state, ev

    def run_ghmc(k):
        th_n, p_n, c_n, acc_p, ev = score_ghmc_step_single(
            k, theta, p, z, eps, score, L_f=L_f, rho=rho
        )
        da_next = update_dual_averaging(
            da_state, acc_p, target_accept=target_accept, active=is_warmup
        )
        return th_n, p_n, c_n, da_next, ev

    return jax.lax.cond(do_jump, run_jump, run_ghmc, k_move)


def score_efp_ghmc_meads_mixture_step_single(
    key: jax.Array,
    theta: jnp.ndarray,
    u: jnp.ndarray,
    c_curr: jnp.ndarray,
    z: jnp.ndarray,
    eps: jnp.ndarray,
    rho: jnp.ndarray,
    pos_sigma: jnp.ndarray,
    p_J: float | jnp.ndarray,
    score: TheophRFFMMDScore | TheophGridCRPSScore,
    L_f: int = 5,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    k_choice, k_move = jax.random.split(key)
    do_jump = jax.random.uniform(k_choice, shape=(), dtype=jnp.float64) < p_J

    def run_jump(k):
        th_n, c_n, acc_p, ev = score_jump_step_single(k, theta, c_curr, z, score)
        return th_n, u, c_n, acc_p, ev

    def run_ghmc(k):
        return score_ghmc_step_precond_single(
            k, theta, u, z, eps, rho, pos_sigma, score, L_f=L_f
        )

    return jax.lax.cond(do_jump, run_jump, run_ghmc, k_move)


def score_hmc_theta_N_meads_step(
    key: jax.Array,
    theta_bank: jnp.ndarray,
    u_bank: jnp.ndarray,
    U_curr: jnp.ndarray,
    grad_U_curr: jnp.ndarray,
    c_curr: jnp.ndarray,
    eps: jnp.ndarray,
    rho: jnp.ndarray,
    pos_sigma: jnp.ndarray,
    score: TheophRFFMMDScore | TheophGridCRPSScore,
    L_f: int = 10,
) -> Tuple[
    jnp.ndarray,
    jnp.ndarray,
    jnp.ndarray,
    jnp.ndarray,
    jnp.ndarray,
    jnp.ndarray,
    jnp.ndarray,
]:
    """One joint GHMC/HMC trajectory on Theta^N targeting the EXACT finite-particle score
    Gibbs measure q_{n,N}^exact (no RFF / no CRPS grid), tuned by MEADS.
    Costs N * L_f full-data evaluations.
    """
    N = theta_bank.shape[0]
    k_mom, k_acc = jax.random.split(key)

    xi = jax.random.normal(k_mom, shape=theta_bank.shape, dtype=jnp.float64)
    u_ref = rho * u_bank + jnp.sqrt(jnp.maximum(1.0 - rho * rho, 0.0)) * xi
    sig_b = pos_sigma[None, :] if pos_sigma.ndim == 1 else pos_sigma

    # First L_f - 1 leapfrog steps need only grad_U_N (skipping scalar energy U_N)
    def mid_body(carry, _):
        th, mom, gU = carry
        mom_half = mom - 0.5 * eps * (sig_b * gU)
        th_next = th + eps * (sig_b * mom_half)
        gU_next = score.exact_bank_grad_U_N_only(th_next)
        mom_next = mom_half - 0.5 * eps * (sig_b * gU_next)
        return (th_next, mom_next, gU_next), None

    if L_f > 1:
        (th_mid, u_mid, gU_mid), _ = jax.lax.scan(
            mid_body, (theta_bank, u_ref, grad_U_curr), None, length=L_f - 1
        )
    else:
        th_mid, u_mid, gU_mid = theta_bank, u_ref, grad_U_curr

    # Final leapfrog step evaluates full (U_prop, gU_prop, c_prop) for MH accept/reject
    u_half = u_mid - 0.5 * eps * (sig_b * gU_mid)
    th_prop = th_mid + eps * (sig_b * u_half)
    U_prop, gU_prop, c_prop = score.exact_bank_energy_and_grad_U_N(th_prop)
    u_prop = u_half - 0.5 * eps * (sig_b * gU_prop)

    kin_curr = 0.5 * jnp.sum(u_ref * u_ref)
    kin_prop = 0.5 * jnp.sum(u_prop * u_prop)
    H_curr = U_curr + kin_curr
    H_prop = U_prop + kin_prop

    log_alpha = H_curr - H_prop
    accept_prob = jnp.where(
        jnp.isnan(log_alpha),
        0.0,
        jnp.minimum(1.0, jnp.exp(jnp.minimum(log_alpha, 0.0))),
    )
    accepted = jax.random.uniform(k_acc, shape=(), dtype=jnp.float64) < accept_prob

    th_next = jnp.where(accepted, th_prop, theta_bank)
    u_next = jnp.where(accepted, u_prop, -u_ref)
    U_next = jnp.where(accepted, U_prop, U_curr)
    gU_next = jnp.where(accepted, gU_prop, grad_U_curr)
    c_next = jnp.where(accepted, c_prop, c_curr)
    return th_next, u_next, U_next, gU_next, c_next, accept_prob, jnp.int64(N * L_f)


# ---------------------------------------------------------------------------
# Divergence check & Initialisation
# ---------------------------------------------------------------------------

def _check_score_divergence(
    theta_bank: jnp.ndarray,
    aux_arr: jnp.ndarray,
    model: TheophModel,
    threshold: float = 1e3,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    finite_th = jnp.all(jnp.isfinite(theta_bank))
    finite_aux = jnp.all(jnp.isfinite(aux_arr))
    is_nonfinite = ~(finite_th & finite_aux)
    whitened = jnp.abs(theta_bank * model.P_inv_sqrt[None, :])
    max_norm = jnp.max(whitened)
    is_diverged = is_nonfinite | (max_norm > threshold)
    return is_nonfinite, is_diverged


def _in_fast_absorber_A(theta: jnp.ndarray) -> jnp.ndarray:
    """Fast-absorber region A = {k_a > 3.0} = {theta_1 > log(3.0)} (theoph_followup_v3.md)."""
    return theta[..., 0] > math.log(3.0)


def prepare_score_seed_batch_inputs(
    cell_seed: int,
    run_seeds: Sequence[int],
    N: int,
    score: TheophRFFMMDScore | TheophGridCRPSScore,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray, int]:
    """Shared bank initialisation theta_0 ~ Pi^N and z_0 = hat_mu(theta_0) across all methods."""
    model = score.model
    th_list = []
    c_list = []
    z_list = []
    kl_list = []
    for s in run_seeds:
        root = jax.random.PRNGKey(100_000 * int(cell_seed) + int(s))
        k_bank, _, k_loop = jax.random.split(root, 3)
        th0 = model.sample_prior(k_bank, N)
        c0 = jax.vmap(score.predict_conc)(th0)  # (N, n)
        z0 = score.bank_mu_hat_from_conc(c0)    # z_shape
        th_list.append(th0)
        c_list.append(c0)
        z_list.append(z0)
        kl_list.append(k_loop)
    return (
        jnp.stack(th_list, axis=0),
        jnp.stack(c_list, axis=0),
        jnp.stack(z_list, axis=0),
        jnp.stack(kl_list, axis=0),
        N,
    )


# ---------------------------------------------------------------------------
# Checkpoint-Segmented Runners (EFP, EFP-MEADS, EFP-local, EFP-ULA, WGF, 2026-HMC-MEADS)
# ---------------------------------------------------------------------------

_SCORE_SCAN_CACHE: Dict[Tuple[Any, ...], Any] = {}


def make_score_efp_batched_runner(
    score: TheophRFFMMDScore | TheophGridCRPSScore,
    N: int,
    T: int,
    checkpoints: Sequence[int] = DEFAULT_SCORE_CHECKPOINTS,
    kernel_type: str = "ghmc_mix",
    warmup_iters: int = 1000,
    ghmc_L_f: int = 5,
    ghmc_rho: float = 0.9,
):
    """Build cached vmap-over-seeds JIT runner for EFP, EFP-MEADS, EFP-local, and EFP-ULA.
    Stores full z_t ONLY at the specified checkpoints (avoiding O(T * M) memory blow-up).
    """
    ckpts = tuple(int(c) for c in checkpoints if int(c) <= int(T))
    if not ckpts or ckpts[-1] != int(T):
        ckpts = ckpts + (int(T),)
    cache_key = (
        "score_efp",
        id(score),
        N,
        T,
        ckpts,
        kernel_type,
        warmup_iters,
        ghmc_L_f,
        ghmc_rho,
    )
    if cache_key in _SCORE_SCAN_CACHE:
        return _SCORE_SCAN_CACHE[cache_key]

    model = score.model
    d_dim = score.d

    def run_single_seed(
        theta_0: jnp.ndarray,
        c_0: jnp.ndarray,
        z_0: jnp.ndarray,
        k_loop: jax.Array,
        init_evals: jnp.ndarray,
        gain_a: jnp.ndarray,
        gain_b: jnp.ndarray,
        p_J: jnp.ndarray,
        ula_h: jnp.ndarray,
        init_step: jnp.ndarray,
    ):
        def alpha_schedule(t: jnp.ndarray) -> jnp.ndarray:
            return gain_a / (t.astype(jnp.float64) + gain_b)

        k_mom_init, k_steps_root = jax.random.split(k_loop)
        w_len = min(int(warmup_iters), int(T))

        if kernel_type == "ghmc_meads_mix":
            K_ens = max(N, 128)
            n_aux = K_ens - N
            reps = (K_ens + N - 1) // N
            th_tiled = jnp.tile(theta_0, (reps, 1))[:K_ens]
            c_tiled = jnp.tile(c_0, (reps, 1))[:K_ens]
            th_aux_0 = th_tiled[N:]
            c_aux_0 = c_tiled[N:]
            u_bank_0 = jax.random.normal(k_mom_init, shape=theta_0.shape, dtype=jnp.float64)
            u_aux_0 = jax.random.normal(
                jax.random.fold_in(k_mom_init, 777777), shape=th_aux_0.shape, dtype=jnp.float64
            )

            def warmup_step(carry, t):
                (
                    th_bank, u_bank, c_bank,
                    th_aux, u_aux, c_aux,
                    z_curr,
                    meads_eps, meads_gamma, meads_alpha, meads_rho, meads_sigma,
                    cum_evals, cum_jp, cum_ja, cum_jc,
                    curr_streak, max_streak, gt100_steps,
                    failed, diverged, first_fail_t,
                ) = carry

                th_all = jnp.concatenate([th_bank, th_aux], axis=0)
                eta_curr = score.eta_from_z(z_curr)
                g_all = jax.vmap(lambda x: score.grad_log_q_tilde_only_eta(x, eta_curr))(th_all)
                eps_m, gam_m, alp_m, rho_m, sig_m = meads_determine_parameters(th_all, g_all, t + 1)

                step_key = jax.random.fold_in(k_steps_root, t)
                alpha_t = alpha_schedule(t)
                p_keys = jax.random.split(step_key, N)

                th_cand, u_cand, c_cand, _, ev_vec = jax.vmap(
                    lambda k, th, u, cc: score_efp_ghmc_meads_mixture_step_single(
                        k, th, u, cc, z_curr, eps_m, rho_m, sig_m, p_J, score, L_f=ghmc_L_f
                    )
                )(p_keys, th_bank, u_bank, c_bank)

                if n_aux > 0:
                    aux_keys = jax.random.split(jax.random.fold_in(step_key, 999999), n_aux)
                    th_aux_cand, u_aux_cand, c_aux_cand, _, _ = jax.vmap(
                        lambda k, th, u: score_ghmc_step_precond_single(
                            k, th, u, z_curr, eps_m, rho_m, sig_m, score, L_f=ghmc_L_f
                        )
                    )(aux_keys, th_aux, u_aux)
                else:
                    th_aux_cand, u_aux_cand, c_aux_cand = th_aux, u_aux, c_aux

                step_evals = jnp.sum(ev_vec)
                is_jump = ev_vec == jnp.int64(1)
                j_acc = is_jump & jnp.any(th_cand != th_bank, axis=-1)
                j_cross = j_acc & (_in_fast_absorber_A(th_cand) != _in_fast_absorber_A(th_bank))

                mu_cand = score.bank_mu_hat_from_conc(c_cand)
                z_cand = (1.0 - alpha_t) * z_curr + alpha_t * mu_cand

                nonfin_now, div_now = _check_score_divergence(th_cand, z_cand, model)
                newly_failed = (~failed) & (nonfin_now | div_now)
                failed_next = failed | nonfin_now | div_now
                diverged_next = diverged | div_now
                first_fail_next = jnp.where(newly_failed, t + 1, first_fail_t)

                th_next = jnp.where(failed_next, th_bank, th_cand)
                u_next = jnp.where(failed_next, u_bank, u_cand)
                c_next = jnp.where(failed_next, c_bank, c_cand)
                th_aux_next = jnp.where(failed_next, th_aux, th_aux_cand)
                u_aux_next = jnp.where(failed_next, u_aux, u_aux_cand)
                c_aux_next = jnp.where(failed_next, c_aux, c_aux_cand)
                z_next = jnp.where(failed_next, z_curr, z_cand)
                evals_next = cum_evals + step_evals
                jp_next = jnp.where(failed_next, cum_jp, cum_jp + jnp.sum(is_jump.astype(jnp.int64)))
                ja_next = jnp.where(failed_next, cum_ja, cum_ja + jnp.sum(j_acc.astype(jnp.int64)))
                jc_next = jnp.where(failed_next, cum_jc, cum_jc + jnp.sum(j_cross.astype(jnp.int64)))

                unchanged = jnp.all(th_next == th_bank, axis=-1)
                curr_streak_next = jnp.where(unchanged, curr_streak + 1, jnp.int64(0))
                max_streak_next = jnp.maximum(max_streak, jnp.max(curr_streak_next))
                added_gt100 = jnp.sum(
                    jnp.where(
                        curr_streak_next == 101,
                        jnp.int64(101),
                        jnp.where(curr_streak_next > 101, jnp.int64(1), jnp.int64(0)),
                    )
                )
                gt100_next = gt100_steps + added_gt100

                return (
                    th_next, u_next, c_next,
                    th_aux_next, u_aux_next, c_aux_next,
                    z_next,
                    eps_m, gam_m, alp_m, rho_m, sig_m,
                    evals_next, jp_next, ja_next, jc_next,
                    curr_streak_next, max_streak_next, gt100_next,
                    failed_next, diverged_next, first_fail_next,
                ), None

            init_warm = (
                theta_0, u_bank_0, c_0,
                th_aux_0, u_aux_0, c_aux_0,
                z_0,
                jnp.float64(0.1), jnp.float64(1.0), jnp.float64(0.1), jnp.float64(0.9),
                jnp.ones((d_dim,), dtype=jnp.float64),
                init_evals, jnp.int64(0), jnp.int64(0), jnp.int64(0),
                jnp.zeros((N,), dtype=jnp.int64), jnp.int64(0), jnp.int64(0),
                jnp.bool_(False), jnp.bool_(False), jnp.int64(0),
            )

            # Segment across warmup and post-warmup checkpoints cleanly
            def make_post_step(eps_f, rho_f, sig_f):
                def post_step(carry, t):
                    (
                        th_bank, u_bank, c_bank,
                        z_curr,
                        cum_evals, cum_jp, cum_ja, cum_jc,
                        curr_streak, max_streak, gt100_steps,
                        failed, diverged, first_fail_t,
                    ) = carry
                    step_key = jax.random.fold_in(k_steps_root, t)
                    alpha_t = alpha_schedule(t)
                    p_keys = jax.random.split(step_key, N)
                    th_cand, u_cand, c_cand, _, ev_vec = jax.vmap(
                        lambda k, th, u, cc: score_efp_ghmc_meads_mixture_step_single(
                            k, th, u, cc, z_curr, eps_f, rho_f, sig_f, p_J, score, L_f=ghmc_L_f
                        )
                    )(p_keys, th_bank, u_bank, c_bank)
                    step_evals = jnp.sum(ev_vec)
                    is_jump = ev_vec == jnp.int64(1)
                    j_acc = is_jump & jnp.any(th_cand != th_bank, axis=-1)
                    j_cross = j_acc & (_in_fast_absorber_A(th_cand) != _in_fast_absorber_A(th_bank))
                    mu_cand = score.bank_mu_hat_from_conc(c_cand)
                    z_cand = (1.0 - alpha_t) * z_curr + alpha_t * mu_cand
                    nonfin_now, div_now = _check_score_divergence(th_cand, z_cand, model)
                    newly_failed = (~failed) & (nonfin_now | div_now)
                    failed_next = failed | nonfin_now | div_now
                    diverged_next = diverged | div_now
                    first_fail_next = jnp.where(newly_failed, t + 1, first_fail_t)

                    th_next = jnp.where(failed_next, th_bank, th_cand)
                    u_next = jnp.where(failed_next, u_bank, u_cand)
                    c_next = jnp.where(failed_next, c_bank, c_cand)
                    z_next = jnp.where(failed_next, z_curr, z_cand)
                    evals_next = cum_evals + step_evals
                    jp_next = jnp.where(failed_next, cum_jp, cum_jp + jnp.sum(is_jump.astype(jnp.int64)))
                    ja_next = jnp.where(failed_next, cum_ja, cum_ja + jnp.sum(j_acc.astype(jnp.int64)))
                    jc_next = jnp.where(failed_next, cum_jc, cum_jc + jnp.sum(j_cross.astype(jnp.int64)))
                    unchanged = jnp.all(th_next == th_bank, axis=-1)
                    curr_streak_next = jnp.where(unchanged, curr_streak + 1, jnp.int64(0))
                    max_streak_next = jnp.maximum(max_streak, jnp.max(curr_streak_next))
                    added_gt100 = jnp.sum(
                        jnp.where(
                            curr_streak_next == 101,
                            jnp.int64(101),
                            jnp.where(curr_streak_next > 101, jnp.int64(1), jnp.int64(0)),
                        )
                    )
                    gt100_next = gt100_steps + added_gt100
                    return (
                        th_next, u_next, c_next,
                        z_next,
                        evals_next, jp_next, ja_next, jc_next,
                        curr_streak_next, max_streak_next, gt100_next,
                        failed_next, diverged_next, first_fail_next,
                    ), None
                return post_step

            z_ckpts_list, th_ckpts_list = [], []
            ev_ckpts_list, jp_ckpts_list, ja_ckpts_list, jc_ckpts_list = [], [], [], []
            ms_ckpts_list, gt_ckpts_list = [], []

            cur_t = 0
            warm_carry = init_warm
            in_warmup = True
            post_carry = None
            post_step_fn = None
            eps_f = jnp.float64(0.1)
            gam_f = jnp.float64(1.0)
            alp_f = jnp.float64(0.1)
            rho_f = jnp.float64(0.9)
            sig_f = jnp.ones((d_dim,), dtype=jnp.float64)

            for ck in ckpts:
                if in_warmup and cur_t < w_len:
                    end_w = min(ck, w_len)
                    if end_w > cur_t:
                        warm_carry, _ = jax.lax.scan(
                            warmup_step, warm_carry, jnp.arange(cur_t, end_w, dtype=jnp.int64)
                        )
                        cur_t = end_w
                    if cur_t == w_len:
                        in_warmup = False
                        (
                            th_w, u_w, c_w, _, _, _, z_w,
                            eps_f, gam_f, alp_f, rho_f, sig_f,
                            ev_w, jp_w, ja_w, jc_w,
                            cs_w, ms_w, gt_w, f_w, d_w, ff_w,
                        ) = warm_carry
                        post_carry = (
                            th_w, u_w, c_w, z_w,
                            ev_w, jp_w, ja_w, jc_w,
                            cs_w, ms_w, gt_w, f_w, d_w, ff_w,
                        )
                        post_step_fn = make_post_step(eps_f, rho_f, sig_f)
                if cur_t < ck:
                    post_carry, _ = jax.lax.scan(
                        post_step_fn, post_carry, jnp.arange(cur_t, ck, dtype=jnp.int64)
                    )
                    cur_t = ck

                if in_warmup:
                    th_c, _, _, _, _, _, z_c, _, _, _, _, _, ev_c, jp_c, ja_c, jc_c, _, ms_c, gt_c, _, _, _ = warm_carry
                else:
                    th_c, _, _, z_c, ev_c, jp_c, ja_c, jc_c, _, ms_c, gt_c, _, _, _ = post_carry
                z_ckpts_list.append(z_c)
                th_ckpts_list.append(th_c)
                ev_ckpts_list.append(ev_c)
                jp_ckpts_list.append(jp_c)
                ja_ckpts_list.append(ja_c)
                jc_ckpts_list.append(jc_c)
                ms_ckpts_list.append(ms_c)
                gt_ckpts_list.append(gt_c)

            if in_warmup:
                th_f, _, _, _, _, _, z_f, eps_f, gam_f, alp_f, rho_f, sig_f, ev_f, _, _, _, _, _, _, failed_f, div_f, ff_f = warm_carry
            else:
                th_f, _, _, z_f, ev_f, _, _, _, _, _, _, failed_f, div_f, ff_f = post_carry

            return {
                "z_ckpts": jnp.stack(z_ckpts_list, axis=0),
                "theta_ckpts": jnp.stack(th_ckpts_list, axis=0),
                "evals_ckpts": jnp.stack(ev_ckpts_list, axis=0),
                "jump_props_ckpts": jnp.stack(jp_ckpts_list, axis=0),
                "jump_accs_ckpts": jnp.stack(ja_ckpts_list, axis=0),
                "jump_crosses_ckpts": jnp.stack(jc_ckpts_list, axis=0),
                "max_streak_ckpts": jnp.stack(ms_ckpts_list, axis=0),
                "gt100_steps_ckpts": jnp.stack(gt_ckpts_list, axis=0),
                "theta_final": th_f,
                "z_final": z_f,
                "evals_final": ev_f,
                "failed": failed_f,
                "diverged": div_f,
                "time_to_first_failure": ff_f,
                "adapted_steps": jnp.full((N,), eps_f, dtype=jnp.float64),
                "meads_eps": eps_f,
                "meads_gamma": gam_f,
                "meads_damping": alp_f,
                "meads_rho": rho_f,
                "meads_diag_P": sig_f * sig_f,
            }

        # Standard GHMC+Jump (EFP, EFP-local) or ULA (EFP-ULA)
        p_0 = (
            jax.random.normal(k_mom_init, shape=theta_0.shape, dtype=jnp.float64)
            * model.P_inv_sqrt[None, :]
        )
        da_0 = jax.vmap(init_dual_averaging)(jnp.full((N,), init_step, dtype=jnp.float64))
        _, grad_lp_0 = jax.vmap(model.log_prior_and_grad)(theta_0)
        c_0_u, grad_c_0 = jax.vmap(score.predict_conc_and_grad)(theta_0)

        def step_fn(carry, t):
            (
                th_bank, p_bank, c_bank, glp_bank, gc_bank,
                z_curr, da_state,
                cum_evals, cum_jp, cum_ja, cum_jc,
                curr_streak, max_streak, gt100_steps,
                failed, diverged, first_fail_t,
            ) = carry

            step_key = jax.random.fold_in(k_steps_root, t)
            is_warmup = t < warmup_iters
            alpha_t = alpha_schedule(t)

            if kernel_type == "ghmc_mix":
                p_keys = jax.random.split(step_key, N)
                th_cand, p_cand, c_cand, da_cand, ev_vec = jax.vmap(
                    lambda k, th, mom, cc, da: score_efp_ghmc_mixture_step_single(
                        k, th, mom, cc, z_curr, da, is_warmup, p_J, score,
                        L_f=ghmc_L_f, rho=ghmc_rho,
                    )
                )(p_keys, th_bank, p_bank, c_bank, da_state)
                glp_cand, gc_cand = glp_bank, gc_bank
                step_evals = jnp.sum(ev_vec)
                is_jump = ev_vec == jnp.int64(1)
                j_acc = is_jump & jnp.any(th_cand != th_bank, axis=-1)
                j_cross = j_acc & (_in_fast_absorber_A(th_cand) != _in_fast_absorber_A(th_bank))
                step_jp = jnp.sum(is_jump.astype(jnp.int64))
                step_ja = jnp.sum(j_acc.astype(jnp.int64))
                step_jc = jnp.sum(j_cross.astype(jnp.int64))
            elif kernel_type == "ula":
                xi_bank = jax.random.normal(step_key, shape=th_bank.shape, dtype=jnp.float64)
                grad_lq_bank = jax.vmap(
                    lambda glp, cc, gc: score.grad_log_q_tilde_from_cached_conc(glp, cc, gc, z_curr)
                )(glp_bank, c_bank, gc_bank)
                th_cand = (
                    th_bank
                    + ula_h * (grad_lq_bank * model.P_diag[None, :])
                    + jnp.sqrt(2.0 * ula_h) * (xi_bank * model.P_sqrt[None, :])
                )
                _, glp_cand = jax.vmap(model.log_prior_and_grad)(th_cand)
                c_cand, gc_cand = jax.vmap(score.predict_conc_and_grad)(th_cand)
                p_cand = p_bank
                da_cand = da_state
                step_evals = jnp.int64(N)
                step_jp = jnp.int64(0)
                step_ja = jnp.int64(0)
                step_jc = jnp.int64(0)
            else:
                raise ValueError(f"Unknown kernel_type: {kernel_type}")

            mu_cand = score.bank_mu_hat_from_conc(c_cand)
            z_cand = (1.0 - alpha_t) * z_curr + alpha_t * mu_cand

            nonfin_now, div_now = _check_score_divergence(th_cand, z_cand, model)
            newly_failed = (~failed) & (nonfin_now | div_now)
            failed_next = failed | nonfin_now | div_now
            diverged_next = diverged | div_now
            first_fail_next = jnp.where(newly_failed, t + 1, first_fail_t)

            th_next = jnp.where(failed_next, th_bank, th_cand)
            p_next = jnp.where(failed_next, p_bank, p_cand)
            c_next = jnp.where(failed_next, c_bank, c_cand)
            glp_next = jnp.where(failed_next, glp_bank, glp_cand)
            gc_next = jnp.where(failed_next, gc_bank, gc_cand)
            z_next = jnp.where(failed_next, z_curr, z_cand)
            evals_next = cum_evals + step_evals
            jp_next = jnp.where(failed_next, cum_jp, cum_jp + step_jp)
            ja_next = jnp.where(failed_next, cum_ja, cum_ja + step_ja)
            jc_next = jnp.where(failed_next, cum_jc, cum_jc + step_jc)

            unchanged = jnp.all(th_next == th_bank, axis=-1)
            curr_streak_next = jnp.where(unchanged, curr_streak + 1, jnp.int64(0))
            max_streak_next = jnp.maximum(max_streak, jnp.max(curr_streak_next))
            added_gt100 = jnp.sum(
                jnp.where(
                    curr_streak_next == 101,
                    jnp.int64(101),
                    jnp.where(curr_streak_next > 101, jnp.int64(1), jnp.int64(0)),
                )
            )
            gt100_next = gt100_steps + added_gt100

            return (
                th_next, p_next, c_next, glp_next, gc_next,
                z_next, da_cand,
                evals_next, jp_next, ja_next, jc_next,
                curr_streak_next, max_streak_next, gt100_next,
                failed_next, diverged_next, first_fail_next,
            ), None

        carry = (
            theta_0, p_0, c_0_u, grad_lp_0, grad_c_0,
            z_0, da_0,
            init_evals, jnp.int64(0), jnp.int64(0), jnp.int64(0),
            jnp.zeros((N,), dtype=jnp.int64), jnp.int64(0), jnp.int64(0),
            jnp.bool_(False), jnp.bool_(False), jnp.int64(0),
        )

        z_ckpts_list, th_ckpts_list = [], []
        ev_ckpts_list, jp_ckpts_list, ja_ckpts_list, jc_ckpts_list = [], [], [], []
        ms_ckpts_list, gt_ckpts_list = [], []
        cur_t = 0
        for ck in ckpts:
            if ck > cur_t:
                carry, _ = jax.lax.scan(step_fn, carry, jnp.arange(cur_t, ck, dtype=jnp.int64))
                cur_t = ck
            th_c, _, _, _, _, z_c, _, ev_c, jp_c, ja_c, jc_c, _, ms_c, gt_c, _, _, _ = carry
            z_ckpts_list.append(z_c)
            th_ckpts_list.append(th_c)
            ev_ckpts_list.append(ev_c)
            jp_ckpts_list.append(jp_c)
            ja_ckpts_list.append(ja_c)
            jc_ckpts_list.append(jc_c)
            ms_ckpts_list.append(ms_c)
            gt_ckpts_list.append(gt_c)

        th_f, _, _, _, _, z_f, da_f, ev_f, _, _, _, _, _, _, failed_f, div_f, ff_f = carry
        ad_steps = current_step_size(da_f, False) if kernel_type == "ghmc_mix" else jnp.full((N,), ula_h, dtype=jnp.float64)
        return {
            "z_ckpts": jnp.stack(z_ckpts_list, axis=0),
            "theta_ckpts": jnp.stack(th_ckpts_list, axis=0),
            "evals_ckpts": jnp.stack(ev_ckpts_list, axis=0),
            "jump_props_ckpts": jnp.stack(jp_ckpts_list, axis=0),
            "jump_accs_ckpts": jnp.stack(ja_ckpts_list, axis=0),
            "jump_crosses_ckpts": jnp.stack(jc_ckpts_list, axis=0),
            "max_streak_ckpts": jnp.stack(ms_ckpts_list, axis=0),
            "gt100_steps_ckpts": jnp.stack(gt_ckpts_list, axis=0),
            "theta_final": th_f,
            "z_final": z_f,
            "evals_final": ev_f,
            "failed": failed_f,
            "diverged": div_f,
            "time_to_first_failure": ff_f,
            "adapted_steps": ad_steps,
            "meads_eps": jnp.mean(ad_steps),
            "meads_gamma": jnp.float64(float("nan")),
            "meads_damping": jnp.float64(float("nan")),
            "meads_rho": jnp.float64(float("nan")),
            "meads_diag_P": model.P_diag,
        }

    batched = jax.jit(
        jax.vmap(
            run_single_seed,
            in_axes=(0, 0, 0, 0, None, None, None, None, None, None),
        )
    )
    _SCORE_SCAN_CACHE[cache_key] = batched
    return batched


def make_score_wgf_batched_runner(
    score: TheophRFFMMDScore | TheophGridCRPSScore,
    N: int,
    T: int,
    thin: int = 1,
):
    """Build cached vmap-over-seeds JIT runner for exact-score interacting ULA (WGF, McLatchie 2025).
    Uses exact pairwise MMD / exact pairwise CRPS gradients (no RFF / no grid).
    Returns `theta_hist` of shape (S, T // thin, N, 3) plus scalar histories at all T steps.
    """
    cache_key = ("score_wgf", id(score), N, T, thin)
    if cache_key in _SCORE_SCAN_CACHE:
        return _SCORE_SCAN_CACHE[cache_key]

    model = score.model

    def run_single_seed(
        theta_0: jnp.ndarray,
        k_loop: jax.Array,
        init_evals: jnp.ndarray,
        ula_h: jnp.ndarray,
    ):
        _, k_steps_root = jax.random.split(k_loop)
        _, glp_0 = jax.vmap(model.log_prior_and_grad)(theta_0)
        c_0, gc_0 = jax.vmap(score.predict_conc_and_grad)(theta_0)

        def step_fn(carry, t):
            (
                th_bank, c_bank, glp_bank, gc_bank,
                cum_evals, curr_streak, max_streak, gt100_steps,
                failed, diverged, first_fail_t,
            ) = carry

            step_key = jax.random.fold_in(k_steps_root, t)
            xi_bank = jax.random.normal(step_key, shape=th_bank.shape, dtype=jnp.float64)
            # Drift = -grad_U_N^{exact}
            grad_U = score.exact_bank_grad_U_N_from_cached(glp_bank, c_bank, gc_bank)
            th_cand = (
                th_bank
                - ula_h * (grad_U * model.P_diag[None, :])
                + jnp.sqrt(2.0 * ula_h) * (xi_bank * model.P_sqrt[None, :])
            )
            _, glp_cand = jax.vmap(model.log_prior_and_grad)(th_cand)
            c_cand, gc_cand = jax.vmap(score.predict_conc_and_grad)(th_cand)

            nonfin_now, div_now = _check_score_divergence(th_cand, c_cand, model)
            newly_failed = (~failed) & (nonfin_now | div_now)
            failed_next = failed | nonfin_now | div_now
            diverged_next = diverged | div_now
            first_fail_next = jnp.where(newly_failed, t + 1, first_fail_t)

            th_next = jnp.where(failed_next, th_bank, th_cand)
            c_next = jnp.where(failed_next, c_bank, c_cand)
            glp_next = jnp.where(failed_next, glp_bank, glp_cand)
            gc_next = jnp.where(failed_next, gc_bank, gc_cand)
            evals_next = cum_evals + jnp.int64(N)

            unchanged = jnp.all(th_next == th_bank, axis=-1)
            curr_streak_next = jnp.where(unchanged, curr_streak + 1, jnp.int64(0))
            max_streak_next = jnp.maximum(max_streak, jnp.max(curr_streak_next))
            added_gt100 = jnp.sum(
                jnp.where(
                    curr_streak_next == 101,
                    jnp.int64(101),
                    jnp.where(curr_streak_next > 101, jnp.int64(1), jnp.int64(0)),
                )
            )
            gt100_next = gt100_steps + added_gt100
            new_carry = (
                th_next, c_next, glp_next, gc_next,
                evals_next, curr_streak_next, max_streak_next, gt100_next,
                failed_next, diverged_next, first_fail_next,
            )
            return new_carry, (th_next, evals_next, max_streak_next, gt100_next)

        init_carry = (
            theta_0, c_0, glp_0, gc_0,
            init_evals, jnp.zeros((N,), dtype=jnp.int64), jnp.int64(0), jnp.int64(0),
            jnp.bool_(False), jnp.bool_(False), jnp.int64(0),
        )
        if thin == 1:
            final_carry, (th_hist, ev_hist, ms_hist, gt_hist) = jax.lax.scan(
                step_fn, init_carry, jnp.arange(T, dtype=jnp.int64)
            )
        else:
            # Outer/inner scan to store only every `thin`-th theta snapshot
            n_outer = T // thin

            def outer_body(c_in, block_idx):
                ts = block_idx * thin + jnp.arange(thin, dtype=jnp.int64)
                c_out, (th_b, ev_b, ms_b, gt_b) = jax.lax.scan(step_fn, c_in, ts)
                return c_out, (th_b[-1], ev_b[-1], ms_b[-1], gt_b[-1])

            final_carry, (th_hist, ev_hist, ms_hist, gt_hist) = jax.lax.scan(
                outer_body, init_carry, jnp.arange(n_outer, dtype=jnp.int64)
            )

        th_f, _, _, _, ev_f, _, _, _, failed_f, div_f, ff_f = final_carry
        return {
            "theta_hist": th_hist,
            "evals_hist": ev_hist,
            "max_streak_hist": ms_hist,
            "gt100_steps_hist": gt_hist,
            "theta_final": th_f,
            "evals_final": ev_f,
            "failed": failed_f,
            "diverged": div_f,
            "time_to_first_failure": ff_f,
            "adapted_steps": jnp.full((N,), ula_h, dtype=jnp.float64),
            "meads_eps": ula_h,
            "meads_damping": jnp.float64(float("nan")),
            "meads_rho": jnp.float64(float("nan")),
            "meads_diag_P": model.P_diag,
        }

    batched = jax.jit(jax.vmap(run_single_seed, in_axes=(0, 0, None, None)))
    _SCORE_SCAN_CACHE[cache_key] = batched
    return batched


def make_score_mc2026_batched_runner(
    score: TheophRFFMMDScore | TheophGridCRPSScore,
    N: int,
    T: int,
    hmc_L_f: int = 10,
    warmup_iters: int = 1000,
    joint_da: bool | None = None,
    target_accept: float = 0.75,
):
    """Build cached vmap-over-seeds JIT runner for 2026-HMC-MEADS targeting the EXACT
    pairwise MMD / CRPS finite-particle Gibbs measure q_{n,N}^exact on Theta^N.
    """
    use_joint_da = (N >= 64) if joint_da is None else bool(joint_da)
    cache_key = ("score_mc2026", id(score), N, T, hmc_L_f, warmup_iters, use_joint_da, target_accept)
    if cache_key in _SCORE_SCAN_CACHE:
        return _SCORE_SCAN_CACHE[cache_key]

    model = score.model
    d_dim = score.d

    def run_single_seed(theta_0: jnp.ndarray, k_loop: jax.Array):
        K_banks = max(1, (128 + N - 1) // N)
        n_aux_banks = K_banks - 1
        k_mom_init, _ = jax.random.split(k_loop)
        u_bank_0 = jax.random.normal(k_mom_init, shape=theta_0.shape, dtype=jnp.float64)
        U_0, gU_0, c_0 = score.exact_bank_energy_and_grad_U_N(theta_0)
        init_evals = jnp.int64(N)
        da_init_step = 0.20 * ((float(max(N, 64)) / 64.0) ** (-0.25)) if use_joint_da else 0.05
        da_0 = init_dual_averaging(da_init_step)

        if n_aux_banks > 0:
            th_aux_0 = jnp.broadcast_to(theta_0[None, :, :], (n_aux_banks, N, d_dim)).copy()
            u_aux_0 = jax.random.normal(
                jax.random.fold_in(k_mom_init, 888888),
                shape=(n_aux_banks, N, d_dim),
                dtype=jnp.float64,
            )
            U_aux_0 = jnp.broadcast_to(U_0[None], (n_aux_banks,)).copy()
            gU_aux_0 = jnp.broadcast_to(gU_0[None, :, :], (n_aux_banks, N, d_dim)).copy()
            c_aux_0 = jnp.broadcast_to(c_0[None, :, :], (n_aux_banks, N, score.n)).copy()
        else:
            th_aux_0 = jnp.zeros((0, N, d_dim), dtype=jnp.float64)
            u_aux_0 = jnp.zeros((0, N, d_dim), dtype=jnp.float64)
            U_aux_0 = jnp.zeros((0,), dtype=jnp.float64)
            gU_aux_0 = jnp.zeros((0, N, d_dim), dtype=jnp.float64)
            c_aux_0 = jnp.zeros((0, N, score.n), dtype=jnp.float64)

        def warmup_step(carry, t):
            (
                th_bank, u_bank, U_curr, gU_curr, c_curr,
                th_aux, u_aux, U_aux, gU_aux, c_aux,
                da_state, eps_m_prev, gam_prev, alp_prev, rho_prev, sig_prev,
                cum_evals, cum_accs, curr_streak, max_streak, gt100_steps,
                failed, diverged, first_fail_t,
            ) = carry

            th_all = jnp.concatenate([th_bank[None, :, :], th_aux], axis=0).reshape(-1, d_dim)
            g_all = (-jnp.concatenate([gU_curr[None, :, :], gU_aux], axis=0)).reshape(-1, d_dim)
            eps_m, gam_m, alp_m, rho_m, sig_m = meads_determine_parameters(th_all, g_all, t + 1)
            eps_use = current_step_size(da_state, True) if use_joint_da else eps_m

            step_key = jax.random.fold_in(k_loop, t)
            k_hmc, _ = jax.random.split(step_key)
            if n_aux_banks > 0:
                aux_keys = jax.random.split(jax.random.fold_in(step_key, 999999), n_aux_banks)
                keys_all = jnp.concatenate([k_hmc[None], aux_keys], axis=0)
                th_b_all = jnp.concatenate([th_bank[None, :, :], th_aux], axis=0)
                u_b_all = jnp.concatenate([u_bank[None, :, :], u_aux], axis=0)
                U_b_all = jnp.concatenate([U_curr[None], U_aux], axis=0)
                gU_b_all = jnp.concatenate([gU_curr[None, :, :], gU_aux], axis=0)
                c_b_all = jnp.concatenate([c_curr[None, :, :], c_aux], axis=0)
                th_all_c, u_all_c, U_all_c, gU_all_c, c_all_c, acc_all, ev_all = jax.vmap(
                    lambda k, tha, ua, Ua, gUa, ca: score_hmc_theta_N_meads_step(
                        k, tha, ua, Ua, gUa, ca, eps_use, rho_m, sig_m, score, L_f=hmc_L_f
                    )
                )(keys_all, th_b_all, u_b_all, U_b_all, gU_b_all, c_b_all)
                th_cand, u_cand, U_cand, gU_cand, c_cand = (
                    th_all_c[0], u_all_c[0], U_all_c[0], gU_all_c[0], c_all_c[0]
                )
                acc_p, ev = acc_all[0], ev_all[0]
                th_aux_c, u_aux_c, U_aux_c, gU_aux_c, c_aux_c = (
                    th_all_c[1:], u_all_c[1:], U_all_c[1:], gU_all_c[1:], c_all_c[1:]
                )
            else:
                th_cand, u_cand, U_cand, gU_cand, c_cand, acc_p, ev = score_hmc_theta_N_meads_step(
                    k_hmc, th_bank, u_bank, U_curr, gU_curr, c_curr,
                    eps_use, rho_m, sig_m, score, L_f=hmc_L_f,
                )
                th_aux_c, u_aux_c, U_aux_c, gU_aux_c, c_aux_c = (
                    th_aux, u_aux, U_aux, gU_aux, c_aux
                )
            da_next = update_dual_averaging(
                da_state, acc_p, target_accept=target_accept, active=jnp.bool_(use_joint_da)
            )

            nonfin_now, div_now = _check_score_divergence(th_cand, c_cand, model)
            newly_failed = (~failed) & (nonfin_now | div_now)
            failed_next = failed | nonfin_now | div_now
            diverged_next = diverged | div_now
            first_fail_next = jnp.where(newly_failed, t + 1, first_fail_t)

            th_next = jnp.where(failed_next, th_bank, th_cand)
            u_next = jnp.where(failed_next, u_bank, u_cand)
            U_next = jnp.where(failed_next, U_curr, U_cand)
            gU_next = jnp.where(failed_next, gU_curr, gU_cand)
            c_next = jnp.where(failed_next, c_curr, c_cand)
            th_aux_n = jnp.where(failed_next, th_aux, th_aux_c)
            u_aux_n = jnp.where(failed_next, u_aux, u_aux_c)
            U_aux_n = jnp.where(failed_next, U_aux, U_aux_c)
            gU_aux_n = jnp.where(failed_next, gU_aux, gU_aux_c)
            c_aux_n = jnp.where(failed_next, c_aux, c_aux_c)
            evals_next = cum_evals + ev

            unchanged = jnp.all(th_next == th_bank, axis=-1)
            accepted_joint = jnp.any(~unchanged)
            accs_next = cum_accs + jnp.where(accepted_joint, jnp.int64(1), jnp.int64(0))
            curr_streak_next = jnp.where(unchanged, curr_streak + 1, jnp.int64(0))
            max_streak_next = jnp.maximum(max_streak, jnp.max(curr_streak_next))
            added_gt100 = jnp.sum(
                jnp.where(
                    curr_streak_next == 101,
                    jnp.int64(101),
                    jnp.where(curr_streak_next > 101, jnp.int64(1), jnp.int64(0)),
                )
            )
            gt100_next = gt100_steps + added_gt100
            eps_out = current_step_size(da_next, False) if use_joint_da else eps_m

            new_carry = (
                th_next, u_next, U_next, gU_next, c_next,
                th_aux_n, u_aux_n, U_aux_n, gU_aux_n, c_aux_n,
                da_next, eps_out, gam_m, alp_m, rho_m, sig_m,
                evals_next, accs_next, curr_streak_next, max_streak_next, gt100_next,
                failed_next, diverged_next, first_fail_next,
            )
            return new_carry, (th_next, evals_next, accs_next, max_streak_next, gt100_next)

        w_len = min(int(warmup_iters), int(T))
        init_warm = (
            theta_0, u_bank_0, U_0, gU_0, c_0,
            th_aux_0, u_aux_0, U_aux_0, gU_aux_0, c_aux_0,
            da_0, jnp.float64(da_init_step), jnp.float64(1.0), jnp.float64(0.1), jnp.float64(0.9),
            jnp.ones((d_dim,), dtype=jnp.float64),
            init_evals, jnp.int64(0), jnp.zeros((N,), dtype=jnp.int64), jnp.int64(0), jnp.int64(0),
            jnp.bool_(False), jnp.bool_(False), jnp.int64(0),
        )
        warm_c, warm_h = jax.lax.scan(warmup_step, init_warm, jnp.arange(w_len, dtype=jnp.int64))
        (
            th_w, u_w, U_w, gU_w, c_w,
            _, _, _, _, _,
            _, eps_f, gam_f, alp_f, rho_f, sig_f,
            ev_w, accs_w, cs_w, ms_w, gt_w,
            failed_w, div_w, ff_w,
        ) = warm_c

        def post_step(carry, t):
            (
                th_bank, u_bank, U_curr, gU_curr, c_curr,
                cum_evals, cum_accs, curr_streak, max_streak, gt100_steps,
                failed, diverged, first_fail_t,
            ) = carry
            step_key = jax.random.fold_in(k_loop, t)
            k_hmc, _ = jax.random.split(step_key)
            th_cand, u_cand, U_cand, gU_cand, c_cand, _, ev = score_hmc_theta_N_meads_step(
                k_hmc, th_bank, u_bank, U_curr, gU_curr, c_curr,
                eps_f, rho_f, sig_f, score, L_f=hmc_L_f,
            )
            nonfin_now, div_now = _check_score_divergence(th_cand, c_cand, model)
            newly_failed = (~failed) & (nonfin_now | div_now)
            failed_next = failed | nonfin_now | div_now
            diverged_next = diverged | div_now
            first_fail_next = jnp.where(newly_failed, t + 1, first_fail_t)

            th_next = jnp.where(failed_next, th_bank, th_cand)
            u_next = jnp.where(failed_next, u_bank, u_cand)
            U_next = jnp.where(failed_next, U_curr, U_cand)
            gU_next = jnp.where(failed_next, gU_curr, gU_cand)
            c_next = jnp.where(failed_next, c_curr, c_cand)
            evals_next = cum_evals + ev

            unchanged = jnp.all(th_next == th_bank, axis=-1)
            accepted_joint = jnp.any(~unchanged)
            accs_next = cum_accs + jnp.where(accepted_joint, jnp.int64(1), jnp.int64(0))
            curr_streak_next = jnp.where(unchanged, curr_streak + 1, jnp.int64(0))
            max_streak_next = jnp.maximum(max_streak, jnp.max(curr_streak_next))
            added_gt100 = jnp.sum(
                jnp.where(
                    curr_streak_next == 101,
                    jnp.int64(101),
                    jnp.where(curr_streak_next > 101, jnp.int64(1), jnp.int64(0)),
                )
            )
            gt100_next = gt100_steps + added_gt100

            new_carry = (
                th_next, u_next, U_next, gU_next, c_next,
                evals_next, accs_next, curr_streak_next, max_streak_next, gt100_next,
                failed_next, diverged_next, first_fail_next,
            )
            return new_carry, (th_next, evals_next, accs_next, max_streak_next, gt100_next)

        if T > w_len:
            init_post = (
                th_w, u_w, U_w, gU_w, c_w,
                ev_w, accs_w, cs_w, ms_w, gt_w,
                failed_w, div_w, ff_w,
            )
            post_c, post_h = jax.lax.scan(post_step, init_post, jnp.arange(w_len, T, dtype=jnp.int64))
            th_f, _, _, _, _, ev_f, accs_f, _, _, _, failed_f, div_f, ff_f = post_c
            history = tuple(jnp.concatenate([wh, ph], axis=0) for wh, ph in zip(warm_h, post_h))
        else:
            th_f, ev_f, accs_f, failed_f, div_f, ff_f = th_w, ev_w, accs_w, failed_w, div_w, ff_w
            history = warm_h

        th_hist, ev_hist, accs_hist, ms_hist, gt_hist = history
        return {
            "theta_hist": th_hist,
            "evals_hist": ev_hist,
            "hmc_accs_hist": accs_hist,
            "max_streak_hist": ms_hist,
            "gt100_steps_hist": gt_hist,
            "theta_final": th_f,
            "evals_final": ev_f,
            "failed": failed_f,
            "diverged": div_f,
            "time_to_first_failure": ff_f,
            "adapted_steps": eps_f,
            "meads_eps": eps_f,
            "meads_gamma": gam_f,
            "meads_damping": alp_f,
            "meads_rho": rho_f,
            "meads_diag_P": sig_f * sig_f,
        }

    batched = jax.jit(jax.vmap(run_single_seed, in_axes=(0, 0)))
    _SCORE_SCAN_CACHE[cache_key] = batched
    return batched
