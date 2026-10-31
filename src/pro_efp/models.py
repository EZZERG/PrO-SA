"""Model definitions for Experiments 1, 2, and 3 (MATH_BLUEPRINT.md §6)."""

from __future__ import annotations

from typing import Tuple
import math
import jax
import jax.numpy as jnp
from jax.scipy.special import gammaln
import numpy as np


LOG_2PI = math.log(2.0 * math.pi)


class GaussianLocation1D:
    """Experiment 1: 1-D Gaussian location model with known variance (MATH_BLUEPRINT.md §6.1)."""

    def __init__(
        self,
        x: np.ndarray | jnp.ndarray,
        s0: float,
        tau: float = 3.0,
        lam: float | None = None,
    ):
        self.x = jnp.asarray(x, dtype=jnp.float64)
        self.n = int(self.x.shape[0])
        self.d = 1
        self.s0 = float(s0)
        self.s0_sq = float(s0) ** 2
        self.tau = float(tau)
        self.tau_sq = float(tau) ** 2
        self.lam = float(lam) if lam is not None else math.sqrt(float(self.n))

        self.P_diag = jnp.array([self.tau_sq], dtype=jnp.float64)
        self.P_sqrt = jnp.array([self.tau], dtype=jnp.float64)
        self.P_inv = jnp.array([1.0 / self.tau_sq], dtype=jnp.float64)
        self.P_inv_sqrt = jnp.array([1.0 / self.tau], dtype=jnp.float64)

        self._log_norm_phi = -0.5 * math.log(2.0 * math.pi * self.s0_sq)
        self._log_norm_prior = -0.5 * math.log(2.0 * math.pi * self.tau_sq)

    def log_prior(self, theta: jnp.ndarray) -> jnp.ndarray:
        """theta: shape (1,). Returns scalar log pi(theta)."""
        th = theta[0]
        return self._log_norm_prior - 0.5 * (th * th) / self.tau_sq

    def grad_log_prior(self, theta: jnp.ndarray) -> jnp.ndarray:
        """theta: shape (1,). Returns shape (1,) grad log pi(theta)."""
        return -theta / self.tau_sq

    def log_prior_and_grad(self, theta: jnp.ndarray) -> Tuple[jnp.ndarray, jnp.ndarray]:
        return self.log_prior(theta), self.grad_log_prior(theta)

    def log_phi(self, theta: jnp.ndarray) -> jnp.ndarray:
        """theta: shape (1,). Returns shape (n,) log Phi_i(theta)."""
        th = theta[0]
        diff = self.x - th
        return self._log_norm_phi - 0.5 * (diff * diff) / self.s0_sq

    def log_phi_and_grad(self, theta: jnp.ndarray) -> Tuple[jnp.ndarray, jnp.ndarray]:
        """theta: shape (1,). Returns (log_phi, grad_log_phi) of shapes (n,) and (n, 1)."""
        th = theta[0]
        diff = self.x - th
        log_p = self._log_norm_phi - 0.5 * (diff * diff) / self.s0_sq
        grad_log_p = (diff / self.s0_sq)[:, None]
        return log_p, grad_log_p

    def sample_prior(self, key: jax.Array, num_samples: int) -> jnp.ndarray:
        """Sample (num_samples, 1) from prior N(0, tau^2)."""
        return self.tau * jax.random.normal(key, shape=(num_samples, 1), dtype=jnp.float64)

    def sample_adverse_bank(self, key: jax.Array, num_samples: int) -> jnp.ndarray:
        """Adverse start bank for separated target (N=4): theta^(j)_0 ~ N(-1.5, 0.1^2)."""
        return -1.5 + 0.1 * jax.random.normal(key, shape=(num_samples, 1), dtype=jnp.float64)

    def log_g_data(self, theta: jnp.ndarray) -> jnp.ndarray:
        """g_data(vartheta) = (1/n) sum_{i=1}^n N(vartheta; x_i, s_0^2)."""
        log_comp = self.log_phi(theta)
        return jax.nn.logsumexp(log_comp) - math.log(float(self.n))

    def log_g(self, theta: jnp.ndarray) -> jnp.ndarray:
        """Defensive independence proposal g(vartheta) = 0.5 pi(vartheta) + 0.5 g_data(vartheta)."""
        lp = self.log_prior(theta)
        ld = self.log_g_data(theta)
        return jnp.logaddexp(math.log(0.5) + lp, math.log(0.5) + ld)

    def sample_g(self, key: jax.Array) -> jnp.ndarray:
        """Draw a single sample of shape (1,) from g(vartheta)."""
        k_mix, k_idx, k_norm = jax.random.split(key, 3)
        use_prior = jax.random.uniform(k_mix, shape=(), dtype=jnp.float64) < 0.5
        idx = jax.random.randint(k_idx, shape=(), minval=0, maxval=self.n)
        z = jax.random.normal(k_norm, shape=(1,), dtype=jnp.float64)
        prior_draw = self.tau * z
        data_draw = self.x[idx] + self.s0 * z
        return jnp.where(use_prior, prior_draw, data_draw)

    def sample_count_posterior(self, key: jax.Array, counts: jnp.ndarray) -> jnp.ndarray:
        """Draw theta | c from exact Gaussian conditional (MATH_BLUEPRINT.md §6.1).
        counts: shape (n,). Returns shape (1,).
        """
        counts_f = counts.astype(jnp.float64)
        N_c = jnp.sum(counts_f)
        T_c = jnp.sum(counts_f * self.x)
        prec = (1.0 / self.tau_sq) + (N_c / self.s0_sq)
        var = 1.0 / prec
        mean = var * (T_c / self.s0_sq)
        z = jax.random.normal(key, shape=(1,), dtype=jnp.float64)
        return jnp.array([mean], dtype=jnp.float64) + jnp.sqrt(var) * z

    def in_mode_A(self, theta: jnp.ndarray) -> jnp.ndarray:
        """Indicator of mode region A = {theta < 0}. Works on (..., 1)."""
        return theta[..., 0] < 0.0


class GaussianRegressionModel:
    """Experiment 2: Conjugate Gaussian linear regression (MATH_BLUEPRINT.md §6.2)."""

    def __init__(
        self,
        X: np.ndarray | jnp.ndarray,
        y: np.ndarray | jnp.ndarray,
        sigma: float = 0.75,
        tau: float = 3.0,
        lam: float | None = None,
        v_d: np.ndarray | jnp.ndarray | None = None,
        kappa: float = 4.0,
        n_s: int | None = None,
    ):
        X_np = np.asarray(X, dtype=np.float64)
        y_np = np.asarray(y, dtype=np.float64)
        self.X = jnp.asarray(X_np, dtype=jnp.float64)
        self.y = jnp.asarray(y_np, dtype=jnp.float64)
        self.n, self.d = X_np.shape
        self.sigma = float(sigma)
        self.sigma_sq = float(sigma) ** 2
        self.tau = float(tau)
        self.tau_sq = float(tau) ** 2
        self.lam = float(lam) if lam is not None else math.sqrt(float(self.n))

        if v_d is None:
            v_d_np = np.ones(self.d, dtype=np.float64) / math.sqrt(float(self.d))
        else:
            v_d_np = np.asarray(v_d, dtype=np.float64)
        self.v_d = jnp.asarray(v_d_np, dtype=jnp.float64)

        self.P_diag = jnp.full((self.d,), self.tau_sq, dtype=jnp.float64)
        self.P_sqrt = jnp.full((self.d,), self.tau, dtype=jnp.float64)
        self.P_inv = jnp.full((self.d,), 1.0 / self.tau_sq, dtype=jnp.float64)
        self.P_inv_sqrt = jnp.full((self.d,), 1.0 / self.tau, dtype=jnp.float64)

        self._log_norm_phi = -0.5 * math.log(2.0 * math.pi * self.sigma_sq)
        self._log_norm_prior = -0.5 * self.d * math.log(2.0 * math.pi * self.tau_sq)

        # Build data-centred proposal component g_data once (MATH_BLUEPRINT.md §6.2)
        self.kappa = float(kappa)
        self.n_s = int(n_s) if n_s is not None else math.ceil(self.n / 8.0)
        self._build_proposal_components(X_np, y_np)

    def _build_proposal_components(self, X_np: np.ndarray, y_np: np.ndarray) -> None:
        xy = np.column_stack([X_np, y_np])
        std = np.std(xy, axis=0, keepdims=True)
        std = np.where(std > 0.0, std, 1.0)
        xy_std = (xy - np.mean(xy, axis=0, keepdims=True)) / std

        means = np.zeros((self.n, self.d), dtype=np.float64)
        chol_covs = np.zeros((self.n, self.d, self.d), dtype=np.float64)
        s_indices = np.zeros((self.n, self.n_s), dtype=np.int64)
        proj_means = np.zeros((self.n, self.n_s), dtype=np.float64)
        log_norms = np.zeros((self.n,), dtype=np.float64)

        eye_d = np.eye(self.d, dtype=np.float64)
        for i in range(self.n):
            dists = np.sum((xy_std - xy_std[i : i + 1]) ** 2, axis=1)
            S_i = np.argsort(dists)[: self.n_s]
            X_s = X_np[S_i]
            y_s = y_np[S_i]
            prec = (1.0 / self.tau_sq) * eye_d + (1.0 / self.sigma_sq) * (X_s.T @ X_s)
            V_s = np.linalg.inv(prec)
            m_s = V_s @ ((1.0 / self.sigma_sq) * (X_s.T @ y_s))
            cov_i = self.kappa * V_s
            L_i = np.linalg.cholesky(cov_i)
            log_det_i = 2.0 * np.sum(np.log(np.diag(L_i)))
            means[i] = m_s
            chol_covs[i] = L_i
            s_indices[i] = S_i
            proj_means[i] = X_s @ m_s
            log_norms[i] = -0.5 * (self.d * LOG_2PI + log_det_i)

        self.g_means = jnp.asarray(means, dtype=jnp.float64)
        self.g_chols = jnp.asarray(chol_covs, dtype=jnp.float64)
        self.g_s_indices = jnp.asarray(s_indices, dtype=jnp.int64)
        self.g_proj_means = jnp.asarray(proj_means, dtype=jnp.float64)
        self.g_log_norms = jnp.asarray(log_norms, dtype=jnp.float64)

    def log_prior(self, theta: jnp.ndarray) -> jnp.ndarray:
        return self._log_norm_prior - 0.5 * jnp.sum(theta * theta) / self.tau_sq

    def grad_log_prior(self, theta: jnp.ndarray) -> jnp.ndarray:
        return -theta / self.tau_sq

    def log_prior_and_grad(self, theta: jnp.ndarray) -> Tuple[jnp.ndarray, jnp.ndarray]:
        return self.log_prior(theta), self.grad_log_prior(theta)

    def log_phi(self, theta: jnp.ndarray) -> jnp.ndarray:
        res = self.y - (self.X @ theta)
        return self._log_norm_phi - 0.5 * (res * res) / self.sigma_sq

    def log_phi_and_grad(self, theta: jnp.ndarray) -> Tuple[jnp.ndarray, jnp.ndarray]:
        res = self.y - (self.X @ theta)
        log_p = self._log_norm_phi - 0.5 * (res * res) / self.sigma_sq
        grad_log_p = (res / self.sigma_sq)[:, None] * self.X
        return log_p, grad_log_p

    def sample_prior(self, key: jax.Array, num_samples: int) -> jnp.ndarray:
        return self.tau * jax.random.normal(
            key, shape=(num_samples, self.d), dtype=jnp.float64
        )

    def log_g_data(self, theta: jnp.ndarray) -> jnp.ndarray:
        diff = theta[None, :] - self.g_means  # (n, d)
        norm_sq = jnp.sum(diff * diff, axis=1)  # (n,)
        x_theta = self.X @ theta  # (n,)
        proj_diff = x_theta[self.g_s_indices] - self.g_proj_means  # (n, n_s)
        proj_sq = jnp.sum(proj_diff * proj_diff, axis=1)  # (n,)
        quad = (norm_sq / self.tau_sq + proj_sq / self.sigma_sq) / self.kappa
        log_comp = self.g_log_norms - 0.5 * quad
        return jax.nn.logsumexp(log_comp) - math.log(float(self.n))

    def log_g(self, theta: jnp.ndarray) -> jnp.ndarray:
        lp = self.log_prior(theta)
        ld = self.log_g_data(theta)
        return jnp.logaddexp(math.log(0.5) + lp, math.log(0.5) + ld)

    def sample_g(self, key: jax.Array) -> jnp.ndarray:
        k_mix, k_idx, k_norm = jax.random.split(key, 3)
        use_prior = jax.random.uniform(k_mix, shape=(), dtype=jnp.float64) < 0.5
        idx = jax.random.randint(k_idx, shape=(), minval=0, maxval=self.n)
        z = jax.random.normal(k_norm, shape=(self.d,), dtype=jnp.float64)
        prior_draw = self.tau * z
        data_draw = self.g_means[idx] + self.g_chols[idx] @ z
        return jnp.where(use_prior, prior_draw, data_draw)

    def sample_count_posterior(self, key: jax.Array, counts: jnp.ndarray) -> jnp.ndarray:
        """Exact Gaussian conditional theta | c (MATH_BLUEPRINT.md §6.2)."""
        counts_f = counts.astype(jnp.float64)
        wx = self.X * counts_f[:, None]
        prec = (1.0 / self.tau_sq) * jnp.eye(self.d, dtype=jnp.float64) + (
            1.0 / self.sigma_sq
        ) * (self.X.T @ wx)
        rhs = (1.0 / self.sigma_sq) * (self.X.T @ (counts_f * self.y))
        L = jnp.linalg.cholesky(prec)
        # Solve prec @ m_c = rhs and L.T @ z_corr = z
        m_c = jax.scipy.linalg.cho_solve((L, True), rhs)
        z = jax.random.normal(key, shape=(self.d,), dtype=jnp.float64)
        noise = jax.scipy.linalg.solve_triangular(L.T, z, lower=False)
        return m_c + noise

    def in_mode_A(self, theta: jnp.ndarray) -> jnp.ndarray:
        """Indicator of mode region A = {v_d^T theta < 0}."""
        return (theta @ self.v_d) < 0.0


class LogisticRegressionModel:
    """Experiment 2: Non-conjugate logistic regression (MATH_BLUEPRINT.md §6.3)."""

    def __init__(
        self,
        X: np.ndarray | jnp.ndarray,
        y: np.ndarray | jnp.ndarray,
        tau: float = 3.0,
        lam: float | None = None,
        v_d: np.ndarray | jnp.ndarray | None = None,
    ):
        self.X = jnp.asarray(X, dtype=jnp.float64)
        self.y = jnp.asarray(y, dtype=jnp.float64)
        self.n, self.d = self.X.shape
        self.tau = float(tau)
        self.tau_sq = float(tau) ** 2
        self.lam = float(lam) if lam is not None else math.sqrt(float(self.n))
        if v_d is None:
            v_d_np = np.ones(self.d, dtype=np.float64) / math.sqrt(float(self.d))
        else:
            v_d_np = np.asarray(v_d, dtype=np.float64)
        self.v_d = jnp.asarray(v_d_np, dtype=jnp.float64)

        self.P_diag = jnp.full((self.d,), self.tau_sq, dtype=jnp.float64)
        self.P_sqrt = jnp.full((self.d,), self.tau, dtype=jnp.float64)
        self.P_inv = jnp.full((self.d,), 1.0 / self.tau_sq, dtype=jnp.float64)
        self.P_inv_sqrt = jnp.full((self.d,), 1.0 / self.tau, dtype=jnp.float64)

        self._log_norm_prior = -0.5 * self.d * math.log(2.0 * math.pi * self.tau_sq)

    def log_prior(self, theta: jnp.ndarray) -> jnp.ndarray:
        return self._log_norm_prior - 0.5 * jnp.sum(theta * theta) / self.tau_sq

    def grad_log_prior(self, theta: jnp.ndarray) -> jnp.ndarray:
        return -theta / self.tau_sq

    def log_prior_and_grad(self, theta: jnp.ndarray) -> Tuple[jnp.ndarray, jnp.ndarray]:
        return self.log_prior(theta), self.grad_log_prior(theta)

    def log_phi(self, theta: jnp.ndarray) -> jnp.ndarray:
        u = self.X @ theta
        signs = 2.0 * self.y - 1.0
        return -jax.nn.softplus(-signs * u)

    def log_phi_and_grad(self, theta: jnp.ndarray) -> Tuple[jnp.ndarray, jnp.ndarray]:
        u = self.X @ theta
        signs = 2.0 * self.y - 1.0
        log_p = -jax.nn.softplus(-signs * u)
        probs = jax.nn.sigmoid(u)
        grad_log_p = (self.y - probs)[:, None] * self.X
        return log_p, grad_log_p

    def sample_prior(self, key: jax.Array, num_samples: int) -> jnp.ndarray:
        return self.tau * jax.random.normal(
            key, shape=(num_samples, self.d), dtype=jnp.float64
        )

    def log_g(self, theta: jnp.ndarray) -> jnp.ndarray:
        return self.log_prior(theta)

    def sample_g(self, key: jax.Array) -> jnp.ndarray:
        return self.tau * jax.random.normal(key, shape=(self.d,), dtype=jnp.float64)

    def in_mode_A(self, theta: jnp.ndarray) -> jnp.ndarray:
        return (theta @ self.v_d) < 0.0


class LearnableVarianceModel:
    """Experiment 3: Gaussian with learnable variance, inverse-gamma prior (MATH_BLUEPRINT.md §6.4).
    Working coordinates theta = (nu, s) where v = exp(s).
    """

    def __init__(
        self,
        y: np.ndarray | jnp.ndarray,
        b_v: float = 0.04,
        a_v: float = 3.0,
        tau_nu: float = 2.0,
        lam: float | None = None,
    ):
        y_np = np.asarray(y, dtype=np.float64)
        self.y = jnp.asarray(y_np, dtype=jnp.float64)
        self.n = int(y_np.shape[0])
        self.d = 2
        self.b_v = float(b_v)
        self.a_v = float(a_v)
        self.tau_nu = float(tau_nu)
        self.tau_nu_sq = float(tau_nu) ** 2
        self.lam = float(lam) if lam is not None else math.sqrt(float(self.n))

        # Preconditioner P = diag(tau_nu^2, psi'(a_v)) with psi'(3) = pi^2/6 - 5/4
        trigamma_3 = (math.pi ** 2) / 6.0 - 1.25
        self.P_diag = jnp.array([self.tau_nu_sq, trigamma_3], dtype=jnp.float64)
        self.P_sqrt = jnp.sqrt(self.P_diag)
        self.P_inv = 1.0 / self.P_diag
        self.P_inv_sqrt = 1.0 / self.P_sqrt

        # Normalisation constant of log pi(nu, s) including Jacobian dv/ds = exp(s)
        self._log_norm_prior = (
            -0.5 * math.log(2.0 * math.pi * self.tau_nu_sq)
            + self.a_v * math.log(self.b_v)
            - math.lgamma(self.a_v)
        )

        # Data-centred proposal widths varsigma_i = max{min_{k != i} |y_k - y_i|, 10^-3}
        varsigma = np.empty(self.n, dtype=np.float64)
        for i in range(self.n):
            diffs = np.abs(np.delete(y_np, i) - y_np[i])
            varsigma[i] = max(float(np.min(diffs)), 1e-3)
        self.varsigma = jnp.asarray(varsigma, dtype=jnp.float64)
        self.varsigma_sq = self.varsigma ** 2
        self.log_varsigma_sq = jnp.log(self.varsigma_sq)

    def log_prior(self, theta: jnp.ndarray) -> jnp.ndarray:
        nu, s = theta[0], theta[1]
        inv_v = jnp.exp(-s)
        return (
            self._log_norm_prior
            - 0.5 * (nu * nu) / self.tau_nu_sq
            - self.a_v * s
            - self.b_v * inv_v
        )

    def grad_log_prior(self, theta: jnp.ndarray) -> jnp.ndarray:
        nu, s = theta[0], theta[1]
        inv_v = jnp.exp(-s)
        d_nu = -nu / self.tau_nu_sq
        d_s = -self.a_v + self.b_v * inv_v
        return jnp.array([d_nu, d_s], dtype=jnp.float64)

    def log_prior_and_grad(self, theta: jnp.ndarray) -> Tuple[jnp.ndarray, jnp.ndarray]:
        nu, s = theta[0], theta[1]
        inv_v = jnp.exp(-s)
        lp = (
            self._log_norm_prior
            - 0.5 * (nu * nu) / self.tau_nu_sq
            - self.a_v * s
            - self.b_v * inv_v
        )
        grad = jnp.array([-nu / self.tau_nu_sq, -self.a_v + self.b_v * inv_v], dtype=jnp.float64)
        return lp, grad

    def log_phi(self, theta: jnp.ndarray) -> jnp.ndarray:
        nu, s = theta[0], theta[1]
        inv_v = jnp.exp(-s)
        diff = self.y - nu
        return -0.5 * LOG_2PI - 0.5 * s - 0.5 * (diff * diff) * inv_v

    def log_phi_and_grad(self, theta: jnp.ndarray) -> Tuple[jnp.ndarray, jnp.ndarray]:
        nu, s = theta[0], theta[1]
        inv_v = jnp.exp(-s)
        diff = self.y - nu
        sq_scaled = 0.5 * (diff * diff) * inv_v
        log_p = -0.5 * LOG_2PI - 0.5 * s - sq_scaled
        d_nu = diff * inv_v
        d_s = -0.5 + sq_scaled
        grad_log_p = jnp.stack([d_nu, d_s], axis=-1)
        return log_p, grad_log_p

    def sample_prior(self, key: jax.Array, num_samples: int) -> jnp.ndarray:
        """Sample nu ~ N(0, tau_nu^2), v ~ IG(a_v, b_v) as b_v / Gamma(a_v, 1), s = log v."""
        k_nu, k_v = jax.random.split(key)
        nu = self.tau_nu * jax.random.normal(k_nu, shape=(num_samples,), dtype=jnp.float64)
        gamma_draw = jax.random.gamma(k_v, self.a_v, shape=(num_samples,), dtype=jnp.float64)
        s = jnp.log(self.b_v) - jnp.log(gamma_draw)
        return jnp.stack([nu, s], axis=-1)

    def sample_near_needle_bank(self, key: jax.Array, num_samples: int) -> jnp.ndarray:
        """Near-needle initial bank (MATH_BLUEPRINT.md §6.4):
        nu^(j)_0 ~ N(1, 0.01^2), s^(j)_0 = log(10^-4).
        """
        nu = 1.0 + 0.01 * jax.random.normal(key, shape=(num_samples,), dtype=jnp.float64)
        s = jnp.full((num_samples,), math.log(1e-4), dtype=jnp.float64)
        return jnp.stack([nu, s], axis=-1)

    def log_g_data(self, theta: jnp.ndarray) -> jnp.ndarray:
        nu, s = theta[0], theta[1]
        log_nu = (
            -0.5 * jnp.log(2.0 * math.pi * self.varsigma_sq)
            - 0.5 * ((nu - self.y) ** 2) / self.varsigma_sq
        )
        log_s = (
            -0.5 * LOG_2PI
            - 0.5 * ((s - self.log_varsigma_sq) ** 2)
        )
        return jax.nn.logsumexp(log_nu + log_s) - math.log(float(self.n))

    def log_g(self, theta: jnp.ndarray) -> jnp.ndarray:
        lp = self.log_prior(theta)
        ld = self.log_g_data(theta)
        return jnp.logaddexp(math.log(0.5) + lp, math.log(0.5) + ld)

    def sample_g(self, key: jax.Array) -> jnp.ndarray:
        k_mix, k_prior, k_idx, k_norm = jax.random.split(key, 4)
        use_prior = jax.random.uniform(k_mix, shape=(), dtype=jnp.float64) < 0.5
        prior_draw = self.sample_prior(k_prior, 1)[0]
        idx = jax.random.randint(k_idx, shape=(), minval=0, maxval=self.n)
        z = jax.random.normal(k_norm, shape=(2,), dtype=jnp.float64)
        nu_data = self.y[idx] + self.varsigma[idx] * z[0]
        s_data = self.log_varsigma_sq[idx] + z[1]
        data_draw = jnp.array([nu_data, s_data], dtype=jnp.float64)
        return jnp.where(use_prior, prior_draw, data_draw)

    def sample_count_posterior_subsweep(
        self, key: jax.Array, theta: jnp.ndarray, counts: jnp.ndarray
    ) -> jnp.ndarray:
        """One Gibbs sub-sweep of exact conditionals for (nu, s) | c (MATH_BLUEPRINT.md §6.4):
        nu | v, c ~ N( (sum c_i y_i / v) / (tau_nu^-2 + N_c / v), 1 / (tau_nu^-2 + N_c / v) )
        v | nu, c ~ IG( a_v + N_c / 2, b_v + 0.5 sum c_i (y_i - nu)^2 ), s = log v.
        """
        k_nu, k_v = jax.random.split(key)
        counts_f = counts.astype(jnp.float64)
        N_c = jnp.sum(counts_f)
        T_c = jnp.sum(counts_f * self.y)

        v_curr = jnp.exp(theta[1])
        prec_nu = (1.0 / self.tau_nu_sq) + (N_c / v_curr)
        var_nu = 1.0 / prec_nu
        mean_nu = var_nu * (T_c / v_curr)
        nu_new = mean_nu + jnp.sqrt(var_nu) * jax.random.normal(k_nu, shape=(), dtype=jnp.float64)

        shape_v = self.a_v + 0.5 * N_c
        scale_v = self.b_v + 0.5 * jnp.sum(counts_f * ((self.y - nu_new) ** 2))
        gamma_draw = jax.random.gamma(k_v, shape_v, shape=(), dtype=jnp.float64)
        s_new = jnp.log(scale_v) - jnp.log(gamma_draw)
        return jnp.array([nu_new, s_new], dtype=jnp.float64)

    def in_mode_A(self, theta: jnp.ndarray) -> jnp.ndarray:
        """Needle mode region in Exp. 3: nu > 0 (around +1 cluster)."""
        return theta[..., 0] > 0.0
