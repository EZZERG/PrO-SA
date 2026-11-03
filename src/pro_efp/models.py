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


# ---------------------------------------------------------------------------
# Theophylline Population Pharmacokinetics Models (Tier 1 Bateman & Tier 2 MM-ODE)
# ---------------------------------------------------------------------------

class TheophModel:
    """Two-Tier Theophylline PK model (theophylline_pk_and_ode_experiment_specification.md §3):
      - Tier 1 ('bateman'): Analytical 1-compartment Bateman solution with smooth limit at ka ~ ke.
      - Tier 2 ('mm_ode'): Nonlinear Michaelis-Menten saturable-elimination ODE integrated via
        50-step vectorized RK4 on [0, 25] hr across all 12 subjects with cubic-Hermite interpolation.
      - Mode A ('pointwise', d = 120, lam = sqrt(120)): Pointwise post-dose observations.
      - Mode B ('windowed', d = 36, lam = 6.0): Subject-phase geometric-mean window blocks.
    Parameter vector theta = (theta_1, theta_2, theta_3) in R^3 where:
      k_a = exp(theta_1), k_e = exp(theta_2), V = exp(theta_3).
    """

    def __init__(
        self,
        ds: dict,
        tier: str = "bateman",
        mode: str = "pointwise",
        k_rk4: int = 50,
        t_max: float = 25.0,
    ):
        tier_norm = tier.lower().replace("theoph_", "")
        if tier_norm not in ("bateman", "mm_ode"):
            raise ValueError(f"Unknown Theoph tier: {tier}")
        mode_norm = mode.lower()
        if mode_norm in ("a", "pointwise"):
            mode_norm = "pointwise"
        elif mode_norm in ("b", "windowed"):
            mode_norm = "windowed"
        else:
            raise ValueError(f"Unknown Theoph mode: {mode}")

        self.tier = tier_norm
        self.mode = mode_norm
        self.S = int(ds["S"])
        self.M = int(ds["M"])
        self.n_obs = int(ds["n"])
        self.d = 3  # parameter dimension k = 3
        self.n = self.n_obs if self.mode == "pointwise" else int(ds["d_windowed"])
        self.lam = (
            float(ds["lam_pointwise"])
            if self.mode == "pointwise"
            else float(ds["lam_windowed"])
        )

        self.sigma_obs = float(ds["sigma_obs"])
        self.sigma_obs_sq = self.sigma_obs ** 2
        self.gamma_mm = float(ds["gamma_mm"])
        self.k_rk4 = int(k_rk4)
        self.t_max = float(t_max)
        self.dt_rk4 = self.t_max / float(self.k_rk4)

        mu_0_np = np.asarray(ds["mu_0"], dtype=np.float64)
        sigma_0_np = np.asarray(ds["sigma_0"], dtype=np.float64)
        self.mu_0 = jnp.asarray(mu_0_np, dtype=jnp.float64)
        self.sigma_0 = jnp.asarray(sigma_0_np, dtype=jnp.float64)
        self.sigma_0_sq = self.sigma_0 ** 2

        # Diagonal mass / preconditioner P = Sigma_0 (§3.1, §5.2)
        self.P_diag = self.sigma_0_sq
        self.P_sqrt = self.sigma_0
        self.P_inv = 1.0 / self.sigma_0_sq
        self.P_inv_sqrt = 1.0 / self.sigma_0

        self._log_norm_prior = -0.5 * float(np.sum(np.log(2.0 * math.pi * (sigma_0_np ** 2))))
        self._log_norm_phi = -0.5 * math.log(2.0 * math.pi * self.sigma_obs_sq)

        # Data arrays
        self.time = jnp.asarray(ds["time"], dtype=jnp.float64)            # (120,)
        self.dose = jnp.asarray(ds["dose"], dtype=jnp.float64)            # (120,)
        self.y = jnp.asarray(ds["conc"], dtype=jnp.float64)               # (120,)
        self.subject_dose = jnp.asarray(ds["subject_dose"], dtype=jnp.float64)  # (12,)
        self.subject_time = jnp.asarray(ds["subject_time"], dtype=jnp.float64)  # (12, 10)
        self.subject_conc = jnp.asarray(ds["subject_conc"], dtype=jnp.float64)  # (12, 10)
        self.block_weights = jnp.asarray(ds["block_weights"], dtype=jnp.float64)  # (36, 120)

        # Precompute interpolation indices and weights on the uniform RK4 grid [0, t_max]
        scaled_t = np.asarray(ds["subject_time"], dtype=np.float64) / self.dt_rk4
        rk4_idx_np = np.clip(np.floor(scaled_t).astype(np.int64), 0, self.k_rk4 - 1)
        u_np = scaled_t - rk4_idx_np.astype(np.float64)
        u2_np = u_np * u_np
        u3_np = u2_np * u_np
        self._rk4_idx = jnp.asarray(rk4_idx_np, dtype=jnp.int64)                  # (12, 10)
        self._rk4_s_idx = jnp.arange(self.S, dtype=jnp.int64)[:, None]            # (12, 1)
        self._h00 = jnp.asarray(2.0 * u3_np - 3.0 * u2_np + 1.0, dtype=jnp.float64)
        self._h10 = jnp.asarray((u3_np - 2.0 * u2_np + u_np) * self.dt_rk4, dtype=jnp.float64)
        self._h01 = jnp.asarray(-2.0 * u3_np + 3.0 * u2_np, dtype=jnp.float64)
        self._h11 = jnp.asarray((u3_np - u2_np) * self.dt_rk4, dtype=jnp.float64)
        self._rk4_steps = jnp.arange(self.k_rk4, dtype=jnp.float64)
        steps_np = np.arange(self.k_rk4, dtype=np.float64) * self.dt_rk4
        t_stages_np = np.stack(
            [steps_np, steps_np + 0.5 * self.dt_rk4, steps_np + self.dt_rk4], axis=-1
        )  # (50, 3)
        self._rk4_t_stages = jnp.asarray(t_stages_np, dtype=jnp.float64)
        self._eye3 = jnp.eye(3, dtype=jnp.float64)

        # Defensive independence proposal g(theta) (§5.1)
        nls_key = "theta_nls_bateman" if self.tier == "bateman" else "theta_nls_mm_ode"
        self.g_nls_means = jnp.asarray(ds[nls_key], dtype=jnp.float64)  # (12, 3)
        self.g_nls_std = 0.15
        self.g_nls_var = 0.15 ** 2
        self._log_norm_g_nls = -1.5 * math.log(2.0 * math.pi * self.g_nls_var)
        self._fast_absorber_thresh = math.log(1.8)

    def log_prior(self, theta: jnp.ndarray) -> jnp.ndarray:
        diff = theta - self.mu_0
        return self._log_norm_prior - 0.5 * jnp.sum((diff * diff) * self.P_inv)

    def grad_log_prior(self, theta: jnp.ndarray) -> jnp.ndarray:
        return -(theta - self.mu_0) * self.P_inv

    def log_prior_and_grad(self, theta: jnp.ndarray) -> Tuple[jnp.ndarray, jnp.ndarray]:
        diff = theta - self.mu_0
        lp = self._log_norm_prior - 0.5 * jnp.sum((diff * diff) * self.P_inv)
        grad = -diff * self.P_inv
        return lp, grad

    def predict_conc_bateman_and_grad(
        self, theta: jnp.ndarray
    ) -> Tuple[jnp.ndarray, jnp.ndarray]:
        """Analytical 1-compartment Bateman concentration C_lin(t_i; theta, D_i) and exact
        analytical gradient nabla_theta C_lin(t_i; theta, D_i) (§3.2 Tier 1).
        Returns (C, grad_C) of shapes (120,) and (120, 3).
        """
        t1, t2, t3 = theta[0], theta[1], theta[2]
        ka = jnp.exp(t1)
        ke = jnp.exp(t2)
        V = jnp.exp(t3)

        t = self.time
        D = self.dose
        Ea = jnp.exp(-ka * t)
        Ee = jnp.exp(-ke * t)
        delta = ka - ke
        is_close = jnp.abs(t1 - t2) < 1e-5
        safe_delta = jnp.where(is_close, 1.0, delta)

        # Standard branch (|theta_1 - theta_2| >= 1e-5)
        pref = (D * ka) / (V * safe_delta)
        diff_E = Ee - Ea
        c_std = pref * diff_E
        dc_dt1_std = pref * (ka * t * Ea - (ke * diff_E) / safe_delta)
        dc_dt2_std = pref * ke * ((diff_E / safe_delta) - t * Ee)

        # Smooth limit branch (|theta_1 - theta_2| < 1e-5)
        kbar = 0.5 * (ka + ke)
        Ebar = jnp.exp(-kbar * t)
        base_lim = (D * ka * t / V) * Ebar
        corr = 1.0 - ((delta * delta) * (t * t)) / 24.0
        c_lim = base_lim * corr
        dc_dt1_lim = base_lim * (
            (1.0 - 0.5 * ka * t) * corr - (delta * ka * (t * t)) / 12.0
        )
        dc_dt2_lim = base_lim * (
            (-0.5 * ke * t) * corr + (delta * ke * (t * t)) / 12.0
        )

        c_pred = jnp.where(is_close, c_lim, c_std)
        dc_dt1 = jnp.where(is_close, dc_dt1_lim, dc_dt1_std)
        dc_dt2 = jnp.where(is_close, dc_dt2_lim, dc_dt2_std)
        dc_dt3 = -c_pred
        grad_c = jnp.stack([dc_dt1, dc_dt2, dc_dt3], axis=-1)
        return c_pred, grad_c

    def predict_conc_bateman(self, theta: jnp.ndarray) -> jnp.ndarray:
        t1, t2, t3 = theta[0], theta[1], theta[2]
        ka = jnp.exp(t1)
        ke = jnp.exp(t2)
        V = jnp.exp(t3)
        t = self.time
        D = self.dose
        delta = ka - ke
        is_close = jnp.abs(t1 - t2) < 1e-5
        safe_delta = jnp.where(is_close, 1.0, delta)
        c_std = (D * ka / (V * safe_delta)) * (jnp.exp(-ke * t) - jnp.exp(-ka * t))
        kbar = 0.5 * (ka + ke)
        c_lim = (D * ka * t / V) * jnp.exp(-kbar * t) * (1.0 - ((delta * delta) * (t * t)) / 24.0)
        return jnp.where(is_close, c_lim, c_std)

    def predict_conc_mm_ode(self, theta: jnp.ndarray) -> jnp.ndarray:
        """Vectorized 50-step RK4 integration of the 12-subject Michaelis-Menten ODE on [0, 25] hr
        with cubic-Hermite interpolation at the 10 observation times per subject (§3.2 Tier 2).
        Returns C of shape (120,).
        """
        ka = jnp.exp(theta[0])
        ke = jnp.exp(theta[1])
        V = jnp.exp(theta[2])
        dt = self.dt_rk4
        gamma = self.gamma_mm
        doses = self.subject_dose  # (12,)
        inflow_scale = (doses * ka) / V  # (12,)
        exp_stages = jnp.exp(-ka * self._rk4_t_stages)  # (50, 3)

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

        c0 = jnp.zeros((self.S,), dtype=jnp.float64)
        c_final, (c_hist, d_hist) = jax.lax.scan(rk4_step, c0, exp_stages)
        d_final = rhs_from_exp(exp_stages[-1, 2], c_final)
        c_grid = jnp.concatenate([c_hist, c_final[None, :]], axis=0)  # (K+1, 12)
        d_grid = jnp.concatenate([d_hist, d_final[None, :]], axis=0)  # (K+1, 12)

        c0_i = c_grid[self._rk4_idx, self._rk4_s_idx]
        c1_i = c_grid[self._rk4_idx + 1, self._rk4_s_idx]
        d0_i = d_grid[self._rk4_idx, self._rk4_s_idx]
        d1_i = d_grid[self._rk4_idx + 1, self._rk4_s_idx]
        c_mat = (
            self._h00 * c0_i
            + self._h10 * d0_i
            + self._h01 * c1_i
            + self._h11 * d1_i
        )  # (12, 10)
        return c_mat.reshape(-1)

    def predict_conc_mm_ode_and_grad(
        self, theta: jnp.ndarray
    ) -> Tuple[jnp.ndarray, jnp.ndarray]:
        """Evaluate C(theta) and nabla_theta C(theta) for Tier 2 via a single fused
        forward-sensitivity 50-step RK4 scan carrying state + 3 parameter tangents (12, 4).
        """
        ka = jnp.exp(theta[0])
        ke = jnp.exp(theta[1])
        V = jnp.exp(theta[2])
        dt = self.dt_rk4
        gamma = self.gamma_mm
        doses = self.subject_dose  # (12,)
        inflow_scale = (doses * ka) / V  # (12,)
        exp_stages = jnp.exp(-ka * self._rk4_t_stages)  # (50, 3)
        one_minus_kat_stages = 1.0 - ka * self._rk4_t_stages  # (50, 3)

        def rhs_with_sens(e_val: jnp.ndarray, om_kat: jnp.ndarray, y_val: jnp.ndarray) -> jnp.ndarray:
            # y_val: (12, 4) where col 0 is c and cols 1..3 are dc/dtheta_1..3
            c = y_val[:, 0]
            j1 = y_val[:, 1]
            j2 = y_val[:, 2]
            j3 = y_val[:, 3]

            inflow = inflow_scale * e_val  # (12,)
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

        y0 = jnp.zeros((self.S, 4), dtype=jnp.float64)
        y_final, (y_hist, d_hist) = jax.lax.scan(
            rk4_step, y0, (exp_stages, one_minus_kat_stages)
        )
        d_final = rhs_with_sens(exp_stages[-1, 2], one_minus_kat_stages[-1, 2], y_final)
        y_grid = jnp.concatenate([y_hist, y_final[None, :, :]], axis=0)  # (K+1, 12, 4)
        d_grid = jnp.concatenate([d_hist, d_final[None, :, :]], axis=0)  # (K+1, 12, 4)

        y0_i = y_grid[self._rk4_idx, self._rk4_s_idx]  # (12, 10, 4)
        y1_i = y_grid[self._rk4_idx + 1, self._rk4_s_idx]
        d0_i = d_grid[self._rk4_idx, self._rk4_s_idx]
        d1_i = d_grid[self._rk4_idx + 1, self._rk4_s_idx]
        y_mat = (
            self._h00[:, :, None] * y0_i
            + self._h10[:, :, None] * d0_i
            + self._h01[:, :, None] * y1_i
            + self._h11[:, :, None] * d1_i
        )  # (12, 10, 4)
        y_flat = y_mat.reshape(-1, 4)
        return y_flat[:, 0], y_flat[:, 1:4]

    def predict_conc(self, theta: jnp.ndarray) -> jnp.ndarray:
        if self.tier == "bateman":
            return self.predict_conc_bateman(theta)
        return self.predict_conc_mm_ode(theta)

    def predict_conc_and_grad(
        self, theta: jnp.ndarray
    ) -> Tuple[jnp.ndarray, jnp.ndarray]:
        if self.tier == "bateman":
            return self.predict_conc_bateman_and_grad(theta)
        return self.predict_conc_mm_ode_and_grad(theta)

    def log_phi_pointwise(self, theta: jnp.ndarray) -> jnp.ndarray:
        c_pred = self.predict_conc(theta)
        res = self.y - c_pred
        return self._log_norm_phi - 0.5 * (res * res) / self.sigma_obs_sq

    def log_phi(self, theta: jnp.ndarray) -> jnp.ndarray:
        """theta: shape (3,). Returns shape (self.n,) log phi_i(theta)."""
        lp_pt = self.log_phi_pointwise(theta)
        if self.mode == "pointwise":
            return lp_pt
        return self.block_weights @ lp_pt

    def log_phi_and_grad(self, theta: jnp.ndarray) -> Tuple[jnp.ndarray, jnp.ndarray]:
        """theta: shape (3,). Returns (log_phi, grad_log_phi) of shapes (self.n,) and (self.n, 3)."""
        c_pred, grad_c = self.predict_conc_and_grad(theta)
        res = self.y - c_pred  # (120,)
        lp_pt = self._log_norm_phi - 0.5 * (res * res) / self.sigma_obs_sq
        grad_lp_pt = (res / self.sigma_obs_sq)[:, None] * grad_c  # (120, 3)
        if self.mode == "pointwise":
            return lp_pt, grad_lp_pt
        return self.block_weights @ lp_pt, self.block_weights @ grad_lp_pt

    def sample_prior(self, key: jax.Array, num_samples: int) -> jnp.ndarray:
        z = jax.random.normal(key, shape=(num_samples, 3), dtype=jnp.float64)
        return self.mu_0[None, :] + z * self.P_sqrt[None, :]

    def log_g_data(self, theta: jnp.ndarray) -> jnp.ndarray:
        diff = theta[None, :] - self.g_nls_means  # (12, 3)
        sq_dist = jnp.sum(diff * diff, axis=1)
        log_comp = self._log_norm_g_nls - 0.5 * sq_dist / self.g_nls_var
        return jax.nn.logsumexp(log_comp) - math.log(float(self.S))

    def log_g(self, theta: jnp.ndarray) -> jnp.ndarray:
        """Defensive independence proposal g(theta) = 0.5 N(mu_0, Sigma_0) + 0.5 g_data(theta) (§5.1)."""
        lp = self.log_prior(theta)
        ld = self.log_g_data(theta)
        return jnp.logaddexp(math.log(0.5) + lp, math.log(0.5) + ld)

    def sample_g(self, key: jax.Array) -> jnp.ndarray:
        k_mix, k_idx, k_norm = jax.random.split(key, 3)
        use_prior = jax.random.uniform(k_mix, shape=(), dtype=jnp.float64) < 0.5
        idx = jax.random.randint(k_idx, shape=(), minval=0, maxval=self.S)
        z = jax.random.normal(k_norm, shape=(3,), dtype=jnp.float64)
        prior_draw = self.mu_0 + self.P_sqrt * z
        data_draw = self.g_nls_means[idx] + self.g_nls_std * z
        return jnp.where(use_prior, prior_draw, data_draw)

    def in_mode_A(self, theta: jnp.ndarray) -> jnp.ndarray:
        """Fast-absorber subpopulation A = {theta_1 > log(1.8)} (§6)."""
        return theta[..., 0] > self._fast_absorber_thresh
