"""Newton's method for the log-score PrO posterior dual problem
(markdowns/newton_baseline_implementation.md).
"""

from __future__ import annotations

import math
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
from scipy.linalg import LinAlgError, cho_factor, cho_solve
from scipy.special import logsumexp


def unnormalized_duality_gap(
    z: np.ndarray,
    mu: np.ndarray,
    c: float,
) -> float:
    """Compute the unnormalized duality gap G(z) = c * sum_{i=1}^n (r_i - 1 - log r_i)
    where r_i = mu_i(z) / z_i, evaluated stably via expm1(u_i) - u_i with u_i = log(mu_i) - log(z_i).
    """
    z_arr = np.asarray(z, dtype=np.float64)
    mu_arr = np.asarray(mu, dtype=np.float64)
    if np.any(z_arr <= 0.0) or np.any(mu_arr <= 0.0):
        return float("inf")
    u = np.log(mu_arr) - np.log(z_arr)
    summands = np.expm1(u) - u
    return float(c * np.sum(summands))


def normalized_duality_gap(
    z: np.ndarray,
    mu: np.ndarray,
) -> float:
    """Compute the normalized duality gap G(z) / lam = (1/n) sum_{i=1}^n (r_i - 1 - log r_i)."""
    z_arr = np.asarray(z, dtype=np.float64)
    mu_arr = np.asarray(mu, dtype=np.float64)
    if np.any(z_arr <= 0.0) or np.any(mu_arr <= 0.0):
        return float("inf")
    u = np.log(mu_arr) - np.log(z_arr)
    return float(np.mean(np.expm1(u) - u))


def rms_fixed_point_residual(
    z: np.ndarray,
    mu: np.ndarray,
) -> float:
    """Compute R(z) = ||z - mu(z)||_2 / sqrt(n)."""
    z_arr = np.asarray(z, dtype=np.float64)
    mu_arr = np.asarray(mu, dtype=np.float64)
    diff = z_arr - mu_arr
    return float(np.sqrt(np.mean(diff * diff)))


def discrete_support_moments(
    eta: np.ndarray,
    Phi: np.ndarray,
    log_w: np.ndarray,
    compute_cov: bool = True,
) -> Dict[str, Any]:
    """Compute A_M(eta), tilt masses q_j, mean mu_M(z), and optionally covariance C_M(z)
    on a fixed support with feature matrix Phi of shape (M, n) and normalized log base masses log_w (M,).

    Equations from newton_baseline_implementation.md:
      s_j = log w_j + <eta, Phi^(j)>
      h_j = exp(s_j - max_l s_l)
      A_M(eta) = max_j s_j + log sum_j h_j
      q_j = h_j / sum_l h_l
      mu_M(z) = sum_j q_j Phi^(j)
      C_M(z) = sum_j q_j (Phi^(j) - mu_M(z))(Phi^(j) - mu_M(z))^T
    """
    eta_arr = np.asarray(eta, dtype=np.float64)
    if not np.all(np.isfinite(eta_arr)) or np.any(eta_arr <= 0.0):
        return {"finite": False}

    # s_j = log w_j + <eta, Phi^(j)>
    with np.errstate(over="ignore", invalid="ignore"):
        s = log_w + (Phi @ eta_arr)
    if not np.all(np.isfinite(s)):
        return {"finite": False}

    s_max = float(np.max(s))
    h = np.exp(s - s_max)
    sum_h = float(np.sum(h))
    if not math.isfinite(sum_h) or sum_h <= 0.0:
        return {"finite": False}

    A_val = s_max + math.log(sum_h)
    q = h / sum_h
    mu = q @ Phi  # (n,)

    out: Dict[str, Any] = {
        "finite": True,
        "A": float(A_val),
        "q": q,
        "mu": mu,
    }
    if compute_cov:
        centered = Phi - mu[None, :]  # (M, n)
        w_centered = centered * q[:, None]
        C = w_centered.T @ centered  # (n, n)
        C = 0.5 * (C + C.T)
        out["C"] = C
    return out


def solve_newton_pro_log_score(
    n: int,
    lam: float,
    Phi_atoms: Optional[np.ndarray] = None,
    weights: Optional[np.ndarray] = None,
    z_ref: Optional[np.ndarray] = None,
    moment_fn: Optional[Callable[[np.ndarray, bool], Dict[str, Any]]] = None,
    z0: Optional[np.ndarray] = None,
    tol: float = 1e-10,
    max_iter: int = 200,
    armijo_c1: float = 1e-4,
    min_step_t: float = 2.0 ** (-52),
    time_cap_s: Optional[float] = None,
    start_time_s: Optional[float] = None,
) -> Dict[str, Any]:
    """Solve the log-score PrO posterior dual problem by damped Cholesky Newton ascent in psi = log eta
    (markdowns/newton_baseline_implementation.md).

    Supports:
      1. Fixed Monte Carlo / quadrature / discrete support via `Phi_atoms` (shape (M, n)) and
         optional `weights` (shape (M,)) or reference tilt `z_ref` (shape (n,)).
      2. Analytic / custom moment oracle `moment_fn(eta, compute_cov)` returning
         {"finite": bool, "A": float, "mu": (n,), "C": (n, n), ...}.
    """
    t0 = start_time_s if start_time_s is not None else time.perf_counter()
    c = float(lam) / float(n)

    if moment_fn is None:
        if Phi_atoms is None:
            raise ValueError("Must provide either Phi_atoms or moment_fn.")
        Phi = np.asarray(Phi_atoms, dtype=np.float64)
        if Phi.ndim != 2 or Phi.shape[1] != n:
            raise ValueError(f"Expected Phi_atoms of shape (M, {n}), got {Phi.shape}")
        M = Phi.shape[0]

        if z_ref is not None:
            z_ref_arr = np.asarray(z_ref, dtype=np.float64)
            eta_ref = c / z_ref_arr
            log_w_unnorm = -(Phi @ eta_ref)
            if weights is not None:
                w_in = np.asarray(weights, dtype=np.float64)
                log_w_unnorm = log_w_unnorm + np.log(w_in)
            log_w = log_w_unnorm - float(logsumexp(log_w_unnorm))
            w_norm = np.exp(log_w)
        elif weights is not None:
            w_in = np.asarray(weights, dtype=np.float64)
            if np.any(w_in <= 0.0):
                raise ValueError("All support weights must be strictly positive.")
            w_norm = w_in / float(np.sum(w_in))
            log_w = np.log(w_norm)
        else:
            w_norm = np.full(M, 1.0 / float(M), dtype=np.float64)
            log_w = np.full(M, -math.log(float(M)), dtype=np.float64)

        # Verify each feature is positive at some node of positive mass
        max_phi_per_feature = np.max(Phi[w_norm > 0.0], axis=0)
        if np.any(max_phi_per_feature <= 0.0):
            raise ValueError("Each feature must be positive at some support node of positive mass.")

        def _eval_moments(eta_vec: np.ndarray, compute_cov: bool = True) -> Dict[str, Any]:
            return discrete_support_moments(eta_vec, Phi, log_w, compute_cov=compute_cov)

        if z0 is None:
            z_init = w_norm @ Phi
        else:
            z_init = np.asarray(z0, dtype=np.float64).copy()
        support_type = f"discrete_M{M}"
    else:
        _eval_moments = moment_fn
        if z0 is None:
            raise ValueError("z0 must be supplied when using a custom moment_fn.")
        z_init = np.asarray(z0, dtype=np.float64).copy()
        support_type = "custom_oracle"

    if np.any(z_init <= 0.0) or not np.all(np.isfinite(z_init)):
        raise ValueError("Initial z0 must be finite and strictly positive.")

    z = z_init.copy()
    psi = math.log(c) - np.log(z)
    eta = np.exp(psi)

    mom = _eval_moments(eta, True)
    if not mom.get("finite", False):
        return {
            "status": "initial_eval_failed",
            "z": z,
            "psi": psi,
            "eta": eta,
            "mu": np.full_like(z, np.nan),
            "q_weights": None,
            "gap_unnormalized": float("nan"),
            "gap_normalized": float("nan"),
            "rms_residual": float("nan"),
            "iterations": 0,
            "history": [],
            "support_type": support_type,
            "elapsed_s": time.perf_counter() - t0,
        }

    history: List[Dict[str, Any]] = []
    status = "max_iter"

    for it in range(max_iter + 1):
        mu = mom["mu"]
        A_val = float(mom["A"])
        g_val = float(c * np.sum(psi) - A_val)
        gap_unnorm = unnormalized_duality_gap(z, mu, c)
        gap_norm = gap_unnorm / float(lam)
        rms_res = rms_fixed_point_residual(z, mu)
        elapsed = time.perf_counter() - t0

        history.append(
            {
                "iter": it,
                "elapsed_s": elapsed,
                "g": g_val,
                "gap_unnormalized": gap_unnorm,
                "gap_normalized": gap_norm,
                "rms_residual": rms_res,
                "z": z.copy(),
            }
        )

        # Step 2: check stopping criterion on unnormalized duality gap G(z) <= tol
        if gap_unnorm <= tol:
            status = "converged"
            break

        if it == max_iter:
            status = "max_iter"
            break

        if time_cap_s is not None and elapsed >= time_cap_s:
            status = "cap_hit"
            break

        # Step 3: Form b = c 1 - eta * mu and B = diag(eta * mu) + D_eta C(z) D_eta
        eta_mu = eta * mu
        b = c - eta_mu
        C_mat = mom["C"]
        B = np.diag(eta_mu) + (C_mat * (eta[:, None] * eta[None, :]))
        B = 0.5 * (B + B.T)

        try:
            c_fac = cho_factor(B, lower=True, check_finite=True)
            d = cho_solve(c_fac, b, check_finite=True)
        except (LinAlgError, ValueError):
            status = "cholesky_failed"
            break

        slope = float(np.dot(b, d))
        if not math.isfinite(slope) or slope <= 0.0:
            if gap_unnorm <= max(tol * 100.0, 1e-12):
                status = "converged"
            else:
                status = "non_ascent_direction"
            break

        # Backtracking line search: start at t = 1 and halve t
        t_step = 1.0
        accepted = False
        mom_next: Optional[Dict[str, Any]] = None
        psi_next = psi
        z_next = z
        eta_next = eta

        while t_step >= min_step_t:
            psi_try = psi + t_step * d
            with np.errstate(over="ignore", under="ignore"):
                eta_try = np.exp(psi_try)
                z_try = z * np.exp(-t_step * d)

            if (
                np.all(np.isfinite(psi_try))
                and np.all(np.isfinite(eta_try))
                and np.all(np.isfinite(z_try))
                and np.all(eta_try > 0.0)
                and np.all(z_try > 0.0)
            ):
                mom_try = _eval_moments(eta_try, False)
                if mom_try.get("finite", False):
                    g_try = float(c * np.sum(psi_try) - float(mom_try["A"]))
                    if math.isfinite(g_try) and (g_try - g_val >= armijo_c1 * t_step * slope):
                        psi_next = psi_try
                        z_next = z_try
                        eta_next = eta_try
                        mom_next = _eval_moments(eta_next, True)
                        accepted = bool(mom_next.get("finite", False))
                        if accepted:
                            break
            t_step *= 0.5

        if not accepted or mom_next is None:
            status = "line_search_failed"
            break

        # Step 4: Accept psi^+ = psi + t d, z_i^+ = z_i e^{-t d_i}
        psi = psi_next
        z = z_next
        eta = eta_next
        mom = mom_next

    mu_final = mom["mu"]
    gap_unnorm_final = unnormalized_duality_gap(z, mu_final, c)
    gap_norm_final = gap_unnorm_final / float(lam)
    rms_res_final = rms_fixed_point_residual(z, mu_final)

    return {
        "status": status,
        "z": z,
        "log_z": np.log(z),
        "psi": psi,
        "eta": eta,
        "mu": mu_final,
        "q_weights": mom.get("q", None),
        "gap_unnormalized": gap_unnorm_final,
        "gap_normalized": gap_norm_final,
        "rms_residual": rms_res_final,
        "iterations": len(history) - 1,
        "history": history,
        "support_type": support_type,
        "elapsed_s": time.perf_counter() - t0,
    }
