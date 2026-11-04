"""Exact reference solvers and quadrature utilities (MATH_BLUEPRINT.md §7, §8)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Sequence, Tuple
import math
import numpy as np
from scipy.integrate import solve_ivp
from scipy.special import logsumexp, erf

from pro_efp.data import (
    DATA_DIR,
    get_exp1_dataset,
    get_exp2_gaussian_dataset,
    get_exp3_dataset,
    get_theoph_dataset,
    save_dataset,
    load_dataset,
)


def simpson_weights_1d(a: float, b: float, num_points: int) -> Tuple[np.ndarray, np.ndarray]:
    """Composite Simpson nodes and weights on [a, b]. Requires odd num_points >= 3."""
    if num_points < 3 or num_points % 2 == 0:
        raise ValueError(f"Simpson rule requires odd num_points >= 3, got {num_points}")
    grid = np.linspace(a, b, num_points, dtype=np.float64)
    h = (b - a) / float(num_points - 1)
    w = np.empty(num_points, dtype=np.float64)
    w[0] = h / 3.0
    w[-1] = h / 3.0
    w[1:-1:2] = 4.0 * h / 3.0
    w[2:-1:2] = 2.0 * h / 3.0
    return grid, w


def build_piecewise_simpson_1d(
    a: float,
    b: float,
    base_spacing: float,
    centers: np.ndarray,
    radii: np.ndarray,
    fine_spacings: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Build piecewise-Simpson 1-D nodes and weights on [a, b] with refined segments
    around `centers` of half-width `radii` and spacing `fine_spacings` (MATH_BLUEPRINT.md §7.1).
    Partitions [a, b] at interval endpoints so each elementary sub-interval uses the finest
    spacing among only the segments covering that sub-interval.
    """
    intervals = []
    breakpoints = [float(a), float(b)]
    for c, r, fs in zip(centers, radii, fine_spacings):
        left = max(float(a), float(c - r))
        right = min(float(b), float(c + r))
        if right > left and float(fs) < base_spacing:
            intervals.append((left, right, float(fs)))
            breakpoints.append(left)
            breakpoints.append(right)

    # Deduplicate sorted breakpoints within 1e-10
    breakpoints.sort()
    unique_bp = [breakpoints[0]]
    for bp in breakpoints[1:]:
        if bp - unique_bp[-1] > 1e-10:
            unique_bp.append(bp)
    unique_bp[-1] = float(b)

    # Determine spacing on each elementary sub-interval [u_k, u_{k+1}]
    raw_panels = []
    for pa, pb in zip(unique_bp[:-1], unique_bp[1:]):
        mid = 0.5 * (pa + pb)
        sp = float(base_spacing)
        for left, right, fs in intervals:
            if left <= mid <= right:
                sp = min(sp, fs)
        raw_panels.append([pa, pb, sp])

    # Coalesce adjacent panels that have identical target spacing
    panels = []
    for pa, pb, sp in raw_panels:
        if panels and abs(panels[-1][2] - sp) <= 1e-15:
            panels[-1][1] = pb
        else:
            panels.append([pa, pb, sp])

    nodes_list = []
    weights_list = []
    for p_idx, (pa, pb, sp) in enumerate(panels):
        n_sub = max(2, int(math.ceil((pb - pa) / sp)))
        if n_sub % 2 == 1:
            n_sub += 1
        num_pts = n_sub + 1  # odd >= 3
        g_seg, w_seg = simpson_weights_1d(pa, pb, num_pts)
        if p_idx == 0:
            nodes_list.append(g_seg)
            weights_list.append(w_seg)
        else:
            weights_list[-1][-1] += w_seg[0]
            nodes_list.append(g_seg[1:])
            weights_list.append(w_seg[1:])

    return np.concatenate(nodes_list), np.concatenate(weights_list)


def simpson_half_line_weights_1d(grid: np.ndarray) -> np.ndarray:
    """Dedicated composite Simpson weights on A = {theta <= 0} for a symmetric grid around 0.
    Requires 0.0 to be at an even index 2K so that grid[:2K+1] has an odd number of points.
    """
    num_points = grid.shape[0]
    mid = (num_points - 1) // 2
    if abs(grid[mid]) > 1e-14 or mid % 2 != 0:
        raise ValueError(
            f"Grid midpoint index {mid} (value {grid[mid]}) must be 0.0 and even for Simpson on A."
        )
    h = float(grid[1] - grid[0])
    w_A = np.zeros(num_points, dtype=np.float64)
    w_A[0] = h / 3.0
    w_A[mid] = h / 3.0
    w_A[1:mid:2] = 4.0 * h / 3.0
    w_A[2:mid:2] = 2.0 * h / 3.0
    return w_A


def _exp1_grid_precompute(
    grid: np.ndarray,
    w: np.ndarray,
    x: np.ndarray,
    s0: float,
    tau: float,
) -> Dict[str, np.ndarray]:
    """Precompute log_prior, log_Phi (G, n), and Phi (G, n) on 1-D grid."""
    s0_sq = s0 * s0
    tau_sq = tau * tau
    log_prior = -0.5 * math.log(2.0 * math.pi * tau_sq) - 0.5 * (grid * grid) / tau_sq
    diff = grid[:, None] - x[None, :]  # (G, n)
    log_Phi = -0.5 * math.log(2.0 * math.pi * s0_sq) - 0.5 * (diff * diff) / s0_sq
    Phi = np.exp(log_Phi)
    log_w = np.log(w)
    return {
        "grid": grid,
        "w": w,
        "log_w": log_w,
        "log_prior": log_prior,
        "log_Phi": log_Phi,
        "Phi": Phi,
    }


def exp1_tilt_quantities_from_log_z(
    log_z: np.ndarray,
    pre: Dict[str, np.ndarray],
    lam: float,
    compute_cov: bool = False,
) -> Dict[str, Any]:
    """Compute l_g(z), LSE = A(eta(z)), q_z(theta_g), mu(z), and optionally C(z) on the grid
    (MATH_BLUEPRINT.md §7.1).
    """
    log_Phi = pre["log_Phi"]  # (G, n)
    Phi = pre["Phi"]          # (G, n)
    w = pre["w"]              # (G,)
    log_w = pre["log_w"]      # (G,)
    log_prior = pre["log_prior"]  # (G,)
    n = log_Phi.shape[1]

    # Ratios Phi_i(theta_g) / z_i = exp(log_Phi - log_z)
    ratios = np.exp(log_Phi - log_z[None, :])  # (G, n)
    ell = log_prior + (lam / float(n)) * np.sum(ratios, axis=1)  # (G,)
    lse = float(logsumexp(log_w + ell))
    log_q = ell - lse
    q = np.exp(log_q)  # density wrt dtheta on grid
    wq = np.exp(log_w + log_q)  # quadrature node masses summing to 1

    # Compute log_mu in log space and mu in linear space
    log_mu = logsumexp(log_w[:, None] + log_q[:, None] + log_Phi, axis=0)
    mu = np.exp(log_mu)

    out: Dict[str, Any] = {
        "ell": ell,
        "A_eta": lse,
        "log_q": log_q,
        "q": q,
        "wq": wq,
        "log_mu": log_mu,
        "mu": mu,
    }
    if compute_cov:
        # C_{ik}(z) = sum_g w_g q_z(theta_g) Phi_i(theta_g) Phi_k(theta_g) - mu_i mu_k
        wPhi = wq[:, None] * Phi  # (G, n)
        second_moment = wPhi.T @ Phi  # (n, n)
        C = second_moment - np.outer(mu, mu)
        C = 0.5 * (C + C.T)
        out["C"] = C
    return out


def solve_fixed_point_1d(
    pre: Dict[str, np.ndarray],
    lam: float,
    tol: float = 1e-12,
) -> Dict[str, Any]:
    """Solve F(z) = z - mu(z) = 0 by (i) stiff BDF integration in u = log z,
    then (ii) Newton polish on F(z) with Jacobian Lambda(z) = I + lam C(z) H(z)
    in log z until ||F(z)||_inf <= tol ||z||_inf (MATH_BLUEPRINT.md §7.1).
    """
    n = pre["log_Phi"].shape[1]
    G = pre["log_Phi"].shape[0]
    # Prior predictive m_Pi as initial state u_0 = log m_Pi
    log_w_prior = pre["log_w"] + pre["log_prior"]
    log_w_prior = log_w_prior - logsumexp(log_w_prior)
    u0 = logsumexp(log_w_prior[:, None] + pre["log_Phi"], axis=0)

    if G > 20000:
        import jax
        import jax.numpy as jnp

        log_Phi_g = jnp.asarray(pre["log_Phi"])
        Phi_g = jnp.asarray(pre["Phi"])
        log_w_g = jnp.asarray(pre["log_w"])
        log_prior_g = jnp.asarray(pre["log_prior"])

        @jax.jit
        def _gpu_mu(u_j):
            ratios = jnp.exp(log_Phi_g - u_j[None, :])
            ell = log_prior_g + (lam / float(n)) * jnp.sum(ratios, axis=1)
            lse = jax.nn.logsumexp(log_w_g + ell)
            log_q = ell - lse
            log_mu = jax.nn.logsumexp(log_w_g[:, None] + log_q[:, None] + log_Phi_g, axis=0)
            return log_mu

        @jax.jit
        def _gpu_mu_cov(u_j):
            ratios = jnp.exp(log_Phi_g - u_j[None, :])
            ell = log_prior_g + (lam / float(n)) * jnp.sum(ratios, axis=1)
            lse = jax.nn.logsumexp(log_w_g + ell)
            log_q = ell - lse
            wq = jnp.exp(log_w_g + log_q)
            log_mu = jax.nn.logsumexp(log_w_g[:, None] + log_q[:, None] + log_Phi_g, axis=0)
            mu = jnp.exp(log_mu)
            wPhi = wq[:, None] * Phi_g
            C = wPhi.T @ Phi_g - jnp.outer(mu, mu)
            C = 0.5 * (C + C.T)
            return log_mu, mu, C

        def rhs(t: float, u: np.ndarray) -> np.ndarray:
            lmu = np.asarray(_gpu_mu(jnp.asarray(u)))
            return np.exp(lmu - u) - 1.0

        def jac(t: float, u: np.ndarray) -> np.ndarray:
            _, mu_j, C_j = _gpu_mu_cov(jnp.asarray(u))
            z = np.exp(u)
            mu = np.asarray(mu_j)
            C = np.asarray(C_j)
            D_mu_zk = -(lam / float(n)) * (C / z[None, :])
            return D_mu_zk / z[:, None] - np.diag(mu / z)
    else:
        def rhs(t: float, u: np.ndarray) -> np.ndarray:
            res = exp1_tilt_quantities_from_log_z(u, pre, lam, compute_cov=False)
            return np.exp(res["log_mu"] - u) - 1.0

        def jac(t: float, u: np.ndarray) -> np.ndarray:
            res = exp1_tilt_quantities_from_log_z(u, pre, lam, compute_cov=True)
            z = np.exp(u)
            mu = res["mu"]
            C = res["C"]
            D_mu_zk = -(lam / float(n)) * (C / z[None, :])
            J = D_mu_zk / z[:, None] - np.diag(mu / z)
            return J

    def stop_event(t: float, u: np.ndarray) -> float:
        r = rhs(t, u)
        return float(np.max(np.abs(r)) - 1e-6)

    stop_event.terminal = True
    stop_event.direction = -1

    sol = solve_ivp(
        rhs,
        t_span=(0.0, 500.0),
        y0=u0,
        method="BDF",
        jac=jac,
        rtol=1e-8,
        atol=1e-10,
        events=stop_event,
    )
    u = sol.y[:, -1].copy()

    if G > 20000:
        for _ in range(15):
            _, mu_j, C_j = _gpu_mu_cov(jnp.asarray(u))
            z = np.exp(u)
            mu = np.asarray(mu_j)
            C = np.asarray(C_j)
            F = z - mu
            if float(np.max(np.abs(F))) <= 1e-13 * float(np.max(np.abs(z))):
                break
            H_diag = 1.0 / (float(n) * (z * z))
            Lambda = np.eye(n, dtype=np.float64) + lam * (C * H_diag[None, :])
            dz = np.linalg.solve(Lambda, -F)
            u = u + dz / z

    # Stage (ii): Newton polish in u = log z
    # F(e^u) = e^u - mu(e^u) = 0
    # dF_i / du_k = (Lambda(z))_{ik} z_k = z_i delta_{ik} + (lam / n) C_{ik}(z) / z_k
    for _ in range(50):
        res = exp1_tilt_quantities_from_log_z(u, pre, lam, compute_cov=True)
        z = np.exp(u)
        mu = res["mu"]
        F = z - mu
        rel_err = float(np.max(np.abs(F)) / np.max(np.abs(z)))
        if rel_err <= tol:
            break
        C = res["C"]
        H_diag = 1.0 / (float(n) * (z * z))
        Lambda = np.eye(n, dtype=np.float64) + lam * (C * H_diag[None, :])
        # Solve Lambda * dz = -F, then du = dz / z with line search
        dz = np.linalg.solve(Lambda, -F)
        du = dz / z
        step = 1.0
        cur_norm = float(np.max(np.abs(F)))
        while step >= 1e-6:
            u_try = u + step * du
            res_try = exp1_tilt_quantities_from_log_z(u_try, pre, lam, compute_cov=False)
            F_try = np.exp(u_try) - res_try["mu"]
            if float(np.max(np.abs(F_try))) < cur_norm or cur_norm <= tol * float(np.max(z)):
                u = u_try
                break
            step *= 0.5
        else:
            u = u + du

    res_final = exp1_tilt_quantities_from_log_z(u, pre, lam, compute_cov=True)
    z_star = np.exp(u)
    mu_star = res_final["mu"]
    F_star = z_star - mu_star
    rel_residual = float(np.max(np.abs(F_star)) / np.max(np.abs(z_star)))
    if rel_residual > tol:
        raise RuntimeError(f"Newton polish did not reach tolerance {tol}: rel_residual={rel_residual}")

    C_star = res_final["C"]
    H_star_diag = 1.0 / (float(n) * (z_star * z_star))
    # Symmetric similarity transform H^{1/2} C H^{1/2} for exact real eigenvalues of C^* H^*
    H_sqrt = np.sqrt(H_star_diag)
    sym_CH = C_star * (H_sqrt[:, None] * H_sqrt[None, :])
    eigvals = np.linalg.eigvalsh(sym_CH)
    rho_star = float(np.max(eigvals))
    lam_rho_star = float(lam * rho_star)
    Lambda_star = np.eye(n, dtype=np.float64) + lam * (C_star * H_star_diag[None, :])

    # KL(Q_{z*} || Pi) = <eta(z*), mu(z*)> - A(eta(z*)) = lam - A(eta(z*)) at fixed point
    eta_star = (lam / float(n)) / z_star
    kl_star_pi = float(np.dot(eta_star, mu_star) - res_final["A_eta"])
    L_mu_star = float(-np.mean(res_final["log_mu"]))
    J_star = float(lam * L_mu_star + kl_star_pi)

    return {
        "u_star": u,
        "z_star": z_star,
        "log_z_star": u,
        "mu_star": mu_star,
        "log_mu_star": res_final["log_mu"],
        "q_star": res_final["q"],
        "log_q_star": res_final["log_q"],
        "wq_star": res_final["wq"],
        "A_eta_star": float(res_final["A_eta"]),
        "C_star": C_star,
        "Lambda_star": Lambda_star,
        "rho_star": rho_star,
        "lam_rho_star": lam_rho_star,
        "kl_star_pi": kl_star_pi,
        "J_star": J_star,
        "rel_residual": rel_residual,
    }


def exp1_gauss_hermite_nodes(
    p0_weights: np.ndarray,
    p0_means: np.ndarray,
    p0_stds: np.ndarray,
    n_gh: int = 100,
) -> Tuple[np.ndarray, np.ndarray]:
    """Build Gauss-Hermite nodes and weights for E_{x ~ P_0}[f(x)] (MATH_BLUEPRINT.md §8)."""
    gh_x, gh_w = np.polynomial.hermite.hermgauss(n_gh)
    gh_w_norm = gh_w / math.sqrt(math.pi)
    all_nodes = []
    all_weights = []
    for w_c, m_c, s_c in zip(p0_weights, p0_means, p0_stds):
        nodes_c = m_c + math.sqrt(2.0) * s_c * gh_x
        weights_c = w_c * gh_w_norm
        all_nodes.append(nodes_c)
        all_weights.append(weights_c)
    return np.concatenate(all_nodes), np.concatenate(all_weights)


def exp1_nll_tilt_quadrature(
    log_q_grid: np.ndarray,
    grid: np.ndarray,
    log_w_grid: np.ndarray,
    s0: float,
    gh_nodes: np.ndarray,
    gh_weights: np.ndarray,
) -> float:
    """Exact held-out NLL = E_{x ~ P_0}[-log p_hat(x)] for a tilt on the 1-D grid."""
    s0_sq = s0 * s0
    log_wq = log_w_grid + log_q_grid  # (G,)
    log_wq = log_wq - logsumexp(log_wq)
    diff = gh_nodes[:, None] - grid[None, :]  # (M_gh, G)
    log_phi_x = -0.5 * math.log(2.0 * math.pi * s0_sq) - 0.5 * (diff * diff) / s0_sq
    log_p_hat = logsumexp(log_wq[None, :] + log_phi_x, axis=1)
    return float(-np.sum(gh_weights * log_p_hat))


def exp1_barrier_height(grid: np.ndarray, log_q: np.ndarray) -> Dict[str, float]:
    """Compute log-density barrier height of Q* between modes on [-2.5, 2.5]."""
    left_mask = (grid >= -3.0) & (grid < -0.2)
    right_mask = (grid > 0.2) & (grid <= 3.0)
    mid_mask = (grid >= -1.5) & (grid <= 1.5)
    left_peak = float(np.max(log_q[left_mask]))
    right_peak = float(np.max(log_q[right_mask]))
    theta_left = float(grid[left_mask][np.argmax(log_q[left_mask])])
    theta_right = float(grid[right_mask][np.argmax(log_q[right_mask])])
    between_mask = (grid >= theta_left) & (grid <= theta_right)
    valley_min = float(np.min(log_q[between_mask]))
    barrier_min_peak = min(left_peak, right_peak) - valley_min
    barrier_max_peak = max(left_peak, right_peak) - valley_min
    return {
        "left_peak_log_q": left_peak,
        "right_peak_log_q": right_peak,
        "valley_min_log_q": valley_min,
        "barrier_from_minor_peak": float(barrier_min_peak),
        "barrier_from_major_peak": float(barrier_max_peak),
    }


def compute_exp1_q_n1(
    x: np.ndarray,
    s0: float,
    tau: float,
    lam: float,
    grid: np.ndarray,
    w_grid: np.ndarray,
    w_A: np.ndarray,
    gh_nodes: np.ndarray,
    gh_weights: np.ndarray,
) -> Dict[str, Any]:
    """Analytic tempered posterior q_{n,1}(theta) = N(m_1, v_1) (MATH_BLUEPRINT.md §7.2)."""
    s0_sq = s0 * s0
    tau_sq = tau * tau
    v1 = 1.0 / ((1.0 / tau_sq) + (lam / s0_sq))
    x_bar = float(np.mean(x))
    m1 = v1 * (lam * x_bar / s0_sq)

    # Exact feature mean E_{q_{n,1}}[Phi_i] = N(x_i; m1, s0^2 + v1)
    pred_var = s0_sq + v1
    log_z_qn1 = -0.5 * math.log(2.0 * math.pi * pred_var) - 0.5 * ((x - m1) ** 2) / pred_var
    z_qn1 = np.exp(log_z_qn1)

    # Exact mode weight on A = {theta < 0}
    w_A_qn1 = 0.5 * (1.0 + erf((0.0 - m1) / math.sqrt(2.0 * v1)))

    # Held-out NLL under P_0: p_{q_{n,1}}(x_new) = N(x_new; m1, s0^2 + v1)
    log_p_gh = -0.5 * math.log(2.0 * math.pi * pred_var) - 0.5 * ((gh_nodes - m1) ** 2) / pred_var
    nll_qn1 = float(-np.sum(gh_weights * log_p_gh))

    # Density on grid
    log_q_qn1 = -0.5 * math.log(2.0 * math.pi * v1) - 0.5 * ((grid - m1) ** 2) / v1
    q_qn1 = np.exp(log_q_qn1)

    return {
        "m1": float(m1),
        "v1": float(v1),
        "z_qn1": z_qn1,
        "log_z_qn1": log_z_qn1,
        "w_A_qn1": float(w_A_qn1),
        "nll_qn1": float(nll_qn1),
        "q_qn1_grid": q_qn1,
        "log_q_qn1_grid": log_q_qn1,
    }


def compute_exp1_q_n2_marginal(
    x: np.ndarray,
    s0: float,
    tau: float,
    lam: float,
    a: float = -15.0,
    b: float = 15.0,
    num_points: int = 1201,
) -> Dict[str, Any]:
    """Exact one-particle marginal bar_q_{n,2}(theta) of q_{n,2} by 2-D Simpson quadrature
    (MATH_BLUEPRINT.md §7.3).
    """
    grid, w = simpson_weights_1d(a, b, num_points)
    w_A = simpson_half_line_weights_1d(grid)
    pre = _exp1_grid_precompute(grid, w, x, s0, tau)
    log_Phi = pre["log_Phi"]  # (M, n)
    log_prior = pre["log_prior"]  # (M,)
    log_w = pre["log_w"]  # (M,)
    n = x.shape[0]
    alpha = 2.0 * lam / float(n)  # 2 * 8 / 64 = 0.25

    # Compute 2-D integral row-by-row in chunks to keep memory small and fast
    M = num_points
    log_marginal_unnorm = np.empty(M, dtype=np.float64)
    chunk_size = 60
    log_2 = math.log(2.0)

    for start in range(0, M, chunk_size):
        end = min(start + chunk_size, M)
        # log((Phi(theta_1) + Phi(theta_2)) / 2) for theta_1 in [start:end], theta_2 in [0:M]
        # shape: (chunk, M, n)
        lp1 = log_Phi[start:end, None, :]
        lp2 = log_Phi[None, :, :]
        log_avg_phi = np.logaddexp(lp1, lp2) - log_2  # (chunk, M, n)
        interaction = alpha * np.sum(log_avg_phi, axis=2)  # (chunk, M)
        log_joint_chunk = (
            log_prior[start:end, None]
            + log_prior[None, :]
            + interaction
        )
        # Integrate over theta_2 with Simpson weights w
        log_marginal_unnorm[start:end] = logsumexp(
            log_joint_chunk + log_w[None, :], axis=1
        )

    log_Z = float(logsumexp(log_marginal_unnorm + log_w))
    log_bar_q = log_marginal_unnorm - log_Z
    bar_q = np.exp(log_bar_q)
    w_A_qn2 = float(np.sum(w_A * bar_q))
    log_z_qn2 = logsumexp((log_w + log_bar_q)[:, None] + log_Phi, axis=0)
    z_qn2 = np.exp(log_z_qn2)

    return {
        "grid_qn2": grid,
        "w_qn2": w,
        "w_A_weights_qn2": w_A,
        "bar_q_n2": bar_q,
        "log_bar_q_n2": log_bar_q,
        "w_A_qn2": w_A_qn2,
        "z_qn2": z_qn2,
        "log_z_qn2": log_z_qn2,
    }


def build_or_load_exp1_reference(
    target: str,
    seed: int = 0,
    data_dir: Path = DATA_DIR,
    verify_refinement: bool = True,
) -> Dict[str, Any]:
    """Solve or load the Experiment 1 reference solution for (target, seed) (MATH_BLUEPRINT.md §7.1)."""
    ref_path = data_dir / f"ref_exp1_{target}_seed{seed}.npz"
    if ref_path.exists():
        return load_dataset(ref_path)

    ds = get_exp1_dataset(target=target, seed=seed, data_dir=data_dir)
    x = ds["x"]
    s0 = float(ds["s0"])
    tau = float(ds["tau"])
    lam = float(ds["lam"])
    p0_weights = ds["p0_weights"]
    p0_means = ds["p0_means"]
    p0_stds = ds["p0_stds"]

    # Primary grid: [-15, 15], 6001 points
    grid, w = simpson_weights_1d(-15.0, 15.0, 6001)
    w_A = simpson_half_line_weights_1d(grid)
    pre = _exp1_grid_precompute(grid, w, x, s0, tau)
    sol = solve_fixed_point_1d(pre, lam, tol=1e-12)

    w_star_A = float(np.sum(w_A * sol["q_star"]))

    # Gauss-Hermite nodes for held-out NLL (100 nodes per component, verified at 200)
    gh_nodes_100, gh_weights_100 = exp1_gauss_hermite_nodes(p0_weights, p0_means, p0_stds, n_gh=100)
    gh_nodes_200, gh_weights_200 = exp1_gauss_hermite_nodes(p0_weights, p0_means, p0_stds, n_gh=200)
    nll_star = exp1_nll_tilt_quadrature(
        sol["log_q_star"], grid, pre["log_w"], s0, gh_nodes_100, gh_weights_100
    )
    nll_star_200 = exp1_nll_tilt_quadrature(
        sol["log_q_star"], grid, pre["log_w"], s0, gh_nodes_200, gh_weights_200
    )
    nll_gh_diff = abs(nll_star - nll_star_200)

    barrier = exp1_barrier_height(grid, sol["log_q_star"])

    # Grid-doubling (12001 points on [-15, 15]) and domain-widening ([-22.5, 22.5], 9001 points)
    rel_diff_z_double = 0.0
    abs_diff_wA_double = 0.0
    rel_diff_z_wide = 0.0
    abs_diff_wA_wide = 0.0

    if verify_refinement:
        grid_d, w_d = simpson_weights_1d(-15.0, 15.0, 12001)
        w_A_d = simpson_half_line_weights_1d(grid_d)
        pre_d = _exp1_grid_precompute(grid_d, w_d, x, s0, tau)
        sol_d = solve_fixed_point_1d(pre_d, lam, tol=1e-12)
        w_star_A_d = float(np.sum(w_A_d * sol_d["q_star"]))
        rel_diff_z_double = float(
            np.max(np.abs(sol["z_star"] - sol_d["z_star"])) / np.max(np.abs(sol["z_star"]))
        )
        abs_diff_wA_double = abs(w_star_A - w_star_A_d)

        grid_w, w_w = simpson_weights_1d(-22.5, 22.5, 9001)
        w_A_w = simpson_half_line_weights_1d(grid_w)
        pre_w = _exp1_grid_precompute(grid_w, w_w, x, s0, tau)
        sol_w = solve_fixed_point_1d(pre_w, lam, tol=1e-12)
        w_star_A_w = float(np.sum(w_A_w * sol_w["q_star"]))
        rel_diff_z_wide = float(
            np.max(np.abs(sol["z_star"] - sol_w["z_star"])) / np.max(np.abs(sol["z_star"]))
        )
        abs_diff_wA_wide = abs(w_star_A - w_star_A_w)

    # Analytic q_{n,1}
    qn1 = compute_exp1_q_n1(
        x, s0, tau, lam, grid, w, w_A, gh_nodes_100, gh_weights_100
    )

    # 2-D quadrature for bar_q_{n,2} (1201^2)
    qn2 = compute_exp1_q_n2_marginal(x, s0, tau, lam, a=-15.0, b=15.0, num_points=1201)
    abs_diff_wA_qn2_double = 0.0
    rel_diff_z_qn2_double = 0.0
    if verify_refinement and seed == 0:
        # Check stability against 1601^2
        qn2_fine = compute_exp1_q_n2_marginal(x, s0, tau, lam, a=-15.0, b=15.0, num_points=1601)
        abs_diff_wA_qn2_double = abs(qn2["w_A_qn2"] - qn2_fine["w_A_qn2"])
        rel_diff_z_qn2_double = float(
            np.max(np.abs(qn2["z_qn2"] - qn2_fine["z_qn2"])) / np.max(np.abs(qn2["z_qn2"]))
        )

    # Refined CDF of Q* on 20x refined grid (120,001 points on [-15, 15]) for W1 and KS (MATH_BLUEPRINT.md §8)
    cdf_grid, cdf_star = build_1d_cdf_spline_refined(grid, sol["q_star"], refinement=20)

    payload = {
        "experiment": "exp1",
        "target": target,
        "seed": np.int64(seed),
        "grid": grid,
        "w": w,
        "w_A": w_A,
        "z_star": sol["z_star"],
        "log_z_star": sol["log_z_star"],
        "mu_star": sol["mu_star"],
        "log_mu_star": sol["log_mu_star"],
        "q_star": sol["q_star"],
        "log_q_star": sol["log_q_star"],
        "A_eta_star": np.float64(sol["A_eta_star"]),
        "w_star_A": np.float64(w_star_A),
        "C_star": sol["C_star"],
        "Lambda_star": sol["Lambda_star"],
        "rho_star": np.float64(sol["rho_star"]),
        "lam_rho_star": np.float64(sol["lam_rho_star"]),
        "kl_star_pi": np.float64(sol["kl_star_pi"]),
        "J_star": np.float64(sol["J_star"]),
        "nll_star": np.float64(nll_star),
        "nll_gh_diff": np.float64(nll_gh_diff),
        "rel_residual": np.float64(sol["rel_residual"]),
        "rel_diff_z_double": np.float64(rel_diff_z_double),
        "abs_diff_wA_double": np.float64(abs_diff_wA_double),
        "rel_diff_z_wide": np.float64(rel_diff_z_wide),
        "abs_diff_wA_wide": np.float64(abs_diff_wA_wide),
        "barrier_from_minor_peak": np.float64(barrier["barrier_from_minor_peak"]),
        "barrier_from_major_peak": np.float64(barrier["barrier_from_major_peak"]),
        "m1_qn1": np.float64(qn1["m1"]),
        "v1_qn1": np.float64(qn1["v1"]),
        "z_qn1": qn1["z_qn1"],
        "log_z_qn1": qn1["log_z_qn1"],
        "w_A_qn1": np.float64(qn1["w_A_qn1"]),
        "nll_qn1": np.float64(qn1["nll_qn1"]),
        "q_qn1_grid": qn1["q_qn1_grid"],
        "log_q_qn1_grid": qn1["log_q_qn1_grid"],
        "grid_qn2": qn2["grid_qn2"],
        "w_qn2": qn2["w_qn2"],
        "w_A_weights_qn2": qn2["w_A_weights_qn2"],
        "bar_q_n2": qn2["bar_q_n2"],
        "log_bar_q_n2": qn2["log_bar_q_n2"],
        "w_A_qn2": np.float64(qn2["w_A_qn2"]),
        "z_qn2": qn2["z_qn2"],
        "log_z_qn2": qn2["log_z_qn2"],
        "abs_diff_wA_qn2_double": np.float64(abs_diff_wA_qn2_double),
        "rel_diff_z_qn2_double": np.float64(rel_diff_z_qn2_double),
        "gh_nodes": gh_nodes_100,
        "gh_weights": gh_weights_100,
        "cdf_grid": cdf_grid,
        "cdf_star": cdf_star,
    }
    return save_dataset(ref_path, payload)


def build_1d_cdf_spline_refined(
    grid: np.ndarray,
    density: np.ndarray,
    refinement: int = 20,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute cumulative distribution function by cubic-spline refinement (20x) and
    cumulative Simpson integration (MATH_BLUEPRINT.md §8).
    """
    from scipy.interpolate import CubicSpline

    N_base = grid.shape[0]
    N_fine = (N_base - 1) * refinement + 1
    fine_grid = np.linspace(grid[0], grid[-1], N_fine, dtype=np.float64)
    cs = CubicSpline(grid, density, bc_type="natural")
    fine_density = np.maximum(cs(fine_grid), 0.0)
    h = float(fine_grid[1] - fine_grid[0])

    # Cumulative Simpson on fine_grid:
    # For even indices 2k, Simpson integral on [x_{2k-2}, x_{2k}] is (h/3)(f_{2k-2} + 4 f_{2k-1} + f_{2k})
    # For odd indices 2k-1, use cubic / Simpson half-step (h/12)(5 f_{2k-2} + 8 f_{2k-1} - f_{2k})
    cdf = np.zeros(N_fine, dtype=np.float64)
    f0 = fine_density[0:-2:2]
    f1 = fine_density[1:-1:2]
    f2 = fine_density[2::2]
    panel_simpson = (h / 3.0) * (f0 + 4.0 * f1 + f2)
    even_cdf = np.cumsum(panel_simpson)
    cdf[2::2] = even_cdf
    half_step = (h / 12.0) * (5.0 * f0 + 8.0 * f1 - f2)
    cdf[1:-1:2] = cdf[0:-2:2] + half_step
    if cdf[-1] > 0.0:
        cdf = np.clip(cdf / cdf[-1], 0.0, 1.0)
    return fine_grid, cdf


# ---------------------------------------------------------------------------
# Experiment 3: 2-D adaptive reference solver and quadrature utilities (§7.1, §8)
# ---------------------------------------------------------------------------

def _exp3_grid_precompute(
    y: np.ndarray,
    b_v: float,
    tau_nu: float = 2.0,
    a_v: float = 3.0,
    nu_lim: float = 14.0,
    s_min: float = math.log(1e-7),
    s_max: float = math.log(1e2),
    num_s: int = 181,
    base_sp: float = 0.1,
    ref_factor: float = 12.0,
) -> Dict[str, Any]:
    """Build 2-D adaptive piecewise-Simpson quadrature grid on (nu, s) for Experiment 3
    (MATH_BLUEPRINT.md §7.1).
    Splits [-nu_lim, 0] and [0, nu_lim] so A = {nu <= 0} has its own exact composite Simpson rule.
    """
    from scipy.special import gammaln

    s_grid, w_s = simpson_weights_1d(s_min, s_max, num_s)
    nu_list = []
    s_list = []
    w_list = []
    w_nu_list = []
    wA_list = []
    row_idx_list = []
    row_slices = []
    offset = 0

    for r_i, (s_val, ws_val) in enumerate(zip(s_grid, w_s)):
        sig = math.exp(0.5 * float(s_val))
        radii = np.full_like(y, 12.0 * sig)
        spacings = np.full_like(y, sig / ref_factor)
        g_l, w_l = build_piecewise_simpson_1d(-nu_lim, 0.0, base_sp, y, radii, spacings)
        g_r, w_r = build_piecewise_simpson_1d(0.0, nu_lim, base_sp, y, radii, spacings)
        g_row = np.concatenate([g_l, g_r[1:]])
        w_row = np.concatenate([w_l[:-1], [w_l[-1] + w_r[0]], w_r[1:]])
        wA_row = np.concatenate([w_l, np.zeros(len(g_r) - 1, dtype=np.float64)])
        m_row = len(g_row)

        nu_list.append(g_row)
        s_list.append(np.full(m_row, s_val, dtype=np.float64))
        w_list.append(ws_val * w_row)
        w_nu_list.append(w_row)
        wA_list.append(ws_val * wA_row)
        row_idx_list.append(np.full(m_row, r_i, dtype=np.int64))
        row_slices.append((offset, offset + m_row))
        offset += m_row

    nu_all = np.concatenate(nu_list)
    s_all = np.concatenate(s_list)
    w_all = np.concatenate(w_list)
    w_nu_all = np.concatenate(w_nu_list)
    wA_all = np.concatenate(wA_list)
    row_idx = np.concatenate(row_idx_list)
    v_all = np.exp(s_all)

    log_prior = (
        -0.5 * math.log(2.0 * math.pi * (tau_nu ** 2))
        - 0.5 * (nu_all ** 2) / (tau_nu ** 2)
        + a_v * math.log(b_v)
        - float(gammaln(a_v))
        - a_v * s_all
        - b_v / v_all
    )
    diff = y[None, :] - nu_all[:, None]
    log_Phi = (
        -0.5 * math.log(2.0 * math.pi)
        - 0.5 * s_all[:, None]
        - 0.5 * (diff ** 2) / v_all[:, None]
    )
    Phi = np.exp(log_Phi)

    return {
        "nu": nu_all,
        "s": s_all,
        "v": v_all,
        "s_grid": s_grid,
        "w_s": w_s,
        "w": w_all,
        "log_w": np.log(w_all),
        "w_nu": w_nu_all,
        "w_A": wA_all,
        "row_idx": row_idx,
        "row_slices": np.asarray(row_slices, dtype=np.int64),
        "log_prior": log_prior,
        "log_Phi": log_Phi,
        "Phi": Phi,
    }


def exp3_composite_gl_nodes(
    y: np.ndarray,
    p0_weights: np.ndarray,
    p0_means: np.ndarray,
    p0_stds: np.ndarray,
    n_gl: int = 16,
) -> Tuple[np.ndarray, np.ndarray]:
    """Composite Gauss-Legendre rule in x with panel edges at the observations y_i
    and panels of width proportional to sqrt(v) around them (MATH_BLUEPRINT.md §8).
    Returns (nodes, weights) where weights include P_0(x) dx so sum(weights) == 1.
    """
    from numpy.polynomial.legendre import leggauss

    edges = [-5.0, 5.0]
    for m, s in zip(p0_means, p0_stds):
        for mult in (0.5, 1.0, 2.0, 4.0, 8.0):
            edges.extend([float(m - mult * s), float(m + mult * s)])
    for yi in y:
        edges.append(float(yi))
        for w in (5e-4, 2e-3, 1e-2, 5e-2, 0.2):
            edges.extend([float(yi - w), float(yi + w)])

    edges = sorted(e for e in edges if -5.0 <= e <= 5.0)
    unique_edges = [edges[0]]
    for e in edges[1:]:
        if e - unique_edges[-1] > 1e-8:
            unique_edges.append(e)

    xi_ref, wi_ref = leggauss(n_gl)
    nodes_list = []
    weights_list = []
    for a, b in zip(unique_edges[:-1], unique_edges[1:]):
        mid = 0.5 * (a + b)
        half = 0.5 * (b - a)
        x_pan = mid + half * xi_ref
        w_pan = half * wi_ref
        p0_val = np.zeros_like(x_pan)
        for pw, pm, ps in zip(p0_weights, p0_means, p0_stds):
            p0_val += pw * np.exp(-0.5 * ((x_pan - pm) / ps) ** 2) / (math.sqrt(2.0 * math.pi) * ps)
        nodes_list.append(x_pan)
        weights_list.append(w_pan * p0_val)

    return np.concatenate(nodes_list), np.concatenate(weights_list)


def exp3_nll_tilt_quadrature(
    log_q: np.ndarray,
    nu_all: np.ndarray,
    s_all: np.ndarray,
    log_w: np.ndarray,
    gl_nodes: np.ndarray,
    gl_weights: np.ndarray,
) -> float:
    """Compute held-out NLL E_{x ~ P_0}[-log p_hat(x)] for a 2-D tilt Q_z on GPU/CPU
    via composite Gauss-Legendre rule (MATH_BLUEPRINT.md §8).
    """
    import jax
    import jax.numpy as jnp

    log_wq = jnp.asarray(log_w + log_q, dtype=jnp.float64)
    nu_g = jnp.asarray(nu_all, dtype=jnp.float64)
    s_g = jnp.asarray(s_all, dtype=jnp.float64)
    inv_v_g = jnp.exp(-s_g)
    x_g = jnp.asarray(gl_nodes, dtype=jnp.float64)

    @jax.jit
    def _eval_log_p_x(x_chunk):
        # x_chunk: (C,), nu_g: (G,) -> (C, G)
        diff = x_chunk[:, None] - nu_g[None, :]
        log_phi_x = -0.5 * math.log(2.0 * math.pi) - 0.5 * s_g[None, :] - 0.5 * (diff ** 2) * inv_v_g[None, :]
        return jax.nn.logsumexp(log_wq[None, :] + log_phi_x, axis=1)

    chunk_size = 256
    M_x = len(gl_nodes)
    log_p_list = []
    for start in range(0, M_x, chunk_size):
        end = min(start + chunk_size, M_x)
        # Pad chunk to fixed size for single JIT compile if needed, or slice
        chunk = x_g[start:end]
        if len(chunk) < chunk_size:
            pad = jnp.zeros(chunk_size - len(chunk), dtype=jnp.float64)
            out_c = np.asarray(_eval_log_p_x(jnp.concatenate([chunk, pad])))[: len(chunk)]
        else:
            out_c = np.asarray(_eval_log_p_x(chunk))
        log_p_list.append(out_c)

    log_p_x = np.concatenate(log_p_list)
    return float(-np.sum(gl_weights * log_p_x))


def _row_cum_simpson(nu_row: np.ndarray, f_row: np.ndarray) -> np.ndarray:
    """Cumulative Simpson integral along a 1-D piecewise-Simpson row of odd length."""
    M = len(nu_row)
    h = nu_row[1:-1:2] - nu_row[0:-2:2]
    f0 = f_row[0:-2:2]
    f1 = f_row[1:-1:2]
    f2 = f_row[2::2]
    panel = (h / 3.0) * (f0 + 4.0 * f1 + f2)
    out = np.zeros(M, dtype=np.float64)
    out[2::2] = np.cumsum(panel)
    out[1:-1:2] = out[0:-2:2] + (h / 12.0) * (5.0 * f0 + 8.0 * f1 - f2)
    return out


def exp3_marginal_cdfs_from_q(
    q_all: np.ndarray,
    pre: Dict[str, Any],
    nu_cdf_grid: np.ndarray,
    refinement_s: int = 20,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute marginal CDF of nu on `nu_cdf_grid` (by row-wise cumulative Simpson + s-Simpson)
    and marginal CDF of s on 20x spline-refined `s_grid` (MATH_BLUEPRINT.md §8).
    Returns (cdf_nu, s_cdf_grid, cdf_s).
    """
    nu_all = pre["nu"]
    w_nu = pre["w_nu"]
    w_s = pre["w_s"]
    s_grid = pre["s_grid"]
    row_slices = pre["row_slices"]
    num_s = len(s_grid)

    q_s_marginal = np.empty(num_s, dtype=np.float64)
    cdf_nu = np.zeros_like(nu_cdf_grid)

    for r_i in range(num_s):
        start, end = row_slices[r_i]
        nu_row = nu_all[start:end]
        q_row = q_all[start:end]
        w_nu_row = w_nu[start:end]
        q_s_marginal[r_i] = float(np.sum(w_nu_row * q_row))
        cs_row = _row_cum_simpson(nu_row, q_row)
        cdf_nu += w_s[r_i] * np.interp(nu_cdf_grid, nu_row, cs_row)

    if cdf_nu[-1] > 0.0:
        cdf_nu = np.clip(cdf_nu / cdf_nu[-1], 0.0, 1.0)

    s_cdf_grid, cdf_s = build_1d_cdf_spline_refined(s_grid, q_s_marginal, refinement=refinement_s)
    return cdf_nu, s_cdf_grid, cdf_s


def build_or_load_exp3_reference(
    b_v: float = 0.04,
    seed: int = 0,
    data_dir: Path = DATA_DIR,
    verify_refinement: bool = True,
) -> Dict[str, Any]:
    """Solve or load the Experiment 3 2-D reference solution for (b_v, seed) (MATH_BLUEPRINT.md §7.1)."""
    bv_str = f"{b_v:.4f}".rstrip("0").rstrip(".")
    ref_path = data_dir / f"ref_exp3_bv{bv_str}_seed{seed}.npz"
    if ref_path.exists():
        return load_dataset(ref_path)

    ds = get_exp3_dataset(seed=seed, data_dir=data_dir)
    y = ds["y"]
    lam = float(ds["lam"])
    tau_nu = float(ds["tau_nu"])
    a_v = float(ds["a_v"])
    p0_weights = ds["p0_weights"]
    p0_means = ds["p0_means"]
    p0_stds = ds["p0_stds"]

    pre = _exp3_grid_precompute(y, b_v, tau_nu=tau_nu, a_v=a_v)
    sol = solve_fixed_point_1d(pre, lam, tol=1e-12)

    w_star_A = float(np.sum(pre["w_A"] * sol["q_star"]))
    needle_mass_star = 1.0 - w_star_A
    floor_mask = pre["row_idx"] == 0
    floor_mass_star = float(np.sum(pre["w"][floor_mask] * sol["q_star"][floor_mask]))

    gl_nodes_16, gl_weights_16 = exp3_composite_gl_nodes(y, p0_weights, p0_means, p0_stds, n_gl=16)
    gl_nodes_32, gl_weights_32 = exp3_composite_gl_nodes(y, p0_weights, p0_means, p0_stds, n_gl=32)
    nll_star = exp3_nll_tilt_quadrature(
        sol["log_q_star"], pre["nu"], pre["s"], pre["log_w"], gl_nodes_16, gl_weights_16
    )
    nll_star_32 = exp3_nll_tilt_quadrature(
        sol["log_q_star"], pre["nu"], pre["s"], pre["log_w"], gl_nodes_32, gl_weights_32
    )
    nll_gl_diff = abs(nll_star - nll_star_32)

    # Multi-scale shared 1-D grid for nu marginal CDF evaluation
    radii_cdf = np.concatenate([np.full_like(y, 0.5), np.full_like(y, 0.05), np.full_like(y, 0.005)])
    centers_cdf = np.concatenate([y, y, y])
    spacings_cdf = np.concatenate([np.full_like(y, 2e-3), np.full_like(y, 2e-4), np.full_like(y, 2e-5)])
    nu_cdf_grid, nu_cdf_weights = build_piecewise_simpson_1d(
        -14.0, 14.0, 0.005, centers_cdf, radii_cdf, spacings_cdf
    )
    cdf_nu_star, s_cdf_grid, cdf_s_star = exp3_marginal_cdfs_from_q(
        sol["q_star"], pre, nu_cdf_grid, refinement_s=20
    )

    rel_diff_z_double = 0.0
    abs_diff_wA_double = 0.0
    rel_diff_z_wide = 0.0
    abs_diff_wA_wide = 0.0

    if verify_refinement:
        # Grid doubling in both s and nu
        pre_d = _exp3_grid_precompute(
            y, b_v, tau_nu=tau_nu, a_v=a_v, num_s=361, base_sp=0.05, ref_factor=24.0
        )
        sol_d = solve_fixed_point_1d(pre_d, lam, tol=1e-12)
        w_star_A_d = float(np.sum(pre_d["w_A"] * sol_d["q_star"]))
        rel_diff_z_double = float(
            np.max(np.abs(sol["z_star"] - sol_d["z_star"])) / np.max(np.abs(sol["z_star"]))
        )
        abs_diff_wA_double = abs(w_star_A - w_star_A_d)

        # Domain widening by 50% in nu and s
        pre_w = _exp3_grid_precompute(
            y,
            b_v,
            tau_nu=tau_nu,
            a_v=a_v,
            nu_lim=21.0,
            s_min=math.log(1e-10),
            s_max=math.log(1e3),
            num_s=271,
        )
        sol_w = solve_fixed_point_1d(pre_w, lam, tol=1e-12)
        w_star_A_w = float(np.sum(pre_w["w_A"] * sol_w["q_star"]))
        rel_diff_z_wide = float(
            np.max(np.abs(sol["z_star"] - sol_w["z_star"])) / np.max(np.abs(sol["z_star"]))
        )
        abs_diff_wA_wide = abs(w_star_A - w_star_A_w)

    payload = {
        "experiment": "exp3",
        "b_v": np.float64(b_v),
        "seed": np.int64(seed),
        "z_star": sol["z_star"],
        "log_z_star": sol["log_z_star"],
        "mu_star": sol["mu_star"],
        "log_mu_star": sol["log_mu_star"],
        "q_star": sol["q_star"],
        "log_q_star": sol["log_q_star"],
        "A_eta_star": np.float64(sol["A_eta_star"]),
        "w_star_A": np.float64(w_star_A),
        "needle_mass_star": np.float64(needle_mass_star),
        "floor_mass_star": np.float64(floor_mass_star),
        "C_star": sol["C_star"],
        "Lambda_star": sol["Lambda_star"],
        "rho_star": np.float64(sol["rho_star"]),
        "lam_rho_star": np.float64(sol["lam_rho_star"]),
        "kl_star_pi": np.float64(sol["kl_star_pi"]),
        "J_star": np.float64(sol["J_star"]),
        "nll_star": np.float64(nll_star),
        "nll_gl_diff": np.float64(nll_gl_diff),
        "rel_residual": np.float64(sol["rel_residual"]),
        "rel_diff_z_double": np.float64(rel_diff_z_double),
        "abs_diff_wA_double": np.float64(abs_diff_wA_double),
        "rel_diff_z_wide": np.float64(rel_diff_z_wide),
        "abs_diff_wA_wide": np.float64(abs_diff_wA_wide),
        "gl_nodes": gl_nodes_16,
        "gl_weights": gl_weights_16,
        "nu_cdf_grid": nu_cdf_grid,
        "nu_cdf_weights": nu_cdf_weights,
        "cdf_nu_star": cdf_nu_star,
        "s_cdf_grid": s_cdf_grid,
        "cdf_s_star": cdf_s_star,
    }
    return save_dataset(ref_path, payload)


# ---------------------------------------------------------------------------
# Experiment 2 (d = 2): 2-D rotated Simpson reference solver & quadrature (§7.1, §8)
# ---------------------------------------------------------------------------

def exp2_d2_rotation_matrix() -> np.ndarray:
    """Return 2x2 orthonormal rotation matrix R = [v_2, w_2] so theta = R @ u
    and u = R.T @ theta = (v_2^T theta, w_2^T theta) (MATH_BLUEPRINT.md §7.1).
    Mode region A = {v_2^T theta < 0} is {u_1 < 0}.
    """
    return np.array([[1.0, -1.0], [1.0, 1.0]], dtype=np.float64) / math.sqrt(2.0)


def _exp2_d2_make_grid_moments_fn(
    X_rot: np.ndarray,
    y: np.ndarray,
    sigma: float,
    tau: float,
    lam: float,
    a: float = -21.0,
    b: float = 21.0,
    num_pts: int = 2101,
    chunk_rows: int = 301,
):
    """Build a JIT-compiled moments/jacobian/marginals evaluator on the 2-D rotated
    Simpson grid [a, b]^2 with `num_pts` points per axis, scanning over padded row chunks
    of `u_1` of height `chunk_rows` to keep GPU memory bounded.
    """
    import jax
    import jax.numpy as jnp

    u_grid_np, w1_np = simpson_weights_1d(a, b, num_pts)
    w1_A_np = simpson_half_line_weights_1d(u_grid_np)

    n_chunks = int(math.ceil(num_pts / float(chunk_rows)))
    pad_len = n_chunks * chunk_rows - num_pts
    u1_pad = np.pad(u_grid_np, (0, pad_len), mode="constant", constant_values=0.0)
    w1_pad = np.pad(w1_np, (0, pad_len), mode="constant", constant_values=0.0)
    w1A_pad = np.pad(w1_A_np, (0, pad_len), mode="constant", constant_values=0.0)
    with np.errstate(divide="ignore"):
        log_w1_pad = np.where(w1_pad > 0.0, np.log(w1_pad), -np.inf)
        log_w2_np = np.log(w1_np)

    u1_chunks = jnp.asarray(u1_pad.reshape(n_chunks, chunk_rows), dtype=jnp.float64)
    w1_chunks = jnp.asarray(w1_pad.reshape(n_chunks, chunk_rows), dtype=jnp.float64)
    w1A_chunks = jnp.asarray(w1A_pad.reshape(n_chunks, chunk_rows), dtype=jnp.float64)
    log_w1_chunks = jnp.asarray(log_w1_pad.reshape(n_chunks, chunk_rows), dtype=jnp.float64)

    u2_j = jnp.asarray(u_grid_np, dtype=jnp.float64)
    w2_j = jnp.asarray(w1_np, dtype=jnp.float64)
    log_w2_j = jnp.asarray(log_w2_np, dtype=jnp.float64)

    Xr = jnp.asarray(X_rot, dtype=jnp.float64)
    yj = jnp.asarray(y, dtype=jnp.float64)
    n = y.shape[0]
    sig2 = float(sigma * sigma)
    tau2 = float(tau * tau)
    c_phi = -0.5 * math.log(2.0 * math.pi * sig2)
    c_pri = -math.log(2.0 * math.pi * tau2)

    def _chunk_ell_and_phi(u1_c, log_z):
        eta = (lam / float(n)) * jnp.exp(-log_z)
        pred = u1_c[:, None, None] * Xr[None, :, 0] + u2_j[None, :, None] * Xr[None, :, 1]
        diff = yj[None, None, :] - pred
        log_phi = c_phi - 0.5 * (diff * diff) / sig2
        phi = jnp.exp(log_phi)
        log_pri = c_pri - 0.5 * (u1_c[:, None] ** 2 + u2_j[None, :] ** 2) / tau2
        ell = log_pri + jnp.einsum("ijk,k->ij", phi, eta)
        return ell, phi, log_phi

    @jax.jit
    def eval_moments_and_jac(log_z: jnp.ndarray):
        def lse_body(lse_acc, inputs):
            u1_c, lw1_c = inputs
            ell, _, _ = _chunk_ell_and_phi(u1_c, log_z)
            lw = lw1_c[:, None] + log_w2_j[None, :]
            lse_c = jax.nn.logsumexp(lw + ell)
            return jnp.logaddexp(lse_acc, lse_c), None

        lse, _ = jax.lax.scan(
            lse_body, jnp.array(-jnp.inf, dtype=jnp.float64), (u1_chunks, log_w1_chunks)
        )

        def mom_body(carry, inputs):
            mu_acc, E2_acc, lmu_acc = carry
            u1_c, lw1_c = inputs
            ell, phi, log_phi = _chunk_ell_and_phi(u1_c, log_z)
            lw = lw1_c[:, None] + log_w2_j[None, :]
            log_wq = lw + ell - lse
            wq = jnp.exp(log_wq)
            mu_c = jnp.einsum("ij,ijk->k", wq, phi)
            w_phi = wq[:, :, None] * phi
            E2_c = jnp.einsum("ijk,ijl->kl", w_phi, phi)
            lmu_c = jax.nn.logsumexp(log_wq[:, :, None] + log_phi, axis=(0, 1))
            return (mu_acc + mu_c, E2_acc + E2_c, jnp.logaddexp(lmu_acc, lmu_c)), None

        init_mom = (
            jnp.zeros(n, dtype=jnp.float64),
            jnp.zeros((n, n), dtype=jnp.float64),
            jnp.full(n, -jnp.inf, dtype=jnp.float64),
        )
        (mu, E2, log_mu), _ = jax.lax.scan(mom_body, init_mom, (u1_chunks, log_w1_chunks))
        C = E2 - jnp.outer(mu, mu)
        C = 0.5 * (C + C.T)
        return lse, mu, log_mu, C

    @jax.jit
    def eval_marginals_and_wA(log_z: jnp.ndarray, lse: jnp.ndarray):
        def marg_body(carry, inputs):
            qu2_acc, wA_acc = carry
            u1_c, w1_c, w1A_c, lw1_c = inputs
            ell, _, _ = _chunk_ell_and_phi(u1_c, log_z)
            q_c = jnp.where(w1_c[:, None] > 0.0, jnp.exp(ell - lse), 0.0)
            qu1_c = jnp.sum(q_c * w2_j[None, :], axis=1)
            qu2_c = jnp.sum(q_c * w1_c[:, None], axis=0)
            wA_c = jnp.sum(w1A_c * qu1_c)
            return (qu2_acc + qu2_c, wA_acc + wA_c), qu1_c

        init_m = (jnp.zeros(num_pts, dtype=jnp.float64), jnp.array(0.0, dtype=jnp.float64))
        (q_u2, w_A), q_u1_chunks = jax.lax.scan(
            marg_body, init_m, (u1_chunks, w1_chunks, w1A_chunks, log_w1_chunks)
        )
        q_u1 = q_u1_chunks.reshape(-1)[:num_pts]
        return q_u1, q_u2, w_A

    return u_grid_np, w1_np, w1_A_np, eval_moments_and_jac, eval_marginals_and_wA


def _exp2_d2_solve_fixed_point(
    X_rot: np.ndarray,
    y: np.ndarray,
    sigma: float,
    tau: float,
    lam: float,
    a: float = -21.0,
    b: float = 21.0,
    num_pts: int = 2101,
    chunk_rows: int = 301,
    log_z_init: np.ndarray | None = None,
    tol: float = 1e-12,
    max_newton: int = 50,
) -> Dict[str, Any]:
    """Solve F(z) = z - mu(z) = 0 on the 2-D rotated Simpson grid [a, b]^2 (MATH_BLUEPRINT.md §7.1)."""
    import jax.numpy as jnp

    n = y.shape[0]
    u_grid, w1, w1_A, eval_moments_and_jac, eval_marginals_and_wA = _exp2_d2_make_grid_moments_fn(
        X_rot, y, sigma, tau, lam, a=a, b=b, num_pts=num_pts, chunk_rows=chunk_rows
    )

    if log_z_init is None:
        # Prior predictive initialization log(E_Pi[Phi])
        _, _, log_mu_pi, _ = eval_moments_and_jac(jnp.full(n, 100.0, dtype=jnp.float64))
        u = np.asarray(log_mu_pi, dtype=np.float64)
    else:
        u = np.asarray(log_z_init, dtype=np.float64).copy()

    for _ in range(max_newton):
        z = np.exp(u)
        lse_j, mu_j, log_mu_j, C_j = eval_moments_and_jac(jnp.asarray(u, dtype=jnp.float64))
        A_eta = float(lse_j)
        mu = np.asarray(mu_j, dtype=np.float64)
        log_mu = np.asarray(log_mu_j, dtype=np.float64)
        C = np.asarray(C_j, dtype=np.float64)

        F = z - mu
        rel_res = float(np.max(np.abs(F)) / np.max(np.abs(z)))
        if rel_res <= tol:
            break

        D_mu = -(lam / float(n)) * (C / (z * z)[None, :])
        J_F_u = np.diag(z) - D_mu * z[None, :]
        delta_u = np.linalg.solve(J_F_u, -F)

        step = 1.0
        norm_F = float(np.max(np.abs(F)))
        while step >= 1e-6:
            u_try = u + step * delta_u
            z_try = np.exp(u_try)
            _, mu_try_j, _, _ = eval_moments_and_jac(jnp.asarray(u_try, dtype=jnp.float64))
            F_try = z_try - np.asarray(mu_try_j, dtype=np.float64)
            if float(np.max(np.abs(F_try))) < norm_F or step <= 1e-4:
                u = u_try
                break
            step *= 0.5

    z_star = np.exp(u)
    lse_j, mu_j, log_mu_j, C_j = eval_moments_and_jac(jnp.asarray(u, dtype=jnp.float64))
    A_eta_star = float(lse_j)
    mu_star = np.asarray(mu_j, dtype=np.float64)
    log_mu_star = np.asarray(log_mu_j, dtype=np.float64)
    C_star = np.asarray(C_j, dtype=np.float64)
    F_final = z_star - mu_star
    rel_res_final = float(np.max(np.abs(F_final)) / np.max(np.abs(z_star)))
    if rel_res_final > max(tol, 1e-12):
        raise RuntimeError(f"Exp. 2 d=2 Newton did not reach tol={tol}: rel_res={rel_res_final:.3e}")

    q_u1_j, q_u2_j, w_A_j = eval_marginals_and_wA(
        jnp.asarray(u, dtype=jnp.float64), jnp.asarray(A_eta_star, dtype=jnp.float64)
    )
    q_u1_star = np.asarray(q_u1_j, dtype=np.float64)
    q_u2_star = np.asarray(q_u2_j, dtype=np.float64)
    w_star_A = float(w_A_j)

    H_star_diag = 1.0 / (float(n) * (z_star * z_star))
    Lambda_star = np.eye(n, dtype=np.float64) + lam * (C_star * H_star_diag[None, :])
    H_sqrt = np.sqrt(H_star_diag)
    sym_mat = (H_sqrt[:, None] * C_star) * H_sqrt[None, :]
    sym_mat = 0.5 * (sym_mat + sym_mat.T)
    eigvals = np.linalg.eigvalsh(sym_mat)
    rho_star = float(np.max(eigvals))
    lam_rho_star = float(lam * rho_star)

    eta_star = (lam / float(n)) * np.exp(-u)
    kl_star_pi = float(np.dot(eta_star, mu_star) - A_eta_star)
    L_z_star = float(-np.mean(u))
    J_star = float(lam * L_z_star + kl_star_pi)

    return {
        "u_grid": u_grid,
        "w1": w1,
        "w1_A": w1_A,
        "z_star": z_star,
        "log_z_star": u,
        "mu_star": mu_star,
        "log_mu_star": log_mu_star,
        "A_eta_star": A_eta_star,
        "w_star_A": w_star_A,
        "q_u1_star": q_u1_star,
        "q_u2_star": q_u2_star,
        "C_star": C_star,
        "Lambda_star": Lambda_star,
        "rho_star": rho_star,
        "lam_rho_star": lam_rho_star,
        "kl_star_pi": kl_star_pi,
        "J_star": J_star,
        "rel_residual": rel_res_final,
    }


def exp2_d2_nll_tilt_quadrature(
    log_z: np.ndarray,
    A_eta: float,
    X_rot: np.ndarray,
    y: np.ndarray,
    X_test_rot: np.ndarray,
    y_test: np.ndarray,
    sigma: float,
    tau: float,
    lam: float,
    a: float = -21.0,
    b: float = 21.0,
    num_pts: int = 525,
    chunk_rows: int = 175,
) -> float:
    """Compute held-out test NLL -1/n_test sum_k log p_hat(y_k | x_k) for a 2-D tilt Q_z
    on the rotated Simpson grid [a, b]^2 (MATH_BLUEPRINT.md §8).
    """
    import jax
    import jax.numpy as jnp

    u_grid_np, w1_np = simpson_weights_1d(a, b, num_pts)
    n_chunks = int(math.ceil(num_pts / float(chunk_rows)))
    pad_len = n_chunks * chunk_rows - num_pts
    u1_pad = np.pad(u_grid_np, (0, pad_len), mode="constant", constant_values=0.0)
    w1_pad = np.pad(w1_np, (0, pad_len), mode="constant", constant_values=0.0)
    with np.errstate(divide="ignore"):
        log_w1_pad = np.where(w1_pad > 0.0, np.log(w1_pad), -np.inf)
        log_w2_np = np.log(w1_np)

    u1_chunks = jnp.asarray(u1_pad.reshape(n_chunks, chunk_rows), dtype=jnp.float64)
    log_w1_chunks = jnp.asarray(log_w1_pad.reshape(n_chunks, chunk_rows), dtype=jnp.float64)
    u2_j = jnp.asarray(u_grid_np, dtype=jnp.float64)
    log_w2_j = jnp.asarray(log_w2_np, dtype=jnp.float64)

    Xr = jnp.asarray(X_rot, dtype=jnp.float64)
    yj = jnp.asarray(y, dtype=jnp.float64)
    n = y.shape[0]
    sig2 = float(sigma * sigma)
    tau2 = float(tau * tau)
    c_phi = -0.5 * math.log(2.0 * math.pi * sig2)
    c_pri = -math.log(2.0 * math.pi * tau2)
    eta = jnp.asarray((lam / float(n)) * np.exp(-log_z), dtype=jnp.float64)
    lse = jnp.float64(A_eta)

    @jax.jit
    def _collect_log_wq():
        def body(_, inputs):
            u1_c, lw1_c = inputs
            pred = u1_c[:, None, None] * Xr[None, :, 0] + u2_j[None, :, None] * Xr[None, :, 1]
            diff = yj[None, None, :] - pred
            phi = jnp.exp(c_phi - 0.5 * (diff * diff) / sig2)
            log_pri = c_pri - 0.5 * (u1_c[:, None] ** 2 + u2_j[None, :] ** 2) / tau2
            ell = log_pri + jnp.einsum("ijk,k->ij", phi, eta)
            lw = lw1_c[:, None] + log_w2_j[None, :]
            return None, lw + ell - lse

        _, lwq_chunks = jax.lax.scan(body, None, (u1_chunks, log_w1_chunks))
        return lwq_chunks.reshape(-1, num_pts)[:num_pts, :]

    log_wq_2d = jnp.asarray(_collect_log_wq(), dtype=jnp.float64)
    u1_j = jnp.asarray(u_grid_np, dtype=jnp.float64)
    X_te = jnp.asarray(X_test_rot, dtype=jnp.float64)
    y_te = jnp.asarray(y_test, dtype=jnp.float64)

    @jax.jit
    def _scan_rows_nll(lwq_grid):
        def row_body(log_p_acc, inputs):
            u1_r, lwq_r = inputs
            # Shape: (n_test, num_pts) -> 5000 x 2101 x 8 bytes = 84 MB
            diff = (y_te[:, None] - X_te[:, 0:1] * u1_r) - X_te[:, 1:2] * u2_j[None, :]
            lp = c_phi - 0.5 * (diff * diff) / sig2
            lse_r = jax.nn.logsumexp(lwq_r[None, :] + lp, axis=1)
            return jnp.logaddexp(log_p_acc, lse_r), None

        init_lp = jnp.full(y_te.shape[0], -jnp.inf, dtype=jnp.float64)
        log_p_all, _ = jax.lax.scan(row_body, init_lp, (u1_j, lwq_grid))
        return -jnp.mean(log_p_all)

    return float(_scan_rows_nll(log_wq_2d))


def build_or_load_exp2_d2_reference(
    seed: int = 0,
    data_dir: Path = DATA_DIR,
    verify_refinement: bool = True,
) -> Dict[str, Any]:
    """Solve or load the Experiment 2 (d = 2) reference solution on [-21, 21]^2 with 2101^2
    Simpson nodes in rotated coordinates u = (v_2^T theta, w_2^T theta) (MATH_BLUEPRINT.md §7.1).
    """
    ref_path = data_dir / f"ref_exp2_d2_seed{seed}.npz"
    if ref_path.exists():
        return load_dataset(ref_path)

    ds = get_exp2_gaussian_dataset(d=2, seed=seed, data_dir=data_dir)
    X = ds["X"]
    y = ds["y"]
    X_test = ds["X_test"]
    y_test = ds["y_test"]
    sigma = float(ds["sigma"])
    tau = float(ds["tau"])
    lam = float(ds["lam"])

    R = exp2_d2_rotation_matrix()
    X_rot = X @ R
    X_test_rot = X_test @ R

    # Stage 1: coarse 525x525 grid on [-21, 21]^2 (spacing 0.08) to enter Newton's quadratic basin
    sol_coarse = _exp2_d2_solve_fixed_point(
        X_rot, y, sigma, tau, lam, a=-21.0, b=21.0, num_pts=525, chunk_rows=175, tol=1e-12
    )
    # Stage 2: full 2101x2101 grid on [-21, 21]^2 (spacing 0.02)
    sol = _exp2_d2_solve_fixed_point(
        X_rot,
        y,
        sigma,
        tau,
        lam,
        a=-21.0,
        b=21.0,
        num_pts=2101,
        chunk_rows=301,
        log_z_init=sol_coarse["log_z_star"],
        tol=1e-12,
    )

    nll_star = exp2_d2_nll_tilt_quadrature(
        sol["log_z_star"],
        sol["A_eta_star"],
        X_rot,
        y,
        X_test_rot,
        y_test,
        sigma,
        tau,
        lam,
        a=-21.0,
        b=21.0,
        num_pts=2101,
        chunk_rows=301,
    )
    nll_star_525 = exp2_d2_nll_tilt_quadrature(
        sol["log_z_star"],
        sol_coarse["A_eta_star"],
        X_rot,
        y,
        X_test_rot,
        y_test,
        sigma,
        tau,
        lam,
        a=-21.0,
        b=21.0,
        num_pts=525,
        chunk_rows=175,
    )
    nll_grid_diff = abs(nll_star - nll_star_525)

    cdf_u_grid, cdf_u1_star = build_1d_cdf_spline_refined(sol["u_grid"], sol["q_u1_star"], refinement=20)
    _, cdf_u2_star = build_1d_cdf_spline_refined(sol["u_grid"], sol["q_u2_star"], refinement=20)

    rel_diff_z_double = 0.0
    abs_diff_wA_double = 0.0
    rel_diff_z_wide = 0.0
    abs_diff_wA_wide = 0.0

    if verify_refinement:
        # Grid doubling: [-21, 21]^2 with 4201^2 points (spacing 0.01)
        sol_d = _exp2_d2_solve_fixed_point(
            X_rot,
            y,
            sigma,
            tau,
            lam,
            a=-21.0,
            b=21.0,
            num_pts=4201,
            chunk_rows=301,
            log_z_init=sol["log_z_star"],
            tol=1e-15,
            max_newton=5,
        )
        rel_diff_z_double = float(
            np.max(np.abs(sol["z_star"] - sol_d["z_star"])) / np.max(np.abs(sol["z_star"]))
        )
        abs_diff_wA_double = abs(sol["w_star_A"] - sol_d["w_star_A"])

        # Domain widening by 50%: [-31.5, 31.5]^2 with 3153^2 points (1 + 4*788, spacing ~0.02)
        sol_w = _exp2_d2_solve_fixed_point(
            X_rot,
            y,
            sigma,
            tau,
            lam,
            a=-31.5,
            b=31.5,
            num_pts=3153,
            chunk_rows=301,
            log_z_init=sol["log_z_star"],
            tol=1e-15,
            max_newton=5,
        )
        rel_diff_z_wide = float(
            np.max(np.abs(sol["z_star"] - sol_w["z_star"])) / np.max(np.abs(sol["z_star"]))
        )
        abs_diff_wA_wide = abs(sol["w_star_A"] - sol_w["w_star_A"])

    payload = {
        "experiment": "exp2_d2",
        "seed": np.int64(seed),
        "R": R,
        "u_grid": sol["u_grid"],
        "w1": sol["w1"],
        "w1_A": sol["w1_A"],
        "z_star": sol["z_star"],
        "log_z_star": sol["log_z_star"],
        "mu_star": sol["mu_star"],
        "log_mu_star": sol["log_mu_star"],
        "A_eta_star": np.float64(sol["A_eta_star"]),
        "w_star_A": np.float64(sol["w_star_A"]),
        "q_u1_star": sol["q_u1_star"],
        "q_u2_star": sol["q_u2_star"],
        "C_star": sol["C_star"],
        "Lambda_star": sol["Lambda_star"],
        "rho_star": np.float64(sol["rho_star"]),
        "lam_rho_star": np.float64(sol["lam_rho_star"]),
        "kl_star_pi": np.float64(sol["kl_star_pi"]),
        "J_star": np.float64(sol["J_star"]),
        "nll_star": np.float64(nll_star),
        "nll_grid_diff": np.float64(nll_grid_diff),
        "rel_residual": np.float64(sol["rel_residual"]),
        "rel_diff_z_double": np.float64(rel_diff_z_double),
        "abs_diff_wA_double": np.float64(abs_diff_wA_double),
        "rel_diff_z_wide": np.float64(rel_diff_z_wide),
        "abs_diff_wA_wide": np.float64(abs_diff_wA_wide),
        "cdf_u_grid": cdf_u_grid,
        "cdf_u1_star": cdf_u1_star,
        "cdf_u2_star": cdf_u2_star,
    }
    return save_dataset(ref_path, payload)


# ---------------------------------------------------------------------------
# Theophylline PK: 3D Gauss-Hermite Quadrature Reference & Stage 0 Pre-Check (§4)
# ---------------------------------------------------------------------------

def _theoph_grid_precompute(
    ds: Dict[str, Any],
    tier: str = "bateman",
    mode: str = "pointwise",
    n_gh: int = 40,
) -> Dict[str, Any]:
    """Construct the 3D Gauss-Hermite quadrature grid of M_quad = n_gh^3 (default 40^3 = 64,000)
    nodes under the Gaussian prior Pi = N(mu_0, Sigma_0), and precompute C_grid (M_quad, 120),
    Psi_grid = Phi_N(0,1)((y_i - C_grid) / sigma_obs) (M_quad, 120), log_Phi (M_quad, d), and Phi (M_quad, d).
    """
    import jax
    import jax.numpy as jnp
    from scipy.special import ndtr
    from pro_efp.models import TheophModel

    model = TheophModel(ds, tier=tier, mode=mode)
    mu_0 = np.asarray(ds["mu_0"], dtype=np.float64)
    sigma_0 = np.asarray(ds["sigma_0"], dtype=np.float64)
    sigma_obs = float(ds["sigma_obs"])
    y_obs = np.asarray(ds["conc"], dtype=np.float64)

    gh_x, gh_w = np.polynomial.hermite.hermgauss(n_gh)
    w_1d_norm = gh_w / math.sqrt(math.pi)  # sums to 1

    nodes_1d = np.zeros((3, n_gh), dtype=np.float64)
    for j in range(3):
        nodes_1d[j] = mu_0[j] + math.sqrt(2.0) * sigma_0[j] * gh_x

    # 3D tensor-product grid of shape (n_gh, n_gh, n_gh, 3) -> flattened to (M_quad, 3)
    t1_g, t2_g, t3_g = np.meshgrid(nodes_1d[0], nodes_1d[1], nodes_1d[2], indexing="ij")
    theta_grid = np.stack([t1_g.ravel(), t2_g.ravel(), t3_g.ravel()], axis=-1)

    w1_g, w2_g, w3_g = np.meshgrid(w_1d_norm, w_1d_norm, w_1d_norm, indexing="ij")
    w_prior = (w1_g * w2_g * w3_g).ravel()
    w_prior = w_prior / np.sum(w_prior)
    log_w = np.log(w_prior)
    M_quad = theta_grid.shape[0]

    # Evaluate predicted concentrations C(t_i; theta_m, D_i) on GPU in chunks
    vmap_c = jax.jit(jax.vmap(model.predict_conc))
    C_grid = np.empty((M_quad, model.n_obs), dtype=np.float64)
    chunk_size = 8000
    for start in range(0, M_quad, chunk_size):
        end = min(start + chunk_size, M_quad)
        th_c = jnp.asarray(theta_grid[start:end], dtype=jnp.float64)
        C_grid[start:end] = np.asarray(vmap_c(th_c), dtype=np.float64)

    diff = y_obs[None, :] - C_grid  # (M_quad, 120)
    log_Phi_pt = (
        -0.5 * math.log(2.0 * math.pi * (sigma_obs ** 2))
        - 0.5 * (diff * diff) / (sigma_obs ** 2)
    )
    if model.mode == "pointwise":
        log_Phi = log_Phi_pt
    else:
        bw = np.asarray(ds["block_weights"], dtype=np.float64)  # (36, 120)
        log_Phi = log_Phi_pt @ bw.T  # (M_quad, 36)

    Phi = np.exp(log_Phi)
    # Normal CDF at observed data points for exact 90% predictive interval coverage check
    Psi_grid = ndtr(diff / sigma_obs)  # (M_quad, 120)
    in_A_mask = theta_grid[:, 0] > math.log(3.0)

    return {
        "tier": model.tier,
        "mode": model.mode,
        "grid_type": "gh",
        "n_gh": n_gh,
        "grid_shape": np.array([n_gh, n_gh, n_gh], dtype=np.int64),
        "nodes_1d": [nodes_1d[0], nodes_1d[1], nodes_1d[2]],
        "w_1d": [w_1d_norm, w_1d_norm, w_1d_norm],
        "theta_grid": theta_grid,
        "w": w_prior,
        "log_w": log_w,
        "log_prior": np.zeros(M_quad, dtype=np.float64),
        "C_grid": C_grid,
        "Psi_grid": Psi_grid,
        "log_Phi_pt": log_Phi_pt,
        "log_Phi": log_Phi,
        "Phi": Phi,
        "in_A_mask": in_A_mask,
        "lam": model.lam,
    }


def _theoph_gl_marginal_cdf_on_grid(
    nodes_j: np.ndarray,
    p_j: np.ndarray,
    x_grid: np.ndarray,
) -> np.ndarray:
    """Piecewise-linear marginal CDF F(x) on `x_grid` from 1-D quadrature node weights `p_j` at `nodes_j`."""
    p_norm = np.asarray(p_j, dtype=np.float64)
    p_norm = p_norm / max(float(np.sum(p_norm)), 1e-300)
    cdf_at_nodes = np.clip(np.cumsum(p_norm) - 0.5 * p_norm, 0.0, 1.0)
    x_ext = np.concatenate([[float(x_grid[0])], np.asarray(nodes_j, dtype=np.float64), [float(x_grid[-1])]])
    y_ext = np.concatenate([[0.0], cdf_at_nodes, [1.0]])
    return np.interp(x_grid, x_ext, y_ext, left=0.0, right=1.0)


def _theoph_fine_grid_precompute(
    ds: Dict[str, Any],
    tier: str = "bateman",
    mode: str = "pointwise",
    grid_shape: Tuple[int, int, int] = (240, 80, 80),
) -> Dict[str, Any]:
    """Construct the 3D tensor Gauss-Legendre quadrature grid on the box
    theta_j in [mu_0j - 5 sigma_0j, mu_0j + 5 sigma_0j] with explicit Gaussian prior
    density N(mu_0, Sigma_0) x GL weights (theoph_followup_v3.md §1).
    """
    import jax
    import jax.numpy as jnp
    from numpy.polynomial.legendre import leggauss
    from scipy.special import ndtr
    from pro_efp.models import TheophModel

    model = TheophModel(ds, tier=tier, mode=mode)
    mu_0 = np.asarray(ds["mu_0"], dtype=np.float64)
    sigma_0 = np.asarray(ds["sigma_0"], dtype=np.float64)
    sigma_obs = float(ds["sigma_obs"])
    y_obs = np.asarray(ds["conc"], dtype=np.float64)

    n1, n2, n3 = int(grid_shape[0]), int(grid_shape[1]), int(grid_shape[2])
    counts = (n1, n2, n3)
    nodes_1d: list[np.ndarray] = []
    w_1d: list[np.ndarray] = []
    gl_dx_1d: list[np.ndarray] = []
    for j, nj in enumerate(counts):
        gl_x, gl_w = leggauss(nj)
        half_width = 5.0 * sigma_0[j]
        th_j = mu_0[j] + half_width * gl_x
        dx_j = half_width * gl_w
        pri_j = (
            np.exp(-0.5 * ((th_j - mu_0[j]) / sigma_0[j]) ** 2)
            / (math.sqrt(2.0 * math.pi) * sigma_0[j])
        )
        wj = dx_j * pri_j
        nodes_1d.append(th_j.astype(np.float64))
        w_1d.append(wj.astype(np.float64))
        gl_dx_1d.append(dx_j.astype(np.float64))

    t1_g, t2_g, t3_g = np.meshgrid(nodes_1d[0], nodes_1d[1], nodes_1d[2], indexing="ij")
    theta_grid = np.stack([t1_g.ravel(), t2_g.ravel(), t3_g.ravel()], axis=-1)

    w1_g, w2_g, w3_g = np.meshgrid(w_1d[0], w_1d[1], w_1d[2], indexing="ij")
    w_prior_raw = (w1_g * w2_g * w3_g).ravel()
    box_prior_mass = float(np.sum(w_prior_raw))
    w_prior = w_prior_raw / box_prior_mass
    log_w = np.log(w_prior)
    M_quad = theta_grid.shape[0]

    vmap_c = jax.jit(jax.vmap(model.predict_conc))
    C_grid = np.empty((M_quad, model.n_obs), dtype=np.float64)
    chunk_size = 32000
    for start in range(0, M_quad, chunk_size):
        end = min(start + chunk_size, M_quad)
        th_c = jnp.asarray(theta_grid[start:end], dtype=jnp.float64)
        C_grid[start:end] = np.asarray(vmap_c(th_c), dtype=np.float64)

    diff = y_obs[None, :] - C_grid  # (M_quad, 120)
    log_Phi_pt = (
        -0.5 * math.log(2.0 * math.pi * (sigma_obs ** 2))
        - 0.5 * (diff * diff) / (sigma_obs ** 2)
    )
    if model.mode == "pointwise":
        log_Phi = log_Phi_pt
    else:
        bw = np.asarray(ds["block_weights"], dtype=np.float64)
        log_Phi = log_Phi_pt @ bw.T

    Phi = np.exp(log_Phi)
    Psi_grid = ndtr(diff / sigma_obs)  # (M_quad, 120)
    in_A_mask = theta_grid[:, 0] > math.log(3.0)

    return {
        "tier": model.tier,
        "mode": model.mode,
        "grid_type": "gl",
        "n_gh": n1,
        "grid_shape": np.array([n1, n2, n3], dtype=np.int64),
        "box_prior_mass": box_prior_mass,
        "nodes_1d": nodes_1d,
        "w_1d": [w / np.sum(w) for w in w_1d],
        "gl_dx_1d": gl_dx_1d,
        "theta_grid": theta_grid,
        "w": w_prior,
        "log_w": log_w,
        "log_prior": np.zeros(M_quad, dtype=np.float64),
        "C_grid": C_grid,
        "Psi_grid": Psi_grid,
        "log_Phi_pt": log_Phi_pt,
        "log_Phi": log_Phi,
        "Phi": Phi,
        "in_A_mask": in_A_mask,
        "lam": model.lam,
    }


def _solve_theoph_gl_fixed_point(
    pre: Dict[str, Any],
    lam: float,
    u_init: np.ndarray,
    tol: float = 1e-13,
    chunk_g: int = 64000,
) -> Dict[str, Any]:
    """Solve z = mu(z) on a fine 3D grid by chunked GPU damped Newton polish from `u_init`."""
    import jax
    import jax.numpy as jnp

    log_Phi_np = pre["log_Phi"]
    Phi_np = pre["Phi"]
    log_w_np = pre["log_w"]
    G, n = log_Phi_np.shape

    @jax.jit
    def _chunk_pass1(lp_c, lw_c, u_j):
        ratios = jnp.exp(lp_c - u_j[None, :])
        ell = (lam / float(n)) * jnp.sum(ratios, axis=1)
        lse_c = jax.nn.logsumexp(lw_c + ell)
        lmu_c = jax.nn.logsumexp((lw_c + ell)[:, None] + lp_c, axis=0)
        return lse_c, lmu_c

    @jax.jit
    def _chunk_pass2(lp_c, p_c, lw_c, u_j, lse):
        ratios = jnp.exp(lp_c - u_j[None, :])
        ell = (lam / float(n)) * jnp.sum(ratios, axis=1)
        wq = jnp.exp(lw_c + ell - lse)
        return (wq[:, None] * p_c).T @ p_c

    def eval_mu_and_cov(u_np: np.ndarray, compute_cov: bool = True) -> Tuple[float, np.ndarray, np.ndarray, np.ndarray | None]:
        u_j = jnp.asarray(u_np, dtype=jnp.float64)
        lse_total = -np.inf
        lmu_unnorm = np.full(n, -np.inf, dtype=np.float64)
        for s in range(0, G, chunk_g):
            e = min(s + chunk_g, G)
            lse_c, lmu_c = _chunk_pass1(
                jnp.asarray(log_Phi_np[s:e], dtype=jnp.float64),
                jnp.asarray(log_w_np[s:e], dtype=jnp.float64),
                u_j,
            )
            lse_total = float(np.logaddexp(lse_total, float(lse_c)))
            lmu_unnorm = np.logaddexp(lmu_unnorm, np.asarray(lmu_c, dtype=np.float64))
        log_mu = lmu_unnorm - lse_total
        mu = np.exp(log_mu)
        if not compute_cov:
            return lse_total, log_mu, mu, None
        sec = np.zeros((n, n), dtype=np.float64)
        lse_j = jnp.float64(lse_total)
        for s in range(0, G, chunk_g):
            e = min(s + chunk_g, G)
            sec_c = _chunk_pass2(
                jnp.asarray(log_Phi_np[s:e], dtype=jnp.float64),
                jnp.asarray(Phi_np[s:e], dtype=jnp.float64),
                jnp.asarray(log_w_np[s:e], dtype=jnp.float64),
                u_j,
                lse_j,
            )
            sec += np.asarray(sec_c, dtype=np.float64)
        C = sec - np.outer(mu, mu)
        C = 0.5 * (C + C.T)
        return lse_total, log_mu, mu, C

    u = np.asarray(u_init, dtype=np.float64).copy()
    for _ in range(30):
        lse, log_mu, mu, C = eval_mu_and_cov(u, compute_cov=True)
        z = np.exp(u)
        F = z - mu
        rel_err = float(np.max(np.abs(F)) / np.max(np.abs(z)))
        if rel_err <= tol:
            break
        H_diag = 1.0 / (float(n) * (z * z))
        Lambda = np.eye(n, dtype=np.float64) + lam * (C * H_diag[None, :])
        dz = np.linalg.solve(Lambda, -F)
        du = dz / z
        step = 1.0
        cur_norm = float(np.max(np.abs(F)))
        while step >= 1e-6:
            u_try = u + step * du
            _, _, mu_try, _ = eval_mu_and_cov(u_try, compute_cov=False)
            F_try = np.exp(u_try) - mu_try
            if float(np.max(np.abs(F_try))) < cur_norm or cur_norm <= tol * float(np.max(z)):
                u = u_try
                break
            step *= 0.5
        else:
            u = u + du

    lse, log_mu, mu_star, C_star = eval_mu_and_cov(u, compute_cov=True)
    z_star = np.exp(u)
    F_star = z_star - mu_star
    rel_residual = float(np.max(np.abs(F_star)) / np.max(np.abs(z_star)))
    if rel_residual > tol:
        raise RuntimeError(f"GL Newton polish did not reach tolerance {tol}: rel_residual={rel_residual}")

    # Compute log_q_star and wq_star on CPU in chunks
    log_q_star = np.empty(G, dtype=np.float64)
    for s in range(0, G, chunk_g):
        e = min(s + chunk_g, G)
        ratios = np.exp(log_Phi_np[s:e] - u[None, :])
        ell = (lam / float(n)) * np.sum(ratios, axis=1)
        log_q_star[s:e] = ell - lse
    wq_star = np.exp(log_w_np + log_q_star)

    H_star_diag = 1.0 / (float(n) * (z_star * z_star))
    H_sqrt = np.sqrt(H_star_diag)
    sym_CH = C_star * (H_sqrt[:, None] * H_sqrt[None, :])
    eigvals = np.linalg.eigvalsh(sym_CH)
    rho_star = float(np.max(eigvals))
    lam_rho_star = float(lam * rho_star)
    Lambda_star = np.eye(n, dtype=np.float64) + lam * (C_star * H_star_diag[None, :])

    eta_star = (lam / float(n)) / z_star
    kl_star_pi = float(np.dot(eta_star, mu_star) - lse)
    L_mu_star = float(-np.mean(log_mu))
    J_star = float(lam * L_mu_star + kl_star_pi)

    return {
        "u_star": u,
        "z_star": z_star,
        "log_z_star": u,
        "mu_star": mu_star,
        "log_mu_star": log_mu,
        "log_q_star": log_q_star,
        "wq_star": wq_star,
        "A_eta_star": float(lse),
        "C_star": C_star,
        "Lambda_star": Lambda_star,
        "rho_star": rho_star,
        "lam_rho_star": lam_rho_star,
        "kl_star_pi": kl_star_pi,
        "J_star": J_star,
        "rel_residual": rel_residual,
    }


def _attach_theoph_ref_lists(d: Dict[str, Any]) -> Dict[str, Any]:
    """Ensure `nodes_1d` and `w_1d` are accessible as 3-element lists on loaded reference dicts."""
    if "nodes_1d_0" in d:
        d["nodes_1d"] = [d["nodes_1d_0"], d["nodes_1d_1"], d["nodes_1d_2"]]
    elif "nodes_1d" in d and isinstance(d["nodes_1d"], np.ndarray) and d["nodes_1d"].ndim == 2:
        d["nodes_1d"] = [d["nodes_1d"][0], d["nodes_1d"][1], d["nodes_1d"][2]]
    if "w_1d_0" in d:
        d["w_1d"] = [d["w_1d_0"], d["w_1d_1"], d["w_1d_2"]]
    elif "w_1d" in d and isinstance(d["w_1d"], np.ndarray) and d["w_1d"].ndim == 1:
        d["w_1d"] = [d["w_1d"], d["w_1d"], d["w_1d"]]
    if "grid_shape" not in d:
        n_gh_val = int(d.get("n_gh", 40))
        d["grid_shape"] = np.array([n_gh_val, n_gh_val, n_gh_val], dtype=np.int64)
    return d


def build_or_load_theoph_reference(
    tier: str = "bateman",
    mode: str = "pointwise",
    n_gh: int = 40,
    grid: str = "gl",
    grid_shape: Tuple[int, int, int] = (240, 80, 80),
    data_dir: Path = DATA_DIR,
    pre: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    """Solve or load the 3D quadrature reference solution z* = mu(z*) for Theophylline.
    Defaults to the converged Gauss-Legendre (`grid="gl"`) reference on `[mu_0 - 5 sigma_0, mu_0 + 5 sigma_0]`,
    writing `data/ref_theoph_<tier>_<mode>_gl.npz` (theoph_followup_v3.md §1).
    """
    tier_norm = tier.lower().replace("theoph_", "")
    mode_norm = "pointwise" if mode.lower() in ("a", "pointwise") else "windowed"
    grid_norm = grid.lower()

    if grid_norm == "gl":
        n1, n2, n3 = int(grid_shape[0]), int(grid_shape[1]), int(grid_shape[2])
        if (n1, n2, n3) == (240, 80, 80):
            suffix = "_gl"
        else:
            suffix = f"_gl_{n1}x{n2}x{n3}"
    else:
        suffix = "" if n_gh == 40 else f"_gh{n_gh}"

    ref_path = data_dir / f"ref_theoph_{tier_norm}_{mode_norm}{suffix}.npz"
    if ref_path.exists():
        d = load_dataset(ref_path)
        return _attach_theoph_ref_lists(d)

    ds = get_theoph_dataset(data_dir=data_dir)
    mu_0 = np.asarray(ds["mu_0"], dtype=np.float64)
    sigma_0 = np.asarray(ds["sigma_0"], dtype=np.float64)

    if grid_norm == "gl":
        if pre is None:
            pre = _theoph_fine_grid_precompute(ds, tier=tier_norm, mode=mode_norm, grid_shape=grid_shape)
        lam = float(pre["lam"])
        # Warm-start from GH40 reference log_z_star
        gh40_ref = build_or_load_theoph_reference(
            tier=tier_norm, mode=mode_norm, n_gh=40, grid="gh", data_dir=data_dir
        )
        u_init = np.asarray(gh40_ref["log_z_star"], dtype=np.float64)
        sol = _solve_theoph_gl_fixed_point(pre, lam=lam, u_init=u_init, tol=1e-13)
        g_shape = tuple(int(x) for x in pre["grid_shape"])
    else:
        if pre is None:
            pre = _theoph_grid_precompute(ds, tier=tier_norm, mode=mode_norm, n_gh=n_gh)
        lam = float(pre["lam"])
        if pre["log_Phi"].shape[0] > 100000:
            gh40_ref = build_or_load_theoph_reference(
                tier=tier_norm, mode=mode_norm, n_gh=40, grid="gh", data_dir=data_dir
            )
            sol = _solve_theoph_gl_fixed_point(
                pre, lam=lam, u_init=np.asarray(gh40_ref["log_z_star"], dtype=np.float64), tol=1e-13
            )
        else:
            sol = solve_fixed_point_1d(pre, lam=lam, tol=1e-13)
        g_shape = (n_gh, n_gh, n_gh)

    wq_star = sol["wq_star"]  # (M_quad,)
    in_A_mask = pre["in_A_mask"]
    w_star_A = float(np.sum(wq_star[in_A_mask]))

    # 1D marginal probability weights on the grid nodes for theta_1, theta_2, theta_3
    wq_3d = wq_star.reshape(g_shape)
    p_ka_star = np.sum(wq_3d, axis=(1, 2))
    p_ke_star = np.sum(wq_3d, axis=(0, 2))
    p_V_star = np.sum(wq_3d, axis=(0, 1))
    cdf_ka_star = np.clip(np.cumsum(p_ka_star) - 0.5 * p_ka_star, 0.0, 1.0)
    cdf_ke_star = np.clip(np.cumsum(p_ke_star) - 0.5 * p_ke_star, 0.0, 1.0)
    cdf_V_star = np.clip(np.cumsum(p_V_star) - 0.5 * p_V_star, 0.0, 1.0)

    # 2,000-point uniform x grids on [mu_0j - 5 sigma_0j, mu_0j + 5 sigma_0j] and interpolated F*(x)
    w1_x_grids = [
        np.linspace(mu_0[j] - 5.0 * sigma_0[j], mu_0[j] + 5.0 * sigma_0[j], 2000, dtype=np.float64)
        for j in range(3)
    ]
    nodes_1d_list = pre["nodes_1d"]
    F_star_grids = [
        _theoph_gl_marginal_cdf_on_grid(nodes_1d_list[0], p_ka_star, w1_x_grids[0]),
        _theoph_gl_marginal_cdf_on_grid(nodes_1d_list[1], p_ke_star, w1_x_grids[1]),
        _theoph_gl_marginal_cdf_on_grid(nodes_1d_list[2], p_V_star, w1_x_grids[2]),
    ]

    # Empirical 90% posterior predictive coverage of Q* across the n = 120 observations
    F_obs_star = pre["Psi_grid"].T @ wq_star  # (120,)
    cov_90_star = float(np.mean((F_obs_star >= 0.05) & (F_obs_star <= 0.95)))

    # Also compute N=1 Tempered Bayes posterior q_temp(theta) propto pi(theta) prod_{i=1}^d phi_i(theta)^{lam/d}
    d_feat = pre["log_Phi"].shape[1]
    ell_temp = (lam / float(d_feat)) * np.sum(pre["log_Phi"], axis=1)
    log_Z_temp = float(logsumexp(pre["log_w"] + ell_temp))
    log_q_temp = ell_temp - log_Z_temp
    wq_temp = np.exp(pre["log_w"] + log_q_temp)
    log_z_temp = logsumexp((pre["log_w"] + log_q_temp)[:, None] + pre["log_Phi"], axis=0)
    z_temp = np.exp(log_z_temp)
    w_temp_A = float(np.sum(wq_temp[in_A_mask]))
    F_obs_temp = pre["Psi_grid"].T @ wq_temp
    cov_90_temp = float(np.mean((F_obs_temp >= 0.05) & (F_obs_temp <= 0.95)))

    wq_temp_3d = wq_temp.reshape(g_shape)
    p_ka_temp = np.sum(wq_temp_3d, axis=(1, 2))
    p_ke_temp = np.sum(wq_temp_3d, axis=(0, 2))
    p_V_temp = np.sum(wq_temp_3d, axis=(0, 1))

    w_1d_list = pre["w_1d"]
    payload = {
        "experiment": "theoph",
        "tier": tier_norm,
        "mode": mode_norm,
        "grid_type": grid_norm,
        "n_gh": np.int64(g_shape[0]),
        "grid_shape": np.array(g_shape, dtype=np.int64),
        "lam": np.float64(lam),
        "nodes_1d_0": np.asarray(nodes_1d_list[0], dtype=np.float64),
        "nodes_1d_1": np.asarray(nodes_1d_list[1], dtype=np.float64),
        "nodes_1d_2": np.asarray(nodes_1d_list[2], dtype=np.float64),
        "w_1d_0": np.asarray(w_1d_list[0], dtype=np.float64),
        "w_1d_1": np.asarray(w_1d_list[1], dtype=np.float64),
        "w_1d_2": np.asarray(w_1d_list[2], dtype=np.float64),
        "w1_x_grid_0": w1_x_grids[0],
        "w1_x_grid_1": w1_x_grids[1],
        "w1_x_grid_2": w1_x_grids[2],
        "F_star_grid_0": F_star_grids[0],
        "F_star_grid_1": F_star_grids[1],
        "F_star_grid_2": F_star_grids[2],
        "z_star": sol["z_star"],
        "log_z_star": sol["log_z_star"],
        "mu_star": sol["mu_star"],
        "log_mu_star": sol["log_mu_star"],
        "wq_star": wq_star,
        "log_q_star": sol["log_q_star"],
        "A_eta_star": np.float64(sol["A_eta_star"]),
        "w_star_A": np.float64(w_star_A),
        "p_ka_star": p_ka_star,
        "p_ke_star": p_ke_star,
        "p_V_star": p_V_star,
        "cdf_ka_star": cdf_ka_star,
        "cdf_ke_star": cdf_ke_star,
        "cdf_V_star": cdf_V_star,
        "cov_90_star": np.float64(cov_90_star),
        "F_obs_star": F_obs_star,
        "C_star": sol["C_star"],
        "Lambda_star": sol["Lambda_star"],
        "rho_star": np.float64(sol["rho_star"]),
        "lam_rho_star": np.float64(lam * sol["rho_star"]),
        "kl_star_pi": np.float64(sol["kl_star_pi"]),
        "J_star": np.float64(sol["J_star"]),
        "rel_residual": np.float64(sol["rel_residual"]),
        "wq_temp": wq_temp,
        "log_q_temp": log_q_temp,
        "z_temp": z_temp,
        "log_z_temp": log_z_temp,
        "w_temp_A": np.float64(w_temp_A),
        "cov_90_temp": np.float64(cov_90_temp),
        "F_obs_temp": F_obs_temp,
        "p_ka_temp": p_ka_temp,
        "p_ke_temp": p_ke_temp,
        "p_V_temp": p_V_temp,
    }
    saved = save_dataset(ref_path, payload)
    return _attach_theoph_ref_lists(saved)


def compute_theoph_reference_convergence(data_dir: Path = DATA_DIR) -> Dict[str, Any]:
    """Compute and compare Theophylline reference solutions across GH40, GH80, GL 240x64x64,
    GL 240x80x80, GL 320x80x80, and GL 320x96x96 on both tiers (theoph_followup_v3.md §1).
    """
    ds = get_theoph_dataset(data_dir=data_dir)
    out: Dict[str, Any] = {}

    for tier in ("bateman", "mm_ode"):
        pre_gh40 = _theoph_grid_precompute(ds, tier=tier, mode="pointwise", n_gh=40)
        ref_gh40 = build_or_load_theoph_reference(
            tier=tier, mode="pointwise", n_gh=40, grid="gh", data_dir=data_dir, pre=pre_gh40
        )

        pre_gh80 = _theoph_grid_precompute(ds, tier=tier, mode="pointwise", n_gh=80)
        ref_gh80 = build_or_load_theoph_reference(
            tier=tier, mode="pointwise", n_gh=80, grid="gh", data_dir=data_dir, pre=pre_gh80
        )

        gl_shapes = [(240, 64, 64), (240, 80, 80), (320, 80, 80), (320, 96, 96)]
        gl_refs: Dict[str, Dict[str, Any]] = {}
        for shp in gl_shapes:
            key = f"GL_{shp[0]}x{shp[1]}x{shp[2]}"
            pre_gl = _theoph_fine_grid_precompute(ds, tier=tier, mode="pointwise", grid_shape=shp)
            gl_refs[key] = build_or_load_theoph_reference(
                tier=tier, mode="pointwise", grid="gl", grid_shape=shp, data_dir=data_dir, pre=pre_gl
            )

        ref_prod = gl_refs["GL_240x80x80"]
        ref_check_320_80 = gl_refs["GL_320x80x80"]
        ref_check_320_96 = gl_refs["GL_320x96x96"]
        ref_240_64 = gl_refs["GL_240x64x64"]

        def _dl(lz1: np.ndarray, lz2: np.ndarray) -> float:
            d = lz1 - lz2
            return float(np.mean(np.expm1(d) - d))

        def _row_summary(name: str, r: Dict[str, Any], shape_tuple: Tuple[int, int, int]) -> Dict[str, Any]:
            lz = np.asarray(r["log_z_star"], dtype=np.float64)
            lz_ref = np.asarray(ref_check_320_96["log_z_star"], dtype=np.float64)
            return {
                "grid": name,
                "grid_shape": list(shape_tuple),
                "total_nodes": int(shape_tuple[0] * shape_tuple[1] * shape_tuple[2]),
                "KL_Qstar_Pi": float(r["kl_star_pi"]),
                "J_star": float(r["J_star"]),
                "w_star_A_ka_gt_3": float(r["w_star_A"]),
                "w_temp_A_ka_gt_3": float(r["w_temp_A"]),
                "cov_90_star": float(r["cov_90_star"]),
                "cov_90_temp": float(r["cov_90_temp"]),
                "rel_residual": float(r["rel_residual"]),
                "D_L_to_GL_prod": _dl(lz, np.asarray(ref_prod["log_z_star"], dtype=np.float64)),
                "D_L_to_GL_320x96x96": _dl(lz, lz_ref),
                "max_abs_diff_log_z_to_GL_320x96x96": float(np.max(np.abs(lz - lz_ref))),
            }

        rows = [
            _row_summary("GH40", ref_gh40, (40, 40, 40)),
            _row_summary("GH80", ref_gh80, (80, 80, 80)),
            _row_summary("GL_240x64x64", ref_240_64, (240, 64, 64)),
            _row_summary("GL_240x80x80", ref_prod, (240, 80, 80)),
            _row_summary("GL_320x80x80", ref_check_320_80, (320, 80, 80)),
            _row_summary("GL_320x96x96", ref_check_320_96, (320, 96, 96)),
        ]

        max_dlogz_240x80_vs_320x80 = float(
            np.max(np.abs(ref_prod["log_z_star"] - ref_check_320_80["log_z_star"]))
        )
        max_dlogz_240x80_vs_320x96 = float(
            np.max(np.abs(ref_prod["log_z_star"] - ref_check_320_96["log_z_star"]))
        )
        dkl_240x80_vs_320x96 = abs(float(ref_prod["kl_star_pi"]) - float(ref_check_320_96["kl_star_pi"]))
        dwA_240x80_vs_320x96 = abs(float(ref_prod["w_star_A"]) - float(ref_check_320_96["w_star_A"]))

        max_dlogz_240x64_vs_320x80 = float(
            np.max(np.abs(ref_240_64["log_z_star"] - ref_check_320_80["log_z_star"]))
        )
        dkl_240x64_vs_320x80 = abs(float(ref_240_64["kl_star_pi"]) - float(ref_check_320_80["kl_star_pi"]))
        dwA_240x64_vs_320x80 = abs(float(ref_240_64["w_star_A"]) - float(ref_check_320_80["w_star_A"]))

        out[tier] = {
            "production_grid": "GL_240x80x80",
            "convergence_check_grid": "GL_320x96x96",
            "D_L_GH40_to_GL_prod": _dl(
                np.asarray(ref_gh40["log_z_star"], dtype=np.float64),
                np.asarray(ref_prod["log_z_star"], dtype=np.float64),
            ),
            "acceptance_GL_240x80x80_vs_GL_320x80x80": {
                "max_abs_diff_log_z": max_dlogz_240x80_vs_320x80,
                "abs_diff_KL": abs(float(ref_prod["kl_star_pi"]) - float(ref_check_320_80["kl_star_pi"])),
                "abs_diff_w_A": abs(float(ref_prod["w_star_A"]) - float(ref_check_320_80["w_star_A"])),
                "all_passed": bool(max_dlogz_240x80_vs_320x80 < 1e-4),
            },
            "acceptance_GL_240x80x80_vs_GL_320x96x96": {
                "max_abs_diff_log_z": max_dlogz_240x80_vs_320x96,
                "abs_diff_KL": dkl_240x80_vs_320x96,
                "abs_diff_w_A": dwA_240x80_vs_320x96,
                "all_passed": bool(
                    max_dlogz_240x80_vs_320x96 < 1e-4
                    and dkl_240x80_vs_320x96 < 1e-3
                    and dwA_240x80_vs_320x96 < 1e-3
                ),
            },
            "comparison_GL_240x64x64_vs_GL_320x80x80": {
                "max_abs_diff_log_z": max_dlogz_240x64_vs_320x80,
                "rms_diff_log_z": float(
                    np.sqrt(np.mean((ref_240_64["log_z_star"] - ref_check_320_80["log_z_star"]) ** 2))
                ),
                "D_L": _dl(
                    np.asarray(ref_240_64["log_z_star"], dtype=np.float64),
                    np.asarray(ref_check_320_80["log_z_star"], dtype=np.float64),
                ),
                "abs_diff_KL": dkl_240x64_vs_320x80,
                "abs_diff_w_A": dwA_240x64_vs_320x80,
            },
            "rows": rows,
        }
    return out


def compute_theoph_stage0_predictive_bands(
    tier: str = "bateman",
    mode: str = "pointwise",
    ref_dose: float = 4.58,
    num_t: int = 251,
    grid: str = "gl",
    data_dir: Path = DATA_DIR,
) -> Dict[str, Any]:
    """Compute Stage 0 posterior predictive concentration distributions bar_P_{Q*}(y | t, bar_D)
    and bar_P_{q_temp}(y | t, bar_D) across t in [0, 25] hr at reference dose bar_D = 4.58 mg/kg (§4.3).
    """
    import jax
    import jax.numpy as jnp

    ds = get_theoph_dataset(data_dir=data_dir)
    if grid.lower() == "gl":
        pre = _theoph_fine_grid_precompute(ds, tier=tier, mode=mode)
        ref = build_or_load_theoph_reference(tier=tier, mode=mode, grid="gl", data_dir=data_dir, pre=pre)
    else:
        pre = _theoph_grid_precompute(ds, tier=tier, mode=mode, n_gh=40)
        ref = build_or_load_theoph_reference(tier=tier, mode=mode, n_gh=40, grid="gh", data_dir=data_dir, pre=pre)

    t_grid = np.linspace(0.0, 25.0, num_t, dtype=np.float64)
    theta_grid_np = np.asarray(pre["theta_grid"], dtype=np.float64)
    sigma_obs = float(ds["sigma_obs"])
    gamma_mm = float(ds["gamma_mm"])
    tier_norm = tier.lower().replace("theoph_", "")

    if tier_norm == "bateman":
        t_j = jnp.asarray(t_grid, dtype=jnp.float64)

        @jax.jit
        def eval_c_curve(th):
            t1, t2, t3 = th[0], th[1], th[2]
            ka = jnp.exp(t1)
            ke = jnp.exp(t2)
            V = jnp.exp(t3)
            delta = ka - ke
            is_close = jnp.abs(t1 - t2) < 1e-5
            safe_delta = jnp.where(is_close, 1.0, delta)
            c_std = (ref_dose * ka / (V * safe_delta)) * (jnp.exp(-ke * t_j) - jnp.exp(-ka * t_j))
            kbar = 0.5 * (ka + ke)
            c_lim = (
                (ref_dose * ka * t_j / V)
                * jnp.exp(-kbar * t_j)
                * (1.0 - ((delta * delta) * (t_j * t_j)) / 24.0)
            )
            return jnp.where(is_close, c_lim, c_std)
    else:
        k_rk4 = 50
        dt = 25.0 / float(k_rk4)
        scaled_t = t_grid / dt
        idx_np = np.clip(np.floor(scaled_t).astype(np.int64), 0, k_rk4 - 1)
        u_np = scaled_t - idx_np.astype(np.float64)
        u2_np = u_np * u_np
        u3_np = u2_np * u_np
        idx_j = jnp.asarray(idx_np, dtype=jnp.int64)
        h00_j = jnp.asarray(2.0 * u3_np - 3.0 * u2_np + 1.0, dtype=jnp.float64)
        h10_j = jnp.asarray((u3_np - 2.0 * u2_np + u_np) * dt, dtype=jnp.float64)
        h01_j = jnp.asarray(-2.0 * u3_np + 3.0 * u2_np, dtype=jnp.float64)
        h11_j = jnp.asarray((u3_np - u2_np) * dt, dtype=jnp.float64)
        rk_steps = jnp.arange(k_rk4, dtype=jnp.float64)

        @jax.jit
        def eval_c_curve(th):
            ka = jnp.exp(th[0])
            ke = jnp.exp(th[1])
            V = jnp.exp(th[2])
            inflow = (ref_dose * ka) / V

            def rhs(t_val, c_val):
                c_pos = jnp.maximum(c_val, 0.0)
                return inflow * jnp.exp(-ka * t_val) - (ke * c_pos) / (1.0 + gamma_mm * c_pos)

            def step(c_curr, k_s):
                t_k = k_s * dt
                k1 = rhs(t_k, c_curr)
                k2 = rhs(t_k + 0.5 * dt, c_curr + 0.5 * dt * k1)
                k3 = rhs(t_k + 0.5 * dt, c_curr + 0.5 * dt * k2)
                k4 = rhs(t_k + dt, c_curr + dt * k3)
                c_next = c_curr + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
                return c_next, (c_curr, k1)

            c_fin, (c_h, d_h) = jax.lax.scan(step, jnp.float64(0.0), rk_steps)
            d_fin = rhs(jnp.float64(25.0), c_fin)
            c_g = jnp.concatenate([c_h, c_fin[None]], axis=0)
            d_g = jnp.concatenate([d_h, d_fin[None]], axis=0)
            return (
                h00_j * c_g[idx_j]
                + h10_j * d_g[idx_j]
                + h01_j * c_g[idx_j + 1]
                + h11_j * d_g[idx_j + 1]
            )

    vmap_curve = jax.jit(jax.vmap(eval_c_curve))
    M_quad = theta_grid_np.shape[0]
    C_curves = np.empty((M_quad, num_t), dtype=np.float64)
    chunk_size = 32000
    for start in range(0, M_quad, chunk_size):
        end = min(start + chunk_size, M_quad)
        th_c = jnp.asarray(theta_grid_np[start:end], dtype=jnp.float64)
        C_curves[start:end] = np.asarray(vmap_curve(th_c), dtype=np.float64)

    @jax.jit
    def _chunk_cdf(wq_c: jnp.ndarray, c_c: jnp.ndarray, mid_q: jnp.ndarray) -> jnp.ndarray:
        # mid_q: (Q, num_t), c_c: (chunk, num_t) -> diff: (Q, chunk, num_t)
        return jnp.sum(
            wq_c[None, :, None] * jax.scipy.special.ndtr((mid_q[:, None, :] - c_c[None, :, :]) / sigma_obs),
            axis=1,
        )

    def find_quantiles_chunked(wq_np: np.ndarray, q_levels_np: np.ndarray) -> np.ndarray:
        Q = len(q_levels_np)
        lo = np.full((Q, num_t), -5.0, dtype=np.float64)
        hi = np.full((Q, num_t), 35.0, dtype=np.float64)
        active = wq_np > 1e-12
        wq_act = wq_np[active]
        wq_act = wq_act / np.sum(wq_act)
        C_act = C_curves[active]
        M_act = C_act.shape[0]
        c_step = 32000
        for _ in range(42):
            mid = 0.5 * (lo + hi)
            mid_j = jnp.asarray(mid, dtype=jnp.float64)
            cdf_mid = np.zeros((Q, num_t), dtype=np.float64)
            for s in range(0, M_act, c_step):
                e = min(s + c_step, M_act)
                cdf_mid += np.asarray(
                    _chunk_cdf(
                        jnp.asarray(wq_act[s:e], dtype=jnp.float64),
                        jnp.asarray(C_act[s:e], dtype=jnp.float64),
                        mid_j,
                    ),
                    dtype=np.float64,
                )
            go_right = cdf_mid < q_levels_np[:, None]
            lo = np.where(go_right, mid, lo)
            hi = np.where(go_right, hi, mid)
        return 0.5 * (lo + hi)

    q_levels_np = np.array([0.05, 0.25, 0.50, 0.75, 0.95], dtype=np.float64)
    wq_star_np = np.asarray(ref["wq_star"], dtype=np.float64)
    wq_temp_np = np.asarray(ref["wq_temp"], dtype=np.float64)

    quants_star = find_quantiles_chunked(wq_star_np, q_levels_np)
    quants_temp = find_quantiles_chunked(wq_temp_np, q_levels_np)
    mean_star = wq_star_np @ C_curves
    mean_temp = wq_temp_np @ C_curves

    # Also compute noise-free structural curve C(t; theta, bar_D) 5%-95% quantiles under Q* and q_temp
    def weighted_empirical_quantiles(values_mt: np.ndarray, weights_m: np.ndarray, qs: Sequence[float]) -> np.ndarray:
        active = weights_m > 1e-12
        val_a = values_mt[active]
        w_a = weights_m[active]
        w_a = w_a / np.sum(w_a)
        out = np.zeros((len(qs), val_a.shape[1]), dtype=np.float64)
        for t_i in range(val_a.shape[1]):
            col = val_a[:, t_i]
            order = np.argsort(col)
            col_s = col[order]
            w_s = w_a[order]
            cdf_s = np.cumsum(w_s)
            cdf_s = cdf_s / cdf_s[-1]
            out[:, t_i] = np.interp(qs, cdf_s, col_s)
        return out

    struct_quants_star = weighted_empirical_quantiles(C_curves, wq_star_np, [0.05, 0.50, 0.95])
    struct_quants_temp = weighted_empirical_quantiles(C_curves, wq_temp_np, [0.05, 0.50, 0.95])

    # Two-Stage Gaussian fitted to the 12 subject NLS estimates (theoph_followup.md §5)
    from numpy.polynomial.hermite import hermgauss
    from scipy.special import ndtr as scipy_ndtr

    nls_key = "theta_nls_bateman" if tier_norm == "bateman" else "theta_nls_mm_ode"
    nls_12 = np.asarray(ds[nls_key], dtype=np.float64)  # (12, 3)
    mu_ts = np.mean(nls_12, axis=0)
    cov_ts = np.cov(nls_12, rowvar=False, ddof=1)
    cov_ts = 0.5 * (cov_ts + cov_ts.T) + 1e-10 * np.eye(3)
    std_ts = np.sqrt(np.diag(cov_ts))
    L_ts = np.linalg.cholesky(cov_ts)

    n_gh_ts = 20
    x_gh, w_gh = hermgauss(n_gh_ts)
    z_1d = np.sqrt(2.0) * x_gh
    w_1d = w_gh / np.sqrt(np.pi)
    w_1d = w_1d / np.sum(w_1d)
    g0, g1, g2 = np.meshgrid(z_1d, z_1d, z_1d, indexing="ij")
    z_ts_grid = np.stack([g0.reshape(-1), g1.reshape(-1), g2.reshape(-1)], axis=-1)
    th_ts = jnp.asarray(mu_ts[None, :] + z_ts_grid @ L_ts.T, dtype=jnp.float64)  # (8000, 3)
    w0, w1, w2 = np.meshgrid(w_1d, w_1d, w_1d, indexing="ij")
    wq_ts = (w0 * w1 * w2).reshape(-1)
    wq_ts = wq_ts / np.sum(wq_ts)
    wq_ts_j = jnp.asarray(wq_ts, dtype=jnp.float64)

    C_curves_ts = np.asarray(vmap_curve(th_ts), dtype=np.float64)  # (8000, num_t)
    C_curves_ts_j = jnp.asarray(C_curves_ts, dtype=jnp.float64)

    @jax.jit
    def find_quantiles_ts(q_levels_in: jnp.ndarray) -> jnp.ndarray:
        def bisect_q(q_target):
            lo = jnp.full((num_t,), -5.0, dtype=jnp.float64)
            hi = jnp.full((num_t,), 35.0, dtype=jnp.float64)

            def body(lh, _):
                l_c, h_c = lh
                mid = 0.5 * (l_c + h_c)
                cdf_mid = jnp.sum(
                    wq_ts_j[:, None]
                    * jax.scipy.special.ndtr((mid[None, :] - C_curves_ts_j) / sigma_obs),
                    axis=0,
                )
                go_right = cdf_mid < q_target
                return (jnp.where(go_right, mid, l_c), jnp.where(go_right, h_c, mid)), None

            (lo_f, hi_f), _ = jax.lax.scan(body, (lo, hi), None, length=45)
            return 0.5 * (lo_f + hi_f)

        return jax.vmap(bisect_q)(q_levels_in)

    q_levels_j = jnp.asarray(q_levels_np, dtype=jnp.float64)
    quants_ts = np.asarray(find_quantiles_ts(q_levels_j), dtype=np.float64)
    struct_quants_ts = weighted_empirical_quantiles(C_curves_ts, wq_ts, [0.05, 0.50, 0.95])
    mean_ts = np.asarray(wq_ts_j @ C_curves_ts_j, dtype=np.float64)
    w_ts_A = float(1.0 - scipy_ndtr((math.log(3.0) - float(mu_ts[0])) / float(std_ts[0])))

    # Evaluate empirical 90% coverage of Two-Stage Gaussian on the 120 clinical observations
    from pro_efp.models import TheophModel

    model_eval = TheophModel(ds, tier=tier_norm, mode="pointwise")
    c_pred_ts_obs = np.asarray(jax.jit(jax.vmap(model_eval.predict_conc))(th_ts), dtype=np.float64)  # (8000, 120)
    y_obs = np.asarray(ds["conc"], dtype=np.float64)
    cdf_ts_obs = scipy_ndtr((y_obs[None, :] - c_pred_ts_obs) / sigma_obs)  # (8000, 120)
    F_obs_ts = cdf_ts_obs.T @ wq_ts  # (120,)
    cov_90_ts = float(np.mean((F_obs_ts >= 0.05) & (F_obs_ts <= 0.95)))

    # Marginal CDF of theta_1 = log k_a on the 2,000-point grid for Q*, Tempered, and Two-Stage
    x_ka_grid = np.asarray(ref["w1_x_grid_0"], dtype=np.float64)
    F_ka_star = np.asarray(ref["F_star_grid_0"], dtype=np.float64)
    F_ka_temp = _theoph_gl_marginal_cdf_on_grid(ref["nodes_1d"][0], ref["p_ka_temp"], x_ka_grid)
    F_ka_ts = scipy_ndtr((x_ka_grid - float(mu_ts[0])) / float(std_ts[0]))

    return {
        "tier": tier_norm,
        "mode": ref["mode"],
        "ref_dose": float(ref_dose),
        "t_grid": t_grid,
        "C_curves": C_curves,
        "mean_star": mean_star,
        "q05_star": quants_star[0],
        "q25_star": quants_star[1],
        "q50_star": quants_star[2],
        "q75_star": quants_star[3],
        "q95_star": quants_star[4],
        "struct_q05_star": struct_quants_star[0],
        "struct_q50_star": struct_quants_star[1],
        "struct_q95_star": struct_quants_star[2],
        "mean_temp": mean_temp,
        "q05_temp": quants_temp[0],
        "q25_temp": quants_temp[1],
        "q50_temp": quants_temp[2],
        "q75_temp": quants_temp[3],
        "q95_temp": quants_temp[4],
        "struct_q05_temp": struct_quants_temp[0],
        "struct_q50_temp": struct_quants_temp[1],
        "struct_q95_temp": struct_quants_temp[2],
        "mean_ts": mean_ts,
        "q05_ts": quants_ts[0],
        "q25_ts": quants_ts[1],
        "q50_ts": quants_ts[2],
        "q75_ts": quants_ts[3],
        "q95_ts": quants_ts[4],
        "struct_q05_ts": struct_quants_ts[0],
        "struct_q50_ts": struct_quants_ts[1],
        "struct_q95_ts": struct_quants_ts[2],
        "mu_ts": mu_ts,
        "std_ts": std_ts,
        "w_ts_A": w_ts_A,
        "cov_90_ts": cov_90_ts,
        "x_ka_grid": x_ka_grid,
        "F_ka_star": F_ka_star,
        "F_ka_temp": F_ka_temp,
        "F_ka_ts": F_ka_ts,
    }


