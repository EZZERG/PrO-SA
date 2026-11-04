"""Exact quadrature and Monte Carlo metrics (MATH_BLUEPRINT.md §1.4, §8; PLAN_v2.md §1a, §3)."""

from __future__ import annotations

from typing import Any, Dict, Tuple
import math
import numpy as np
from scipy.special import logsumexp

from pro_efp.reference import (
    _exp1_grid_precompute,
    build_1d_cdf_spline_refined,
    exp1_nll_tilt_quadrature,
    exp1_tilt_quantities_from_log_z,
)


def bregman_div_np(z_prime: np.ndarray, z: np.ndarray) -> float:
    """D_L(z', z) = (1/n) sum_i [ z'_i / z_i - 1 - log(z'_i / z_i) ]."""
    log_ratio = np.log(z_prime) - np.log(z)
    return float(np.mean(np.expm1(log_ratio) - log_ratio))


def bregman_div_from_log_np(log_z_prime: np.ndarray, log_z: np.ndarray) -> float:
    """D_L(z', z) from log coordinates."""
    diff = log_z_prime - log_z
    return float(np.mean(np.expm1(diff) - diff))


def w1_ks_1d_tilt(
    grid: np.ndarray,
    q_density: np.ndarray,
    cdf_grid_ref: np.ndarray,
    cdf_star: np.ndarray,
    refinement: int = 20,
) -> Tuple[float, float]:
    """Compute W_1 and KS distances between a 1-D tilt density q_z and Q* on the 20x refined grid
    (MATH_BLUEPRINT.md §8).
    """
    if (grid.shape[0] - 1) * refinement + 1 == cdf_grid_ref.shape[0]:
        fine_grid, cdf_tilt = build_1d_cdf_spline_refined(grid, q_density, refinement=refinement)
    else:
        from scipy.interpolate import CubicSpline

        fine_grid = cdf_grid_ref
        N_fine = fine_grid.shape[0]
        cs = CubicSpline(grid, q_density, bc_type="natural")
        fine_density = np.maximum(cs(fine_grid), 0.0)
        h_f = float(fine_grid[1] - fine_grid[0])
        cdf_tilt = np.zeros(N_fine, dtype=np.float64)
        f0 = fine_density[0:-2:2]
        f1 = fine_density[1:-1:2]
        f2 = fine_density[2::2]
        panel_simpson = (h_f / 3.0) * (f0 + 4.0 * f1 + f2)
        cdf_tilt[2::2] = np.cumsum(panel_simpson)
        cdf_tilt[1:-1:2] = cdf_tilt[0:-2:2] + (h_f / 12.0) * (5.0 * f0 + 8.0 * f1 - f2)
        if cdf_tilt[-1] > 0.0:
            cdf_tilt = np.clip(cdf_tilt / cdf_tilt[-1], 0.0, 1.0)
    abs_diff = np.abs(cdf_tilt - cdf_star)
    ks = float(np.max(abs_diff))
    h = float(fine_grid[1] - fine_grid[0])
    # Composite Simpson on fine_grid
    w1 = float(
        (h / 3.0)
        * (
            abs_diff[0]
            + abs_diff[-1]
            + 4.0 * np.sum(abs_diff[1:-1:2])
            + 2.0 * np.sum(abs_diff[2:-1:2])
        )
    )
    return w1, ks


def w1_ks_1d_cloud(
    particles: np.ndarray,
    cdf_grid_ref: np.ndarray,
    cdf_star: np.ndarray,
) -> Tuple[float, float]:
    """Compute exact W_1 and KS distances between an empirical 1-D particle cloud
    and the reference CDF F* on the merged breakpoints (MATH_BLUEPRINT.md §8).
    """
    pts = np.sort(np.asarray(particles, dtype=np.float64).ravel())
    M = pts.shape[0]
    if M == 0:
        return float("nan"), float("nan")

    # Merge sorted cloud points and reference CDF grid points
    merged = np.union1d(pts, cdf_grid_ref)
    # Reference CDF interpolated onto merged breakpoints (0 below grid[0], 1 above grid[-1])
    F_ref = np.interp(merged, cdf_grid_ref, cdf_star, left=0.0, right=1.0)

    # Empirical CDF right-limits at merged[k]: F_emp_right[k] = #{pts <= merged[k]} / M
    counts_right = np.searchsorted(pts, merged, side="right")
    F_emp_right = counts_right.astype(np.float64) / float(M)
    # Empirical CDF left-limits at merged[k]: F_emp_left[k] = #{pts < merged[k]} / M
    counts_left = np.searchsorted(pts, merged, side="left")
    F_emp_left = counts_left.astype(np.float64) / float(M)

    ks = float(
        max(
            np.max(np.abs(F_emp_right - F_ref)),
            np.max(np.abs(F_emp_left - F_ref)),
        )
    )

    # Exact piecewise integral of |F_emp(x) - F_ref(x)| on each interval [merged[k], merged[k+1]]
    # On (merged[k], merged[k+1]), F_emp(x) is constant equal to F_emp_right[k], and F_ref(x) is linear
    dx = np.diff(merged)
    d0 = F_emp_right[:-1] - F_ref[:-1]
    d1 = F_emp_right[:-1] - F_ref[1:]
    same_sign = (d0 * d1) >= 0.0
    trap = 0.5 * (np.abs(d0) + np.abs(d1)) * dx
    # When d0 and d1 have opposite signs, integral of |linear| on [0, dx] is dx * (d0^2 + d1^2) / (2 * (|d0| + |d1|))
    denom = np.where(same_sign, 1.0, np.abs(d0) + np.abs(d1))
    cross = dx * (d0 * d0 + d1 * d1) / (2.0 * denom)
    w1 = float(np.sum(np.where(same_sign, trap, cross)))
    return w1, ks


def validate_w1_ks_gaussian() -> Dict[str, float]:
    """Validate 1-D W_1 and KS rules on a Gaussian test measure N(delta, 1) vs N(0, 1)
    with known exact W_1 = |delta| and known exact KS = 2 * Phi(|delta|/2) - 1 (MATH_BLUEPRINT.md §8).
    """
    from scipy.special import erf
    from pro_efp.reference import simpson_weights_1d

    delta = 0.7
    grid, _ = simpson_weights_1d(-15.0, 15.0, 6001)
    q0 = np.exp(-0.5 * grid * grid) / math.sqrt(2.0 * math.pi)
    q1 = np.exp(-0.5 * ((grid - delta) ** 2)) / math.sqrt(2.0 * math.pi)
    cdf_grid, cdf0 = build_1d_cdf_spline_refined(grid, q0, refinement=20)
    w1_tilt, ks_tilt = w1_ks_1d_tilt(grid, q1, cdf_grid, cdf0, refinement=20)

    exact_w1 = delta
    exact_ks = erf(delta / (2.0 * math.sqrt(2.0)))
    return {
        "w1_tilt": w1_tilt,
        "exact_w1": exact_w1,
        "w1_err": abs(w1_tilt - exact_w1),
        "ks_tilt": ks_tilt,
        "exact_ks": exact_ks,
        "ks_err": abs(ks_tilt - exact_ks),
    }


def exp1_evaluate_tilt_metrics(
    log_z: np.ndarray,
    ref: Dict[str, Any],
    ds: Dict[str, Any],
    pre: Dict[str, np.ndarray] | None = None,
) -> Dict[str, float]:
    """Compute exact quadrature metrics for an Exp. 1 tilt Q_z (MATH_BLUEPRINT.md §1.4, §8):
    V, w1, ks, nll, nll_ref, mode_weight_err, tilt_mass_A, S, kl_fwd, kl_rev, J_gap, G, G_bar, g_dec_rel_err.
    """
    grid = ref["grid"]
    w = ref["w"]
    w_A = ref["w_A"]
    x = ds["x"]
    s0 = float(ds["s0"])
    tau = float(ds["tau"])
    lam = float(ds["lam"])

    if pre is None:
        pre = _exp1_grid_precompute(grid, w, x, s0, tau)

    log_z_star = ref["log_z_star"]
    V = bregman_div_from_log_np(log_z, log_z_star)

    tilt_res = exp1_tilt_quantities_from_log_z(log_z, pre, lam, compute_cov=False)
    q_z = tilt_res["q"]
    log_q_z = tilt_res["log_q"]
    wq_z = tilt_res["wq"]
    log_mu_z = tilt_res["log_mu"]
    mu_z = tilt_res["mu"]
    A_eta_z = float(tilt_res["A_eta"])

    # Mode weight on A = {theta < 0} via dedicated half-line Simpson weights w_A
    tilt_mass_A = float(np.sum(w_A * q_z))
    w_star_A = float(ref["w_star_A"])
    mode_weight_err = abs(tilt_mass_A - w_star_A)

    # Exact W_1 and KS
    w1, ks = w1_ks_1d_tilt(grid, q_z, ref["cdf_grid"], ref["cdf_star"], refinement=20)

    # Exact held-out NLL by Gauss-Hermite quadrature
    nll = exp1_nll_tilt_quadrature(
        log_q_z, grid, pre["log_w"], s0, ref["gh_nodes"], ref["gh_weights"]
    )
    nll_ref = float(ref["nll_star"])

    # Exact KL(Q_z || Q*), KL(Q* || Q_z), J(Q_z) - J(Q*), S(z), and G(z) on the grid
    log_q_star = ref["log_q_star"]
    wq_star = np.exp(pre["log_w"] + log_q_star)

    kl_fwd = float(np.sum(wq_z * (log_q_z - log_q_star)))
    kl_rev = float(np.sum(wq_star * (log_q_star - log_q_z)))

    n = x.shape[0]
    eta_z = (lam / float(n)) * np.exp(-log_z)
    kl_z_pi = float(np.dot(eta_z, mu_z) - A_eta_z)
    L_mu_z = float(-np.mean(log_mu_z))
    J_z = float(lam * L_mu_z + kl_z_pi)
    J_star = float(ref["J_star"])
    J_gap = float(J_z - J_star)

    S = max(kl_fwd, kl_rev, J_gap)
    G_bar = bregman_div_from_log_np(log_mu_z, log_z)
    G = float(lam * G_bar)

    # Exact decomposition check (G-dec):
    # G(z) = KL(Q_z || Q*) + KL(Q* || Q_z) + lam D_L(mu(z), z*) + lam D_L(z*, z)
    d_mu_zstar = bregman_div_from_log_np(log_mu_z, log_z_star)
    d_zstar_z = bregman_div_from_log_np(log_z_star, log_z)
    rhs_g_dec = kl_fwd + kl_rev + lam * d_mu_zstar + lam * d_zstar_z
    g_dec_rel_err = abs(G - rhs_g_dec) / max(abs(G), 1e-30)

    return {
        "V": V,
        "w1": w1,
        "ks": ks,
        "nll": nll,
        "nll_ref": nll_ref,
        "nll_diff": nll - nll_ref,
        "tilt_mass_A": tilt_mass_A,
        "mode_weight_err": mode_weight_err,
        "kl_fwd": kl_fwd,
        "kl_rev": kl_rev,
        "J_gap": J_gap,
        "S": S,
        "G": G,
        "G_bar": G_bar,
        "gap_plugin": G_bar,
        "gap_se": 0.0,
        "g_dec_rel_err": g_dec_rel_err,
    }


def exp1_evaluate_cloud_metrics_batched(
    clouds: np.ndarray,
    log_z_clouds: np.ndarray,
    ref: Dict[str, Any],
    ds: Dict[str, Any],
) -> list[Dict[str, float]]:
    """Batch-evaluate Exp. 1 cloud metrics across seeds (PLAN_v2.md §1a: 'Scoring is batched over seeds').

    clouds: shape (S, M, 1) or (S, M) where S is number of seeds, M is number of pooled particles.
    log_z_clouds: shape (S, n) exported log-coordinates log(E_{hat Q}[Phi]).
    """
    pts = np.asarray(clouds, dtype=np.float64)
    if pts.ndim == 3:
        pts = pts[..., 0]  # (S, M)
    S_seeds, M = pts.shape
    s0 = float(ds["s0"])
    s0_sq = s0 * s0
    log_norm_phi = -0.5 * math.log(2.0 * math.pi * s0_sq)
    gh_nodes = ref["gh_nodes"]      # (G_gh,)
    gh_weights = ref["gh_weights"]  # (G_gh,)
    log_z_star = ref["log_z_star"]
    w_star_A = float(ref["w_star_A"])
    nll_ref = float(ref["nll_star"])
    cdf_grid = ref["cdf_grid"]
    cdf_star = ref["cdf_star"]

    # Batched NLL evaluation across all seeds in chunks over M particles if M is large
    # For each gh_node g, log p_hat_s(x_g) = logsumexp_m(log_phi(x_g | pts[s, m])) - log(M)
    G_gh = gh_nodes.shape[0]
    log_p_hat = np.full((S_seeds, G_gh), -np.inf, dtype=np.float64)
    chunk_m = 8192
    for start in range(0, M, chunk_m):
        end = min(start + chunk_m, M)
        # diff shape: (S, chunk, G_gh)
        diff = pts[:, start:end, None] - gh_nodes[None, None, :]
        lp_chunk = log_norm_phi - 0.5 * (diff * diff) / s0_sq
        lse_chunk = logsumexp(lp_chunk, axis=1)  # (S, G_gh)
        log_p_hat = np.logaddexp(log_p_hat, lse_chunk)
    log_p_hat = log_p_hat - math.log(float(M))
    nlls = -np.sum(log_p_hat * gh_weights[None, :], axis=1)  # (S,)

    results = []
    for s in range(S_seeds):
        V_s = bregman_div_from_log_np(log_z_clouds[s], log_z_star)
        w_hat_A = float(np.mean(pts[s] < 0.0))
        mode_err = abs(w_hat_A - w_star_A)
        w1_s, ks_s = w1_ks_1d_cloud(pts[s], cdf_grid, cdf_star)
        nll_s = float(nlls[s])
        results.append(
            {
                "V": V_s,
                "w1": w1_s,
                "ks": ks_s,
                "nll": nll_s,
                "nll_ref": nll_ref,
                "nll_diff": nll_s - nll_ref,
                "tilt_mass_A": float("nan"),
                "bank_frac_A": w_hat_A,
                "mode_weight_err": mode_err,
                "kl_fwd": float("nan"),
                "kl_rev": float("nan"),
                "J_gap": float("nan"),
                "S": float("nan"),
                "G": float("nan"),
                "G_bar": float("nan"),
                "gap_plugin": float("nan"),
                "gap_se": float("nan"),
            }
        )
    return results


# ---------------------------------------------------------------------------
# Experiment 2 metrics (d = 2 quadrature and d = 64 evaluation sampler / NLL)
# ---------------------------------------------------------------------------

def exp2_d2_evaluate_tilt_metrics_batched(
    log_z_batch: np.ndarray,
    ref: Dict[str, Any],
    ds: Dict[str, Any],
    num_pts: int = 525,
    chunk_rows: int = 175,
) -> list[Dict[str, Any]]:
    """Batch-evaluate Exp. 2 (d = 2) tilt metrics on GPU across B tilts (MATH_BLUEPRINT.md §7.1, §8).
    Uses the 525x525 rotated Simpson grid on [-21, 21]^2 (which agrees with 2101x2101 to < 1e-14
    on moments/marginals and 3.5e-15 on test-set NLL) for fast batched evaluation.
    """
    import jax
    import jax.numpy as jnp
    from pro_efp.reference import (
        exp2_d2_rotation_matrix,
        simpson_half_line_weights_1d,
        simpson_weights_1d,
    )

    B = log_z_batch.shape[0]
    X = ds["X"]
    y = ds["y"]
    X_test = ds["X_test"]
    y_test = ds["y_test"]
    sigma = float(ds["sigma"])
    tau = float(ds["tau"])
    lam = float(ds["lam"])
    n = y.shape[0]

    R = exp2_d2_rotation_matrix()
    X_rot = X @ R
    X_test_rot = X_test @ R

    log_z_star = ref["log_z_star"]
    z_star = ref["z_star"]
    w_star_A = float(ref["w_star_A"])
    J_star = float(ref["J_star"])
    nll_ref = float(ref["nll_star"])
    cdf_u_grid = ref["cdf_u_grid"]
    cdf_u1_star = ref["cdf_u1_star"]
    cdf_u2_star = ref["cdf_u2_star"]

    u_grid_np, w1_np = simpson_weights_1d(-21.0, 21.0, num_pts)
    w1_A_np = simpson_half_line_weights_1d(u_grid_np)
    with np.errstate(divide="ignore"):
        log_w1_np = np.log(w1_np)

    u1_chunks = jnp.asarray(u_grid_np.reshape(-1, chunk_rows), dtype=jnp.float64)
    w1_chunks = jnp.asarray(w1_np.reshape(-1, chunk_rows), dtype=jnp.float64)
    w1A_chunks = jnp.asarray(w1_A_np.reshape(-1, chunk_rows), dtype=jnp.float64)
    log_w1_chunks = jnp.asarray(log_w1_np.reshape(-1, chunk_rows), dtype=jnp.float64)

    u2_j = jnp.asarray(u_grid_np, dtype=jnp.float64)
    w2_j = jnp.asarray(w1_np, dtype=jnp.float64)
    log_w2_j = jnp.asarray(log_w1_np, dtype=jnp.float64)

    Xr = jnp.asarray(X_rot, dtype=jnp.float64)
    yj = jnp.asarray(y, dtype=jnp.float64)
    X_te = jnp.asarray(X_test_rot, dtype=jnp.float64)
    y_te = jnp.asarray(y_test, dtype=jnp.float64)
    sig2 = float(sigma * sigma)
    tau2 = float(tau * tau)
    c_phi = -0.5 * math.log(2.0 * math.pi * sig2)
    c_pri = -math.log(2.0 * math.pi * tau2)
    lz_star_j = jnp.asarray(log_z_star, dtype=jnp.float64)
    eta_star_j = (lam / float(n)) * jnp.exp(-lz_star_j)

    @jax.jit
    def _eval_single_tilt_grid(log_z):
        eta = (lam / float(n)) * jnp.exp(-log_z)

        def lse_body(acc, inputs):
            u1_c, lw1_c = inputs
            pred = u1_c[:, None, None] * Xr[None, :, 0] + u2_j[None, :, None] * Xr[None, :, 1]
            diff = yj[None, None, :] - pred
            phi = jnp.exp(c_phi - 0.5 * (diff * diff) / sig2)
            lpri = c_pri - 0.5 * (u1_c[:, None] ** 2 + u2_j[None, :] ** 2) / tau2
            ell = lpri + jnp.einsum("ijk,k->ij", phi, eta)
            lw = lw1_c[:, None] + log_w2_j[None, :]
            return jnp.logaddexp(acc, jax.nn.logsumexp(lw + ell)), None

        lse, _ = jax.lax.scan(
            lse_body, jnp.array(-jnp.inf, dtype=jnp.float64), (u1_chunks, log_w1_chunks)
        )

        def pass2_body(carry, inputs):
            lmu_acc, qu2_acc, wA_acc = carry
            u1_c, w1_c, w1A_c, lw1_c = inputs
            pred = u1_c[:, None, None] * Xr[None, :, 0] + u2_j[None, :, None] * Xr[None, :, 1]
            diff = yj[None, None, :] - pred
            log_phi = c_phi - 0.5 * (diff * diff) / sig2
            phi = jnp.exp(log_phi)
            lpri = c_pri - 0.5 * (u1_c[:, None] ** 2 + u2_j[None, :] ** 2) / tau2
            ell = lpri + jnp.einsum("ijk,k->ij", phi, eta)
            lw = lw1_c[:, None] + log_w2_j[None, :]
            log_wq = lw + ell - lse
            q_c = jnp.exp(ell - lse)
            qu1_c = jnp.sum(q_c * w2_j[None, :], axis=1)
            qu2_c = jnp.sum(q_c * w1_c[:, None], axis=0)
            wA_c = jnp.sum(w1A_c * qu1_c)
            lmu_c = jax.nn.logsumexp(log_wq[:, :, None] + log_phi, axis=(0, 1))
            return (jnp.logaddexp(lmu_acc, lmu_c), qu2_acc + qu2_c, wA_acc + wA_c), (qu1_c, log_wq)

        init2 = (
            jnp.full(n, -jnp.inf, dtype=jnp.float64),
            jnp.zeros(num_pts, dtype=jnp.float64),
            jnp.array(0.0, dtype=jnp.float64),
        )
        (log_mu, q_u2, w_A), (qu1_chunks, lwq_chunks) = jax.lax.scan(
            pass2_body, init2, (u1_chunks, w1_chunks, w1A_chunks, log_w1_chunks)
        )
        q_u1 = qu1_chunks.reshape(-1)
        lwq_grid = lwq_chunks.reshape(num_pts, num_pts)
        return lse, log_mu, q_u1, q_u2, w_A, lwq_grid

    # Also compute A_eta_star on the exact same 525x525 grid so KL(Q_z || Q*) and KL(Q* || Q_z)
    # are exact non-negative divergences on the same discrete measure
    lse_star_525, lmu_star_525, _, _, _, _ = _eval_single_tilt_grid(lz_star_j)
    A_eta_star_grid = float(lse_star_525)
    mu_star_grid = np.exp(np.asarray(lmu_star_525, dtype=np.float64))
    eta_star_np = np.asarray(eta_star_j, dtype=np.float64)

    @jax.jit
    def _batch_tilts_and_nll(lz_b):
        lse_b, lmu_b, qu1_b, qu2_b, wA_b, lwq_b = jax.vmap(_eval_single_tilt_grid)(lz_b)

        # Row-scan over u1 for test NLL across all B tilts in chunks of 500 test points
        u1_j = jnp.asarray(u_grid_np, dtype=jnp.float64)
        lwq_r_b = jnp.swapaxes(lwq_b, 0, 1)  # (num_pts, B, num_pts)

        def nll_for_test_chunk(x_c, y_c):
            def row_body(lp_acc, inputs):
                u1_r, lwq_r = inputs  # u1_r: (), lwq_r: (B, num_pts)
                diff = (y_c[:, None] - x_c[:, 0:1] * u1_r) - x_c[:, 1:2] * u2_j[None, :]  # (C_te, num_pts)
                lp = c_phi - 0.5 * (diff * diff) / sig2  # (C_te, num_pts)
                lse_r = jax.nn.logsumexp(lwq_r[:, None, :] + lp[None, :, :], axis=2)  # (B, C_te)
                return jnp.logaddexp(lp_acc, lse_r), None

            init_lp = jnp.full((lz_b.shape[0], y_c.shape[0]), -jnp.inf, dtype=jnp.float64)
            lp_chunk, _ = jax.lax.scan(row_body, init_lp, (u1_j, lwq_r_b))
            return jnp.sum(lp_chunk, axis=1)  # (B,)

        # 10 chunks of 500 test points = 5000 test points
        x_te_chunks = X_te.reshape(10, 500, 2)
        y_te_chunks = y_te.reshape(10, 500)
        lp_sums, _ = jax.lax.scan(
            lambda acc, xy: (acc + nll_for_test_chunk(xy[0], xy[1]), None),
            jnp.zeros(lz_b.shape[0], dtype=jnp.float64),
            (x_te_chunks, y_te_chunks),
        )
        nll_b = -lp_sums / float(y_te.shape[0])
        return lse_b, lmu_b, qu1_b, qu2_b, wA_b, nll_b

    # Process in batches of at most 25 tilts
    batch_size = 25
    A_eta_list, lmu_list, qu1_list, qu2_list, wA_list, nll_list = [], [], [], [], [], []
    for start in range(0, B, batch_size):
        end = min(start + batch_size, B)
        lz_c = jnp.asarray(log_z_batch[start:end], dtype=jnp.float64)
        lse_c, lmu_c, qu1_c, qu2_c, wA_c, nll_c = _batch_tilts_and_nll(lz_c)
        A_eta_list.append(np.asarray(lse_c))
        lmu_list.append(np.asarray(lmu_c))
        qu1_list.append(np.asarray(qu1_c))
        qu2_list.append(np.asarray(qu2_c))
        wA_list.append(np.asarray(wA_c))
        nll_list.append(np.asarray(nll_c))

    A_eta_all = np.concatenate(A_eta_list, axis=0)
    log_mu_all = np.concatenate(lmu_list, axis=0)
    qu1_all = np.concatenate(qu1_list, axis=0)
    qu2_all = np.concatenate(qu2_list, axis=0)
    wA_all = np.concatenate(wA_list, axis=0)
    nll_all = np.concatenate(nll_list, axis=0)

    results = []
    for b_i in range(B):
        lz = log_z_batch[b_i]
        V_b = bregman_div_from_log_np(lz, log_z_star)
        tmA = float(wA_all[b_i])
        mode_err = abs(tmA - w_star_A)

        w1_u1, ks_u1 = w1_ks_1d_tilt(u_grid_np, qu1_all[b_i], cdf_u_grid, cdf_u1_star, refinement=20)
        w1_u2, ks_u2 = w1_ks_1d_tilt(u_grid_np, qu2_all[b_i], cdf_u_grid, cdf_u2_star, refinement=20)
        w1_max = max(w1_u1, w1_u2)
        ks_max = max(ks_u1, ks_u2)

        lmu = log_mu_all[b_i]
        mu = np.exp(lmu)
        eta_z = (lam / float(n)) * np.exp(-lz)
        A_eta_z = float(A_eta_all[b_i])

        kl_z_pi = float(np.dot(eta_z, mu) - A_eta_z)
        L_mu_z = float(-np.mean(lmu))
        J_z = float(lam * L_mu_z + kl_z_pi)
        J_gap = max(0.0, float(J_z - J_star))
        kl_fwd = max(0.0, float(np.dot(eta_z - eta_star_np, mu) - (A_eta_z - A_eta_star_grid)))
        kl_rev = max(0.0, float(np.dot(eta_star_np - eta_z, mu_star_grid) - (A_eta_star_grid - A_eta_z)))
        S_val = max(kl_fwd, kl_rev, J_gap)
        G_bar = bregman_div_from_log_np(lmu, lz)
        G_val = float(lam * G_bar)
        nll_val = float(nll_all[b_i])

        results.append(
            {
                "V": V_b,
                "w1": w1_max,
                "ks": ks_max,
                "w1_u1": w1_u1,
                "ks_u1": ks_u1,
                "w1_u2": w1_u2,
                "ks_u2": ks_u2,
                "nll": nll_val,
                "nll_ref": nll_ref,
                "nll_diff": nll_val - nll_ref,
                "tilt_mass_A": tmA,
                "mode_weight_err": mode_err,
                "kl_fwd": kl_fwd,
                "kl_rev": kl_rev,
                "J_gap": J_gap,
                "S": S_val,
                "G": G_val,
                "G_bar": G_bar,
                "gap_plugin": G_bar,
                "gap_se": 0.0,
                "gap_prod": G_bar,
            }
        )
    return results


def exp2_d2_evaluate_cloud_metrics_batched(
    clouds: np.ndarray,
    log_z_clouds: np.ndarray,
    ref: Dict[str, Any],
    ds: Dict[str, Any],
) -> list[Dict[str, Any]]:
    """Batch-evaluate Exp. 2 (d = 2) cloud metrics across seeds (MATH_BLUEPRINT.md §8)."""
    import jax
    import jax.numpy as jnp
    from pro_efp.reference import exp2_d2_rotation_matrix

    pts = np.asarray(clouds, dtype=np.float64)
    S_seeds, M, _ = pts.shape
    R = exp2_d2_rotation_matrix()
    u_pts = pts @ R  # (S, M, 2) where u_1 = v_2^T theta, u_2 = w_2^T theta

    log_z_star = ref["log_z_star"]
    w_star_A = float(ref["w_star_A"])
    nll_ref = float(ref["nll_star"])
    cdf_u_grid = ref["cdf_u_grid"]
    cdf_u1_star = ref["cdf_u1_star"]
    cdf_u2_star = ref["cdf_u2_star"]

    X_test = jnp.asarray(ds["X_test"], dtype=jnp.float64)
    y_test = jnp.asarray(ds["y_test"], dtype=jnp.float64)
    sigma = float(ds["sigma"])
    sig2 = sigma * sigma
    c_phi = -0.5 * math.log(2.0 * math.pi * sig2)
    n_test = y_test.shape[0]

    @jax.jit
    def _cloud_chunk_lse(th_c):
        # th_c: (S, C_m, 2), X_test: (5000, 2) -> pred: (S, C_m, 5000)
        pred = jnp.einsum("smd,kd->smk", th_c, X_test)
        diff = y_test[None, None, :] - pred
        lp = c_phi - 0.5 * (diff * diff) / sig2
        return jax.nn.logsumexp(lp, axis=1)

    log_p_hat = np.full((S_seeds, n_test), -np.inf, dtype=np.float64)
    chunk_m = 512
    for start in range(0, M, chunk_m):
        end = min(start + chunk_m, M)
        th_c = jnp.asarray(pts[:, start:end, :], dtype=jnp.float64)
        lse_c = np.asarray(_cloud_chunk_lse(th_c))
        log_p_hat = np.logaddexp(log_p_hat, lse_c)
    log_p_hat = log_p_hat - math.log(float(M))
    nlls = -np.mean(log_p_hat, axis=1)

    results = []
    for s in range(S_seeds):
        V_s = bregman_div_from_log_np(log_z_clouds[s], log_z_star)
        u1_s = u_pts[s, :, 0]
        u2_s = u_pts[s, :, 1]
        w_hat_A = float(np.mean(u1_s < 0.0))
        mode_err = abs(w_hat_A - w_star_A)
        w1_u1, ks_u1 = w1_ks_1d_cloud(u1_s, cdf_u_grid, cdf_u1_star)
        w1_u2, ks_u2 = w1_ks_1d_cloud(u2_s, cdf_u_grid, cdf_u2_star)
        w1_max = max(w1_u1, w1_u2)
        ks_max = max(ks_u1, ks_u2)
        nll_s = float(nlls[s])
        results.append(
            {
                "V": V_s,
                "w1": w1_max,
                "ks": ks_max,
                "w1_u1": w1_u1,
                "ks_u1": ks_u1,
                "w1_u2": w1_u2,
                "ks_u2": ks_u2,
                "nll": nll_s,
                "nll_ref": nll_ref,
                "nll_diff": nll_s - nll_ref,
                "tilt_mass_A": float("nan"),
                "bank_frac_A": w_hat_A,
                "mode_weight_err": mode_err,
                "kl_fwd": float("nan"),
                "kl_rev": float("nan"),
                "J_gap": float("nan"),
                "S": float("nan"),
                "G": float("nan"),
                "G_bar": float("nan"),
                "gap_plugin": float("nan"),
                "gap_se": float("nan"),
                "gap_prod": float("nan"),
            }
        )
    return results


def exp2_evaluate_cloud_nll_and_mode_batched(
    clouds: np.ndarray,
    ds: Dict[str, Any],
    model_type: str = "gaussian",
) -> Tuple[np.ndarray, np.ndarray]:
    """Batch-evaluate held-out test NLL and mode fraction in A = {v_d^T theta < 0}
    for particle clouds of shape (S, M, d) in Experiment 2 (gaussian or logistic).
    Returns (nlls, mode_fracs_A) each of shape (S,).
    """
    import jax
    import jax.numpy as jnp

    pts = np.asarray(clouds, dtype=np.float64)
    S_seeds, M, d = pts.shape
    v_d = np.asarray(ds["v_d"], dtype=np.float64)
    proj = pts @ v_d  # (S, M)
    mode_fracs_A = np.mean(proj < 0.0, axis=1)

    X_test = jnp.asarray(ds["X_test"], dtype=jnp.float64)
    y_test = jnp.asarray(ds["y_test"], dtype=jnp.float64)
    n_test = y_test.shape[0]

    if model_type == "gaussian":
        sigma = float(ds["sigma"])
        sig2 = sigma * sigma
        c_phi = -0.5 * math.log(2.0 * math.pi * sig2)

        @jax.jit
        def _chunk_lse(th_c):
            pred = jnp.einsum("smd,kd->smk", th_c, X_test)
            diff = y_test[None, None, :] - pred
            lp = c_phi - 0.5 * (diff * diff) / sig2
            return jax.nn.logsumexp(lp, axis=1)
    elif model_type == "logistic":
        signs = 2.0 * y_test - 1.0  # (n_test,)

        @jax.jit
        def _chunk_lse(th_c):
            pred = jnp.einsum("smd,kd->smk", th_c, X_test)
            lp = -jax.nn.softplus(-signs[None, None, :] * pred)
            return jax.nn.logsumexp(lp, axis=1)
    else:
        raise ValueError(f"Unknown model_type: {model_type}")

    log_p_hat = np.full((S_seeds, n_test), -np.inf, dtype=np.float64)
    chunk_m = 512
    for start in range(0, M, chunk_m):
        end = min(start + chunk_m, M)
        th_c = jnp.asarray(pts[:, start:end, :], dtype=jnp.float64)
        lse_c = np.asarray(_chunk_lse(th_c))
        log_p_hat = np.logaddexp(log_p_hat, lse_c)
    log_p_hat = log_p_hat - math.log(float(M))
    nlls = -np.mean(log_p_hat, axis=1)
    return nlls, mode_fracs_A


def exp2_d64_evaluate_frozen_z_batched(
    log_z_batch: np.ndarray,
    eval_keys: Any,
    model: Any,
    ds: Dict[str, Any],
    model_type: str = "gaussian",
    p_J: float = 0.2,
    K_ev: int = 8,
    B_ev: int = 1000,
    M_ev: int = 8192,
    init_step: float = 0.1,
) -> list[Dict[str, Any]]:
    """Run the Section 2.9 evaluation sampler (K_ev=8, B_ev=1000, M_ev=8192 -> M=2^16 draws) across a batch of S
    frozen coordinates log_z_batch (shape (S, n)) at d = 64, and compute:
      - held-out test NLL on the 5,000 test pairs
      - mode weight Q_z(A) on A = {v_d^T theta < 0}
      - plug-in gap hat_G_bar(z) = D_L(hat_mu, z), hat_G(z) = lam * hat_G_bar(z)
      - between-chain jackknife standard error gap_se
      - unbiased two-panel product-form gap hat_G_bar_prod(z) = 0.5 (hat_mu_A - z)^T H(z) (hat_mu_B - z)
      - evaluation full-data evaluations eval_cost (logged separately from method cost)
    (MATH_BLUEPRINT.md §2.9, §8).
    """
    import jax
    import jax.numpy as jnp
    from pro_efp.methods import _SCAN_CACHE, make_evaluation_sampler_fn

    vmap_key = ("vmap_eval_sampler", id(model), "ghmc_mix", K_ev, B_ev, M_ev, p_J, init_step, 5, 0.9)
    if vmap_key in _SCAN_CACHE:
        vmap_eval_fn = _SCAN_CACHE[vmap_key]
    else:
        eval_fn = make_evaluation_sampler_fn(
            model=model,
            kernel_type="ghmc_mix",
            K_ev=K_ev,
            B_ev=B_ev,
            M_ev=M_ev,
            p_J=p_J,
            init_step=init_step,
            ghmc_L_f=5,
            ghmc_rho=0.9,
        )
        vmap_eval_fn = jax.jit(jax.vmap(eval_fn, in_axes=(0, 0)))
        _SCAN_CACHE[vmap_key] = vmap_eval_fn

    lz_j = jnp.asarray(log_z_batch, dtype=jnp.float64)
    draws_j, log_phis_j, evals_j = vmap_eval_fn(eval_keys, lz_j)

    S_seeds = log_z_batch.shape[0]
    d = int(ds["d"])
    n = int(ds["n"])
    lam = float(ds["lam"])

    draws_flat = np.asarray(draws_j, dtype=np.float64).reshape(S_seeds, K_ev * M_ev, d)
    nlls, tilt_mass_A = exp2_evaluate_cloud_nll_and_mode_batched(
        draws_flat, ds, model_type=model_type
    )

    # Compute per-chain log feature means: (S, K_ev, n)
    lphi_np = np.asarray(log_phis_j, dtype=np.float64)
    log_mu_chains = logsumexp(lphi_np, axis=2) - math.log(float(M_ev))  # (S, K_ev, n)
    log_mu_hat = logsumexp(log_mu_chains, axis=1) - math.log(float(K_ev))  # (S, n)

    half_K = K_ev // 2
    log_mu_A = logsumexp(log_mu_chains[:, :half_K, :], axis=1) - math.log(float(half_K))
    log_mu_B = logsumexp(log_mu_chains[:, half_K:, :], axis=1) - math.log(float(K_ev - half_K))
    evals_np = np.asarray(evals_j, dtype=np.int64)

    results = []
    for s in range(S_seeds):
        lz = log_z_batch[s]
        z = np.exp(lz)
        lmu_s = log_mu_hat[s]
        gap_plugin = bregman_div_from_log_np(lmu_s, lz)
        G_val = float(lam * gap_plugin)

        # Jackknife standard error across the K_ev chains
        jk_vals = np.empty(K_ev, dtype=np.float64)
        for k in range(K_ev):
            mask = np.arange(K_ev) != k
            lmu_loo = logsumexp(log_mu_chains[s, mask, :], axis=0) - math.log(float(K_ev - 1))
            jk_vals[k] = bregman_div_from_log_np(lmu_loo, lz)
        jk_mean = float(np.mean(jk_vals))
        gap_se = float(math.sqrt(((K_ev - 1.0) / float(K_ev)) * np.sum((jk_vals - jk_mean) ** 2)))

        # Two-panel product estimator (EFP eq. 40): 0.5 (mu_A - z)^T H(z) (mu_B - z)
        mu_A = np.exp(log_mu_A[s])
        mu_B = np.exp(log_mu_B[s])
        gap_prod = float(0.5 * np.mean(((mu_A - z) / z) * ((mu_B - z) / z)))

        results.append(
            {
                "nll": float(nlls[s]),
                "tilt_mass_A": float(tilt_mass_A[s]),
                "G": G_val,
                "G_bar": gap_plugin,
                "gap_plugin": gap_plugin,
                "gap_se": gap_se,
                "gap_prod": gap_prod,
                "eval_cost": int(evals_np[s]),
            }
        )
    return results



def estimate_gap_from_chains(
    chain_log_phis: np.ndarray,
    log_z: np.ndarray,
) -> Dict[str, float]:
    """Compute plug-in estimated gap hat_bar_G(z) = D_L(hat_mu, z), its Monte Carlo s.e.
    across chains, and the unbiased split-panel product estimator (MATH_BLUEPRINT.md §8, EFP eq. 40).

    chain_log_phis: shape (K_ev, M_ev, n), log Phi_i(theta) for K_ev independent evaluation chains.
    log_z: shape (n,).
    """
    K_ev, M_ev, n = chain_log_phis.shape
    # Mean per chain in log space: (K_ev, n)
    log_mu_chains = logsumexp(chain_log_phis, axis=1) - math.log(float(M_ev))
    # Overall mean in log space: (n,)
    log_mu_all = logsumexp(log_mu_chains, axis=0) - math.log(float(K_ev))

    gap_plugin = bregman_div_from_log_np(log_mu_all, log_z)

    # Jackknife / leave-one-chain-out standard error on D_L(hat_mu, z) + per-chain s.e.
    chain_gaps = np.array(
        [bregman_div_from_log_np(log_mu_chains[k], log_z) for k in range(K_ev)],
        dtype=np.float64,
    )
    gap_se = float(np.std(chain_gaps, ddof=1) / math.sqrt(float(K_ev)))

    # Product form (1/2)(hat_mu_A - z)^T H(z) (hat_mu_B - z) from two independent chain panels
    half = K_ev // 2
    log_mu_A = logsumexp(log_mu_chains[:half], axis=0) - math.log(float(half))
    log_mu_B = logsumexp(log_mu_chains[half:], axis=0) - math.log(float(K_ev - half))
    rel_A = np.expm1(log_mu_A - log_z)  # (hat_mu_A - z) / z
    rel_B = np.expm1(log_mu_B - log_z)  # (hat_mu_B - z) / z
    gap_prod = float(0.5 * np.mean(rel_A * rel_B))

    return {
        "gap_plugin": gap_plugin,
        "gap_se": gap_se,
        "gap_prod": gap_prod,
        "between_chain_std": float(np.std(chain_gaps, ddof=1)),
    }


# ---------------------------------------------------------------------------
# Experiment 3: Batched 2-D quadrature tilt and cloud metrics (§8, PLAN_v2 §6)
# ---------------------------------------------------------------------------

def _row_cum_simpson_batch(nu_row: np.ndarray, f_rows: np.ndarray) -> np.ndarray:
    """Vectorised cumulative Simpson integral along a 1-D piecewise-Simpson row for a batch of densities.
    nu_row: (M,), f_rows: (B, M) -> returns (B, M).
    """
    B, M = f_rows.shape
    h = (nu_row[1:-1:2] - nu_row[0:-2:2])[None, :]  # (1, K)
    f0 = f_rows[:, 0:-2:2]
    f1 = f_rows[:, 1:-1:2]
    f2 = f_rows[:, 2::2]
    panel = (h / 3.0) * (f0 + 4.0 * f1 + f2)
    out = np.zeros((B, M), dtype=np.float64)
    out[:, 2::2] = np.cumsum(panel, axis=1)
    out[:, 1:-1:2] = out[:, 0:-2:2] + (h / 12.0) * (5.0 * f0 + 8.0 * f1 - f2)
    return out


def exp3_evaluate_tilt_metrics_batched(
    log_z_batch: np.ndarray,
    ref: Dict[str, Any],
    ds: Dict[str, Any],
    pre: Dict[str, Any],
) -> list[Dict[str, float]]:
    """Batch-evaluate exact 2-D quadrature metrics for a batch of Exp. 3 tilts Q_z
    (HANDOVER.md §4: 'Scoring on multi-million-node grids must be batched over seeds').

    log_z_batch: shape (B, n) where B is number of (seed, checkpoint) tilts.
    Returns list of B metric dicts.
    """
    import jax
    import jax.numpy as jnp

    B = log_z_batch.shape[0]
    lam = float(ds["lam"])
    n = int(ds["y"].shape[0])
    log_z_star = ref["log_z_star"]
    w_star_A = float(ref["w_star_A"])
    nll_ref = float(ref["nll_star"])
    J_star = float(ref["J_star"])
    log_q_star = ref["log_q_star"]

    log_Phi_g = jnp.asarray(pre["log_Phi"], dtype=jnp.float64)     # (G, n)
    log_w_g = jnp.asarray(pre["log_w"], dtype=jnp.float64)         # (G,)
    w_A_g = jnp.asarray(pre["w_A"], dtype=jnp.float64)             # (G,)
    log_prior_g = jnp.asarray(pre["log_prior"], dtype=jnp.float64) # (G,)
    log_q_star_g = jnp.asarray(log_q_star, dtype=jnp.float64)      # (G,)
    wq_star_g = jnp.exp(log_w_g + log_q_star_g)                    # (G,)
    floor_mask_g = jnp.asarray(pre["row_idx"] == 0)                # (G,)

    @jax.jit
    def _eval_one_tilt_grid(lz):
        ratios = jnp.exp(log_Phi_g - lz[None, :])
        ell = log_prior_g + (lam / float(n)) * jnp.sum(ratios, axis=1)
        A_eta = jax.nn.logsumexp(log_w_g + ell)
        log_q = ell - A_eta
        q = jnp.exp(log_q)
        log_wq = log_w_g + log_q
        wq = jnp.exp(log_wq)
        log_mu = jax.nn.logsumexp(log_wq[:, None] + log_Phi_g, axis=0)
        tilt_mass_A = jnp.sum(w_A_g * q)
        var_floor_mass = jnp.sum(jnp.where(floor_mask_g, wq, 0.0))
        kl_fwd = jnp.sum(wq * (log_q - log_q_star_g))
        kl_rev = jnp.sum(wq_star_g * (log_q_star_g - log_q))
        return A_eta, log_q, q, log_wq, log_mu, tilt_mass_A, var_floor_mass, kl_fwd, kl_rev

    # Evaluate in chunks of up to 10 tilts at a time to bound GPU memory
    A_eta_list, q_list, log_wq_list, log_mu_list = [], [], [], []
    tmA_list, vfm_list, klf_list, klr_list = [], [], [], []
    batch_fn = jax.jit(jax.vmap(_eval_one_tilt_grid))
    chunk_b = 10
    for b_start in range(0, B, chunk_b):
        b_end = min(b_start + chunk_b, B)
        lz_c = jnp.asarray(log_z_batch[b_start:b_end], dtype=jnp.float64)
        A_c, _, q_c, lwq_c, lmu_c, tmA_c, vfm_c, klf_c, klr_c = batch_fn(lz_c)
        A_eta_list.append(np.asarray(A_c))
        q_list.append(np.asarray(q_c))
        log_wq_list.append(np.asarray(lwq_c))
        log_mu_list.append(np.asarray(lmu_c))
        tmA_list.append(np.asarray(tmA_c))
        vfm_list.append(np.asarray(vfm_c))
        klf_list.append(np.asarray(klf_c))
        klr_list.append(np.asarray(klr_c))

    A_eta_all = np.concatenate(A_eta_list, axis=0)
    q_all = np.concatenate(q_list, axis=0)          # (B, G)
    log_wq_all = np.concatenate(log_wq_list, axis=0) # (B, G)
    log_mu_all = np.concatenate(log_mu_list, axis=0) # (B, n)
    tmA_all = np.concatenate(tmA_list, axis=0)
    vfm_all = np.concatenate(vfm_list, axis=0)
    klf_all = np.concatenate(klf_list, axis=0)
    klr_all = np.concatenate(klr_list, axis=0)

    # Batched NLL evaluation across all B tilts simultaneously!
    # Per-node log_phi_x(x_c, theta_g) is computed ONCE per x-chunk and shared across all B tilts.
    gl_nodes = ref["gl_nodes"]
    gl_weights = ref["gl_weights"]
    nu_g = jnp.asarray(pre["nu"], dtype=jnp.float64)
    s_g = jnp.asarray(pre["s"], dtype=jnp.float64)
    inv_v_g = jnp.exp(-s_g)
    log_wq_j = jnp.asarray(log_wq_all, dtype=jnp.float64)  # (B, G)

    @jax.jit
    def _eval_nll_x_chunk(x_chunk):
        # x_chunk: (C,) -> log_phi_x: (C, G)
        diff = x_chunk[:, None] - nu_g[None, :]
        log_phi_x = -0.5 * math.log(2.0 * math.pi) - 0.5 * s_g[None, :] - 0.5 * (diff ** 2) * inv_v_g[None, :]
        # Combine with log_wq_j: (B, 1, G) + (1, C, G) -> logsumexp over G -> (B, C)
        return jax.nn.logsumexp(log_wq_j[:, None, :] + log_phi_x[None, :, :], axis=2)

    M_x = len(gl_nodes)
    chunk_x = 128
    x_g = jnp.asarray(gl_nodes, dtype=jnp.float64)
    log_p_x_chunks = []
    for x_start in range(0, M_x, chunk_x):
        x_end = min(x_start + chunk_x, M_x)
        xc = x_g[x_start:x_end]
        if len(xc) < chunk_x:
            pad = jnp.zeros(chunk_x - len(xc), dtype=jnp.float64)
            out_xc = np.asarray(_eval_nll_x_chunk(jnp.concatenate([xc, pad])))[:, : len(xc)]
        else:
            out_xc = np.asarray(_eval_nll_x_chunk(xc))
        log_p_x_chunks.append(out_xc)
    log_p_x_all = np.concatenate(log_p_x_chunks, axis=1)  # (B, M_x)
    nlls = -np.sum(log_p_x_all * gl_weights[None, :], axis=1)  # (B,)

    # Batched marginal CDFs for nu and s across all B tilts
    nu_cdf_grid = ref["nu_cdf_grid"]
    nu_cdf_weights = ref["nu_cdf_weights"]
    cdf_nu_star = ref["cdf_nu_star"]
    s_cdf_grid = ref["s_cdf_grid"]
    cdf_s_star = ref["cdf_s_star"]
    s_grid = pre["s_grid"]
    w_s = pre["w_s"]
    w_nu = pre["w_nu"]
    nu_nodes = pre["nu"]
    row_slices = pre["row_slices"]
    num_s = len(s_grid)

    q_s_marginals = np.empty((B, num_s), dtype=np.float64)
    cdf_nu_batch = np.zeros((B, len(nu_cdf_grid)), dtype=np.float64)

    for r_i in range(num_s):
        start, end = row_slices[r_i]
        nu_row = nu_nodes[start:end]
        q_rows = q_all[:, start:end]  # (B, M_r)
        w_nu_row = w_nu[start:end]
        q_s_marginals[:, r_i] = q_rows @ w_nu_row
        cs_rows = _row_cum_simpson_batch(nu_row, q_rows)  # (B, M_r)
        for b_i in range(B):
            cdf_nu_batch[b_i] += w_s[r_i] * np.interp(nu_cdf_grid, nu_row, cs_rows[b_i])

    end_vals = cdf_nu_batch[:, -1:]
    cdf_nu_batch = np.where(end_vals > 0.0, np.clip(cdf_nu_batch / end_vals, 0.0, 1.0), 0.0)

    results = []
    for b_i in range(B):
        lz = log_z_batch[b_i]
        V_b = bregman_div_from_log_np(lz, log_z_star)
        tmA = float(tmA_all[b_i])
        vfm = float(vfm_all[b_i])
        truncated = bool(vfm > 0.5)
        mode_err = abs(tmA - w_star_A)

        abs_diff_nu = np.abs(cdf_nu_batch[b_i] - cdf_nu_star)
        ks_nu = float(np.max(abs_diff_nu))
        w1_nu = float(np.sum(nu_cdf_weights * abs_diff_nu))

        w1_s, ks_s = w1_ks_1d_tilt(s_grid, q_s_marginals[b_i], s_cdf_grid, cdf_s_star, refinement=20)
        w1_max = max(w1_nu, w1_s)
        ks_max = max(ks_nu, ks_s)

        lmu = log_mu_all[b_i]
        mu = np.exp(lmu)
        eta_z = (lam / float(n)) * np.exp(-lz)
        kl_z_pi = float(np.dot(eta_z, mu) - A_eta_all[b_i])
        L_mu_z = float(-np.mean(lmu))
        J_z = float(lam * L_mu_z + kl_z_pi)
        J_gap = float(J_z - J_star)
        kl_fwd = float(klf_all[b_i])
        kl_rev = float(klr_all[b_i])
        S_val = max(kl_fwd, kl_rev, J_gap)
        G_bar = bregman_div_from_log_np(lmu, lz)
        G_val = float(lam * G_bar)

        results.append(
            {
                "V": V_b,
                "w1": w1_max,
                "ks": ks_max,
                "w1_nu": w1_nu,
                "ks_nu": ks_nu,
                "w1_s": w1_s,
                "ks_s": ks_s,
                "nll": float(nlls[b_i]),
                "nll_ref": nll_ref,
                "nll_diff": float(nlls[b_i] - nll_ref),
                "tilt_mass_A": tmA,
                "needle_mass": 1.0 - tmA,
                "mode_weight_err": mode_err,
                "var_floor_mass": vfm,
                "grid_truncated": truncated,
                "kl_fwd": kl_fwd,
                "kl_rev": kl_rev,
                "J_gap": J_gap,
                "S": S_val,
                "G": G_val,
                "G_bar": G_bar,
                "gap_plugin": G_bar,
                "gap_se": 0.0,
            }
        )
    return results


def exp3_evaluate_cloud_metrics_batched(
    clouds: np.ndarray,
    log_z_clouds: np.ndarray,
    ref: Dict[str, Any],
    ds: Dict[str, Any],
) -> list[Dict[str, float]]:
    """Batch-evaluate Exp. 3 cloud metrics across seeds (PLAN_v2.md §1a, §6; MATH_BLUEPRINT.md §8).
    clouds: shape (S, M, 2) where last axis is (nu, s).
    log_z_clouds: shape (S, n).
    """
    import jax
    import jax.numpy as jnp

    pts = np.asarray(clouds, dtype=np.float64)
    S_seeds, M, _ = pts.shape
    gl_nodes = ref["gl_nodes"]
    gl_weights = ref["gl_weights"]
    log_z_star = ref["log_z_star"]
    w_star_A = float(ref["w_star_A"])
    nll_ref = float(ref["nll_star"])
    nu_cdf_grid = ref["nu_cdf_grid"]
    cdf_nu_star = ref["cdf_nu_star"]
    s_cdf_grid = ref["s_cdf_grid"]
    cdf_s_star = ref["cdf_s_star"]

    G_gl = len(gl_nodes)
    x_g = jnp.asarray(gl_nodes, dtype=jnp.float64)

    @jax.jit
    def _cloud_chunk_lse(nu_c, s_c):
        # nu_c, s_c: (S, C_m), x_g: (G_gl,) -> (S, C_m, G_gl)
        inv_v_c = jnp.exp(-s_c)
        diff = x_g[None, None, :] - nu_c[:, :, None]
        lp = -0.5 * math.log(2.0 * math.pi) - 0.5 * s_c[:, :, None] - 0.5 * (diff ** 2) * inv_v_c[:, :, None]
        return jax.nn.logsumexp(lp, axis=1)

    log_p_hat = np.full((S_seeds, G_gl), -np.inf, dtype=np.float64)
    chunk_m = 2048
    for start in range(0, M, chunk_m):
        end = min(start + chunk_m, M)
        nu_c = jnp.asarray(pts[:, start:end, 0], dtype=jnp.float64)
        s_c = jnp.asarray(pts[:, start:end, 1], dtype=jnp.float64)
        lse_c = np.asarray(_cloud_chunk_lse(nu_c, s_c))
        log_p_hat = np.logaddexp(log_p_hat, lse_c)
    log_p_hat = log_p_hat - math.log(float(M))
    nlls = -np.sum(log_p_hat * gl_weights[None, :], axis=1)

    s_min_grid = float(s_cdf_grid[0])
    results = []
    for s in range(S_seeds):
        V_s = bregman_div_from_log_np(log_z_clouds[s], log_z_star)
        nu_pts = pts[s, :, 0]
        s_pts = pts[s, :, 1]
        w_hat_A = float(np.mean(nu_pts < 0.0))
        mode_err = abs(w_hat_A - w_star_A)
        vfm = float(np.mean(s_pts <= s_min_grid))
        w1_nu, ks_nu = w1_ks_1d_cloud(nu_pts, nu_cdf_grid, cdf_nu_star)
        w1_s, ks_s = w1_ks_1d_cloud(s_pts, s_cdf_grid, cdf_s_star)
        w1_max = max(w1_nu, w1_s)
        ks_max = max(ks_nu, ks_s)
        nll_s = float(nlls[s])
        results.append(
            {
                "V": V_s,
                "w1": w1_max,
                "ks": ks_max,
                "w1_nu": w1_nu,
                "ks_nu": ks_nu,
                "w1_s": w1_s,
                "ks_s": ks_s,
                "nll": nll_s,
                "nll_ref": nll_ref,
                "nll_diff": nll_s - nll_ref,
                "tilt_mass_A": float("nan"),
                "bank_frac_A": w_hat_A,
                "needle_mass": 1.0 - w_hat_A,
                "mode_weight_err": mode_err,
                "var_floor_mass": vfm,
                "grid_truncated": False,
                "kl_fwd": float("nan"),
                "kl_rev": float("nan"),
                "J_gap": float("nan"),
                "S": float("nan"),
                "G": float("nan"),
                "G_bar": float("nan"),
                "gap_plugin": float("nan"),
                "gap_se": float("nan"),
            }
        )
    return results


# ---------------------------------------------------------------------------
# Theophylline PK: Batched 3D Quadrature & Cloud Metrics (§6, theoph_followup_v3.md §2, §3)
# ---------------------------------------------------------------------------

def theoph_evaluate_tilt_metrics_batched(
    log_z_batch: np.ndarray,
    ref: Dict[str, Any],
    pre: Dict[str, Any],
) -> list[Dict[str, float]]:
    """Batch-evaluate 3D quadrature metrics for a batch of Theophylline tilts Q_z
    on the Gauss-Legendre (or Gauss-Hermite) reference grid (theoph_followup_v3.md §1, §2, §3).

    log_z_batch: shape (B, d) where B is number of (seed, checkpoint) tilts.
    Returns list of B metric dicts with V, G_bar, S, W1_ka, W1_ke, W1_V, subpop_wt_err, cov_90, etc.
    """
    import jax
    import jax.numpy as jnp
    from pro_efp.reference import _theoph_gl_marginal_cdf_on_grid

    B, d_feat = log_z_batch.shape
    lam = float(ref["lam"])
    if "grid_shape" in ref:
        g_shape = tuple(int(x) for x in ref["grid_shape"])
    else:
        n_gh_val = int(ref["n_gh"])
        g_shape = (n_gh_val, n_gh_val, n_gh_val)
    n1, n2, n3 = g_shape
    nodes_1d = ref["nodes_1d"]
    p_ka_star = ref["p_ka_star"]
    p_ke_star = ref["p_ke_star"]
    p_V_star = ref["p_V_star"]
    log_z_star = ref["log_z_star"]
    w_star_A = float(ref["w_star_A"])
    J_star = float(ref["J_star"])
    log_q_star = np.asarray(ref["log_q_star"], dtype=np.float64)

    if "w1_x_grid_0" in ref:
        w1_x_grids = [
            np.asarray(ref["w1_x_grid_0"], dtype=np.float64),
            np.asarray(ref["w1_x_grid_1"], dtype=np.float64),
            np.asarray(ref["w1_x_grid_2"], dtype=np.float64),
        ]
        F_star_grids = [
            np.asarray(ref["F_star_grid_0"], dtype=np.float64),
            np.asarray(ref["F_star_grid_1"], dtype=np.float64),
            np.asarray(ref["F_star_grid_2"], dtype=np.float64),
        ]
    else:
        w1_x_grids = [
            np.linspace(float(nodes_1d[j][0]), float(nodes_1d[j][-1]), 2000, dtype=np.float64)
            for j in range(3)
        ]
        F_star_grids = [
            _theoph_gl_marginal_cdf_on_grid(nodes_1d[0], p_ka_star, w1_x_grids[0]),
            _theoph_gl_marginal_cdf_on_grid(nodes_1d[1], p_ke_star, w1_x_grids[1]),
            _theoph_gl_marginal_cdf_on_grid(nodes_1d[2], p_V_star, w1_x_grids[2]),
        ]

    Phi_np = np.asarray(pre["Phi"], dtype=np.float64)
    log_Phi_np = np.asarray(pre["log_Phi"], dtype=np.float64)
    log_w_np = np.asarray(pre["log_w"], dtype=np.float64)
    in_A_np = np.asarray(pre["in_A_mask"], dtype=bool)
    Psi_np = np.asarray(pre["Psi_grid"], dtype=np.float64)
    wq_star_np = np.exp(log_w_np + log_q_star)

    @jax.jit
    def _slab_pass1(Phi_c, log_w_c, eta_b):
        # Phi_c: (M_c, d), eta_b: (B_c, d) -> ell_c: (M_c, B_c)
        ell_c = Phi_c @ eta_b.T
        return jax.nn.logsumexp(log_w_c[:, None] + ell_c, axis=0)

    @jax.jit
    def _slab_pass2(Phi_c, log_Phi_c, log_w_c, in_A_c, Psi_c, lq_star_c, wq_star_c, eta_b, A_eta_b):
        # Phi_c: (c1 * n2 * n3, d), eta_b: (B_c, d)
        ell_c = Phi_c @ eta_b.T  # (M_c, B_c)
        log_q_c = ell_c - A_eta_b[None, :]
        log_wq_c = log_w_c[:, None] + log_q_c
        wq_c = jnp.exp(log_wq_c)  # (M_c, B_c)
        lmu_c = jax.nn.logsumexp(log_wq_c[:, :, None] + log_Phi_c[:, None, :], axis=0)  # (B_c, d)
        tmA_c = jnp.sum(jnp.where(in_A_c[:, None], wq_c, 0.0), axis=0)  # (B_c,)
        klf_c = jnp.sum(wq_c * (log_q_c - lq_star_c[:, None]), axis=0)  # (B_c,)
        klr_c = jnp.sum(wq_star_c[:, None] * (lq_star_c[:, None] - log_q_c), axis=0)  # (B_c,)
        F_obs_c = wq_c.T @ Psi_c  # (B_c, 120)
        wq_4d = wq_c.reshape(-1, n2, n3, eta_b.shape[0])
        pka_c = jnp.sum(wq_4d, axis=(1, 2)).T  # (B_c, c1)
        pke_c = jnp.sum(wq_4d, axis=(0, 2)).T  # (B_c, n2)
        pV_c = jnp.sum(wq_4d, axis=(0, 1)).T   # (B_c, n3)
        return lmu_c, tmA_c, klf_c, klr_c, F_obs_c, pka_c, pke_c, pV_c

    c1_step = max(1, min(n1, 64000 // max(1, n2 * n3)))
    slab_size = c1_step * n2 * n3

    A_all = np.empty(B, dtype=np.float64)
    lmu_all = np.empty((B, d_feat), dtype=np.float64)
    tmA_all = np.empty(B, dtype=np.float64)
    klf_all = np.empty(B, dtype=np.float64)
    klr_all = np.empty(B, dtype=np.float64)
    cov_all = np.empty(B, dtype=np.float64)
    pka_all = np.empty((B, n1), dtype=np.float64)
    pke_all = np.empty((B, n2), dtype=np.float64)
    pV_all = np.empty((B, n3), dtype=np.float64)

    chunk_b = 25
    for b_start in range(0, B, chunk_b):
        b_end = min(b_start + chunk_b, B)
        B_c = b_end - b_start
        lz_c = np.asarray(log_z_batch[b_start:b_end], dtype=np.float64)
        eta_b = jnp.asarray((lam / float(d_feat)) * np.exp(-lz_c), dtype=jnp.float64)

        A_eta_acc = np.full(B_c, -np.inf, dtype=np.float64)
        for i1_s in range(0, n1, c1_step):
            i1_e = min(i1_s + c1_step, n1)
            s_idx = i1_s * n2 * n3
            e_idx = i1_e * n2 * n3
            lse_slab = _slab_pass1(
                jnp.asarray(Phi_np[s_idx:e_idx], dtype=jnp.float64),
                jnp.asarray(log_w_np[s_idx:e_idx], dtype=jnp.float64),
                eta_b,
            )
            A_eta_acc = np.logaddexp(A_eta_acc, np.asarray(lse_slab, dtype=np.float64))

        A_eta_j = jnp.asarray(A_eta_acc, dtype=jnp.float64)
        lmu_acc = np.full((B_c, d_feat), -np.inf, dtype=np.float64)
        tmA_acc = np.zeros(B_c, dtype=np.float64)
        klf_acc = np.zeros(B_c, dtype=np.float64)
        klr_acc = np.zeros(B_c, dtype=np.float64)
        F_obs_acc = np.zeros((B_c, Psi_np.shape[1]), dtype=np.float64)
        pka_chunks = []
        pke_acc = np.zeros((B_c, n2), dtype=np.float64)
        pV_acc = np.zeros((B_c, n3), dtype=np.float64)

        for i1_s in range(0, n1, c1_step):
            i1_e = min(i1_s + c1_step, n1)
            s_idx = i1_s * n2 * n3
            e_idx = i1_e * n2 * n3
            lmu_s, tmA_s, klf_s, klr_s, F_obs_s, pka_s, pke_s, pV_s = _slab_pass2(
                jnp.asarray(Phi_np[s_idx:e_idx], dtype=jnp.float64),
                jnp.asarray(log_Phi_np[s_idx:e_idx], dtype=jnp.float64),
                jnp.asarray(log_w_np[s_idx:e_idx], dtype=jnp.float64),
                jnp.asarray(in_A_np[s_idx:e_idx]),
                jnp.asarray(Psi_np[s_idx:e_idx], dtype=jnp.float64),
                jnp.asarray(log_q_star[s_idx:e_idx], dtype=jnp.float64),
                jnp.asarray(wq_star_np[s_idx:e_idx], dtype=jnp.float64),
                eta_b,
                A_eta_j,
            )
            lmu_acc = np.logaddexp(lmu_acc, np.asarray(lmu_s, dtype=np.float64))
            tmA_acc += np.asarray(tmA_s, dtype=np.float64)
            klf_acc += np.asarray(klf_s, dtype=np.float64)
            klr_acc += np.asarray(klr_s, dtype=np.float64)
            F_obs_acc += np.asarray(F_obs_s, dtype=np.float64)
            pka_chunks.append(np.asarray(pka_s, dtype=np.float64))
            pke_acc += np.asarray(pke_s, dtype=np.float64)
            pV_acc += np.asarray(pV_s, dtype=np.float64)

        A_all[b_start:b_end] = A_eta_acc
        lmu_all[b_start:b_end] = lmu_acc
        tmA_all[b_start:b_end] = tmA_acc
        klf_all[b_start:b_end] = klf_acc
        klr_all[b_start:b_end] = klr_acc
        cov_all[b_start:b_end] = np.mean((F_obs_acc >= 0.05) & (F_obs_acc <= 0.95), axis=1)
        pka_all[b_start:b_end] = np.concatenate(pka_chunks, axis=1)
        pke_all[b_start:b_end] = pke_acc
        pV_all[b_start:b_end] = pV_acc

    results = []
    for b_i in range(B):
        lz = log_z_batch[b_i]
        V_b = bregman_div_from_log_np(lz, log_z_star)
        lmu = lmu_all[b_i]
        mu = np.exp(lmu)
        eta_z = (lam / float(d_feat)) * np.exp(-lz)
        kl_z_pi = float(np.dot(eta_z, mu) - A_all[b_i])
        L_mu_z = float(-np.mean(lmu))
        J_z = float(lam * L_mu_z + kl_z_pi)
        J_gap = max(0.0, float(J_z - J_star))
        kl_fwd = max(0.0, float(klf_all[b_i]))
        kl_rev = max(0.0, float(klr_all[b_i]))
        S_val = max(kl_fwd, kl_rev, J_gap)
        G_bar = bregman_div_from_log_np(lmu, lz)
        G_val = float(lam * G_bar)

        tmA = float(tmA_all[b_i])
        subpop_err = abs(tmA - w_star_A)
        cov_90 = float(cov_all[b_i])

        F_tilt_ka = _theoph_gl_marginal_cdf_on_grid(nodes_1d[0], pka_all[b_i], w1_x_grids[0])
        F_tilt_ke = _theoph_gl_marginal_cdf_on_grid(nodes_1d[1], pke_all[b_i], w1_x_grids[1])
        F_tilt_V = _theoph_gl_marginal_cdf_on_grid(nodes_1d[2], pV_all[b_i], w1_x_grids[2])
        w1_ka = float(np.trapezoid(np.abs(F_tilt_ka - F_star_grids[0]), w1_x_grids[0]))
        w1_ke = float(np.trapezoid(np.abs(F_tilt_ke - F_star_grids[1]), w1_x_grids[1]))
        w1_V = float(np.trapezoid(np.abs(F_tilt_V - F_star_grids[2]), w1_x_grids[2]))

        results.append(
            {
                "V": V_b,
                "G_bar": G_bar,
                "G": G_val,
                "S": S_val,
                "kl_fwd": kl_fwd,
                "kl_rev": kl_rev,
                "J_gap": J_gap,
                "W1_ka": w1_ka,
                "W1_ke": w1_ke,
                "W1_V": w1_V,
                "subpop_wt_err": subpop_err,
                "tilt_mass_A": tmA,
                "cov_90": cov_90,
            }
        )
    return results


def theoph_evaluate_cloud_metrics_batched(
    clouds: np.ndarray,
    log_z_clouds: np.ndarray,
    ref: Dict[str, Any],
    pre: Dict[str, Any],
    model: Any,
) -> list[Dict[str, float]]:
    """Batch-evaluate Theophylline cloud metrics across seeds for WGF and 2026-HMC-MEADS
    (theoph_followup_v3.md §2, §3).
    Evaluates V, G_bar, S at exported coordinate log_z_clouds on the 3D GL quadrature grid,
    and evaluates W1_ka, W1_ke, W1_V (via the identical 2,000-point CDF integral against F*),
    subpop_wt_err on A = {k_a > 3.0}, and cov_90 on the empirical particle cloud.
    """
    import jax
    import jax.numpy as jnp
    from pro_efp.reference import _theoph_gl_marginal_cdf_on_grid

    pts = np.asarray(clouds, dtype=np.float64)
    S_seeds, M, _ = pts.shape
    nodes_1d = ref["nodes_1d"]
    p_ka_star = ref["p_ka_star"]
    p_ke_star = ref["p_ke_star"]
    p_V_star = ref["p_V_star"]
    w_star_A = float(ref["w_star_A"])
    thresh_A = math.log(3.0)

    if "w1_x_grid_0" in ref:
        w1_x_grids = [
            np.asarray(ref["w1_x_grid_0"], dtype=np.float64),
            np.asarray(ref["w1_x_grid_1"], dtype=np.float64),
            np.asarray(ref["w1_x_grid_2"], dtype=np.float64),
        ]
        F_star_grids = [
            np.asarray(ref["F_star_grid_0"], dtype=np.float64),
            np.asarray(ref["F_star_grid_1"], dtype=np.float64),
            np.asarray(ref["F_star_grid_2"], dtype=np.float64),
        ]
    else:
        w1_x_grids = [
            np.linspace(float(nodes_1d[j][0]), float(nodes_1d[j][-1]), 2000, dtype=np.float64)
            for j in range(3)
        ]
        F_star_grids = [
            _theoph_gl_marginal_cdf_on_grid(nodes_1d[0], p_ka_star, w1_x_grids[0]),
            _theoph_gl_marginal_cdf_on_grid(nodes_1d[1], p_ke_star, w1_x_grids[1]),
            _theoph_gl_marginal_cdf_on_grid(nodes_1d[2], p_V_star, w1_x_grids[2]),
        ]

    # Coordinate metrics V, G_bar, S at log_z_clouds on the quadrature grid
    coord_metrics = theoph_evaluate_tilt_metrics_batched(log_z_clouds, ref, pre)

    # Empirical 90% posterior predictive coverage on the n = 120 observations for each seed's cloud
    y_obs = jnp.asarray(model.y, dtype=jnp.float64)
    sigma_obs = float(model.sigma_obs)

    @jax.jit
    def _chunk_psi_sum(th_c):
        # th_c: (C_m, 3) -> c_pred: (C_m, 120)
        c_pred = jax.vmap(model.predict_conc)(th_c)
        return jnp.sum(jax.scipy.special.ndtr((y_obs[None, :] - c_pred) / sigma_obs), axis=0)

    # To keep ODE evaluation fast on large pooled clouds, thin cloud to at most 2048 points for cov_90
    max_cov_pts = 2048
    if M > max_cov_pts:
        thin_idx = np.linspace(0, M - 1, max_cov_pts, dtype=np.int64)
        pts_cov = pts[:, thin_idx, :]
    else:
        pts_cov = pts
    M_cov = pts_cov.shape[1]

    cov_90_list = []
    chunk_m = 512
    for s in range(S_seeds):
        psi_sum = np.zeros(model.n_obs, dtype=np.float64)
        for start in range(0, M_cov, chunk_m):
            end = min(start + chunk_m, M_cov)
            th_c = jnp.asarray(pts_cov[s, start:end, :], dtype=jnp.float64)
            psi_sum += np.asarray(_chunk_psi_sum(th_c), dtype=np.float64)
        F_obs = psi_sum / float(M_cov)
        cov_90_list.append(float(np.mean((F_obs >= 0.05) & (F_obs <= 0.95))))

    results = []
    for s in range(S_seeds):
        cm = coord_metrics[s]
        th_s = pts[s]  # (M, 3)
        w_hat_A = float(np.mean(th_s[:, 0] > thresh_A))
        subpop_err = abs(w_hat_A - w_star_A)

        w1_vals = []
        for j in range(3):
            pts_sorted = np.sort(th_s[:, j])
            F_cloud_j = np.searchsorted(pts_sorted, w1_x_grids[j], side="right").astype(np.float64) / float(M)
            w1_vals.append(float(np.trapezoid(np.abs(F_cloud_j - F_star_grids[j]), w1_x_grids[j])))

        results.append(
            {
                "V": cm["V"],
                "G_bar": cm["G_bar"],
                "G": cm["G"],
                "S": cm["S"],
                "kl_fwd": cm["kl_fwd"],
                "kl_rev": cm["kl_rev"],
                "J_gap": cm["J_gap"],
                "W1_ka": w1_vals[0],
                "W1_ke": w1_vals[1],
                "W1_V": w1_vals[2],
                "subpop_wt_err": subpop_err,
                "tilt_mass_A": cm["tilt_mass_A"],
                "bank_frac_A": w_hat_A,
                "cov_90": cov_90_list[s],
            }
        )
    return results



