"""Calibration models and closed-form helpers (MATH_BLUEPRINT.md §9)."""

from __future__ import annotations

from typing import Dict, Tuple
import math
import jax
import jax.numpy as jnp
import numpy as np
from scipy.special import logsumexp


# ---------------------------------------------------------------------------
# Section 9.1: Gaussian control (abstract quadratic loss)
# ---------------------------------------------------------------------------

def gaussian_control_stability_bound(c: float, alpha: float) -> float:
    """Stability boundary h_max = 2(2 - alpha) / (2 - alpha + alpha * c) for constant-gain EFP-ULA.
    For WGF (alpha = 1), h_max = 2 / (1 + c) (MATH_BLUEPRINT.md §9.1).
    """
    return 2.0 * (2.0 - alpha) / (2.0 - alpha + alpha * c)


def gaussian_control_wgf_stationary_var(N: int, c: float, h: float) -> float:
    """Exact stationary one-particle variance of finite-bank WGF (MATH_BLUEPRINT.md §9.1):
    Var_stat(theta^(j)) = (1 - 1/N) V_h(1) + (1/N) V_h(1 + c), V_h(kappa) = 1 / (kappa - h kappa^2 / 2).
    """
    def V_h(kappa: float) -> float:
        return 1.0 / (kappa - 0.5 * h * (kappa ** 2))

    return (1.0 - 1.0 / float(N)) * V_h(1.0) + (1.0 / float(N)) * V_h(1.0 + c)


def gaussian_control_jensen_var(N: int, c: float) -> float:
    """h -> 0 limit of finite-bank WGF variance = exact one-particle variance of q_N:
    1 - c / (N (1 + c)) (MATH_BLUEPRINT.md §9.1).
    """
    return 1.0 - c / (float(N) * (1.0 + c))


def run_gaussian_control_deterministic(
    c: float,
    h: float,
    alpha: float,
    b: float,
    theta_bar_0: float,
    z_0: float,
    T: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Deterministic trajectory (noise off) of bank mean bar_theta_t and z_t (MATH_BLUEPRINT.md §9.1):
    bar_theta_{t+1} = (1 - h) bar_theta_t - h c (z_t - b),
    z_{t+1} = (1 - alpha) z_t + alpha bar_theta_{t+1}.
    Returns arrays of length T + 1 (including t = 0).
    """
    theta_bar = np.empty(T + 1, dtype=np.float64)
    z = np.empty(T + 1, dtype=np.float64)
    theta_bar[0] = theta_bar_0
    z[0] = z_0
    for t in range(T):
        theta_bar[t + 1] = (1.0 - h) * theta_bar[t] - h * c * (z[t] - b)
        z[t + 1] = (1.0 - alpha) * z[t] + alpha * theta_bar[t + 1]
    return theta_bar, z


def simulate_gaussian_control_stochastic(
    key: jax.Array,
    N: int,
    c: float,
    h: float,
    alpha: float,
    b: float,
    T: int,
    theta_0: jnp.ndarray | None = None,
    z_0: float | None = None,
) -> Dict[str, jnp.ndarray]:
    """Stochastic simulation of N particles in 1-D Gaussian control (MATH_BLUEPRINT.md §9.1)."""
    k_init, k_loop = jax.random.split(key)
    if theta_0 is None:
        th_init = jax.random.normal(k_init, shape=(N,), dtype=jnp.float64)
    else:
        th_init = jnp.asarray(theta_0, dtype=jnp.float64)
    z_init = jnp.mean(th_init) if z_0 is None else jnp.asarray(z_0, dtype=jnp.float64)

    def step_fn(carry, t):
        th, z = carry
        sk = jax.random.fold_in(k_loop, t)
        xi = jax.random.normal(sk, shape=(N,), dtype=jnp.float64)
        m = -c * (z - b)
        th_next = th + h * (m - th) + math.sqrt(2.0 * h) * xi
        z_next = (1.0 - alpha) * z + alpha * jnp.mean(th_next)
        return (th_next, z_next), (th_next, z_next)

    (_, _), (th_hist, z_hist) = jax.lax.scan(
        step_fn, (th_init, z_init), jnp.arange(T, dtype=jnp.int64)
    )
    return {"theta_hist": th_hist, "z_hist": z_hist}


# ---------------------------------------------------------------------------
# Section 9.2: Appendix H.3 (Normal-Inverse-Gamma, N=1, hold/refresh)
# ---------------------------------------------------------------------------

def nig_exact_closed_forms(
    lam: float = 4.0,
    a0: float = 7.0,
    kappa0: float = 14.0,
    beta0: float = 1.0,
    gain_a: float = 2.0,
) -> Dict[str, float]:
    """Compute exact 2-D quadrature in (r, x) for z*, C*, E_{Q*}[sigma^{-2}], Lambda*, Sigma_a
    and compare E_{Q*}[sigma^{-2}] with closed form (a0 + lam/2)/beta0 (MATH_BLUEPRINT.md §9.2).
    """
    from pro_efp.reference import simpson_weights_1d

    c0 = 1.0 / math.sqrt(2.0 * math.pi)
    # In (r, x) where r = sigma^{-1} > 0 and x = r(nu - nu_0):
    # Prior density: r^2 ~ Gamma(a0, beta0) => log pi(r) = (2 a0 - 1) log r - beta0 r^2 + const
    # x ~ N(0, 1/kappa0) => log pi(x) = -0.5 kappa0 x^2 + const
    # Feature: varphi(r, x) = c0 * r * exp(-0.5 x^2)
    r_grid, w_r = simpson_weights_1d(1e-5, 12.0, 1201)
    x_grid, w_x = simpson_weights_1d(-8.0, 8.0, 801)
    log_w_r = np.log(w_r)
    log_w_x = np.log(w_x)

    log_pi_r = (2.0 * a0 - 1.0) * np.log(r_grid) - beta0 * (r_grid ** 2)
    log_pi_x = -0.5 * kappa0 * (x_grid ** 2)
    phi_rx = c0 * r_grid[:, None] * np.exp(-0.5 * (x_grid[None, :] ** 2))  # (Gr, Gx)
    log_base = (log_w_r + log_pi_r)[:, None] + (log_w_x + log_pi_x)[None, :]

    def tilt_moments(z_val: float) -> Tuple[float, float, float]:
        eta = lam / z_val
        log_w_q = log_base + eta * phi_rx
        log_Z = float(logsumexp(log_w_q))
        wq = np.exp(log_w_q - log_Z)
        mu = float(np.sum(wq * phi_rx))
        var_phi = float(np.sum(wq * (phi_rx ** 2)) - mu * mu)
        e_inv_sigma2 = float(np.sum(wq * (r_grid[:, None] ** 2)))
        return mu, var_phi, e_inv_sigma2

    # Solve z = mu(z) by Newton in u = log z
    u = math.log(c0 * math.sqrt(a0 / beta0))
    for _ in range(40):
        z_cur = math.exp(u)
        mu_cur, var_cur, _ = tilt_moments(z_cur)
        F_cur = z_cur - mu_cur
        if abs(F_cur) / z_cur <= 1e-14:
            break
        Lambda_cur = 1.0 + lam * var_cur / (z_cur * z_cur)
        dz = -F_cur / Lambda_cur
        u += dz / z_cur

    z_star = math.exp(u)
    mu_star, C_star, e_inv_sigma2_quad = tilt_moments(z_star)
    e_inv_sigma2_exact = (a0 + 0.5 * lam) / beta0
    e_inv_sigma2_bayes = (a0 + 0.5) / beta0
    Lambda_star = 1.0 + lam * C_star / (z_star * z_star)
    Sigma_a = (3.0 * (gain_a ** 2) * C_star) / (2.0 * gain_a * Lambda_star - 1.0)

    return {
        "z_star": z_star,
        "mu_star": mu_star,
        "C_star": C_star,
        "Lambda_star": Lambda_star,
        "Sigma_a": Sigma_a,
        "e_inv_sigma2_quad": e_inv_sigma2_quad,
        "e_inv_sigma2_exact": e_inv_sigma2_exact,
        "e_inv_sigma2_bayes": e_inv_sigma2_bayes,
        "e_inv_sigma2_prior": a0 / beta0,
    }


def sample_nig_tilt_rejection(
    key: jax.Array,
    z: jnp.ndarray,
    lam: float = 4.0,
    a0: float = 7.0,
    kappa0: float = 14.0,
    beta0: float = 1.0,
    rho: float = 5.0,
    nu0: float = 0.0,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Exact rejection sampler for Q_z in the Appendix H.3 NIG model (MATH_BLUEPRINT.md §9.2 eq. 157):
    Propose r ~ Gamma(2 a0, rho) and x ~ N(0, 1/kappa0), accept with probability
    exp{-beta0 r^2 + rho r + eta c0 r exp(-x^2/2) - (rho + c0 eta)^2 / (4 beta0)} <= 1.
    Returns (nu, sigma2, varphi).
    """
    c0 = 1.0 / math.sqrt(2.0 * math.pi)
    eta = lam / z

    def cond_fn(state):
        _, accepted, _, _ = state
        return ~accepted

    def body_fn(state):
        k_curr, _, _, _ = state
        k_next, k_r, k_x, k_u = jax.random.split(k_curr, 4)
        r = jax.random.gamma(k_r, 2.0 * a0, shape=(), dtype=jnp.float64) / rho
        x = jax.random.normal(k_x, shape=(), dtype=jnp.float64) / math.sqrt(kappa0)
        log_acc = (
            -beta0 * (r * r)
            + rho * r
            + eta * c0 * r * jnp.exp(-0.5 * (x * x))
            - ((rho + c0 * eta) ** 2) / (4.0 * beta0)
        )
        u = jax.random.uniform(k_u, shape=(), dtype=jnp.float64)
        acc = jnp.log(u) < log_acc
        return (k_next, acc, r, x)

    init_state = (key, jnp.bool_(False), jnp.float64(1.0), jnp.float64(0.0))
    _, _, r_acc, x_acc = jax.lax.while_loop(cond_fn, body_fn, init_state)
    nu = nu0 + x_acc / r_acc
    sigma2 = 1.0 / (r_acc * r_acc)
    varphi = c0 * r_acc * jnp.exp(-0.5 * (x_acc * x_acc))
    return nu, sigma2, varphi


def run_nig_efp_hold_refresh(
    key: jax.Array,
    T: int,
    lam: float = 4.0,
    a0: float = 7.0,
    kappa0: float = 14.0,
    beta0: float = 1.0,
    rho: float = 5.0,
    nu0: float = 0.0,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Run N=1 EFP with hold/refresh kernel on Appendix H.3 model (MATH_BLUEPRINT.md §9.2):
    z_0 = 1, theta_0 = (nu_0, 1), alpha_t = 2 / (t + 3).
    Returns (z_T, z_hist).
    """
    c0 = 1.0 / math.sqrt(2.0 * math.pi)
    z_0 = jnp.float64(1.0)
    nu_init = jnp.float64(nu0)
    sigma2_init = jnp.float64(1.0)
    varphi_init = jnp.float64(c0)

    def step_fn(carry, t):
        nu, sigma2, varphi, z = carry
        sk = jax.random.fold_in(key, t)
        k_coin, k_ref = jax.random.split(sk)
        refresh = jax.random.uniform(k_coin, shape=(), dtype=jnp.float64) < 0.5
        nu_new, sigma2_new, varphi_new = sample_nig_tilt_rejection(
            k_ref, z, lam=lam, a0=a0, kappa0=kappa0, beta0=beta0, rho=rho, nu0=nu0
        )
        nu_next = jnp.where(refresh, nu_new, nu)
        sigma2_next = jnp.where(refresh, sigma2_new, sigma2)
        varphi_next = jnp.where(refresh, varphi_new, varphi)
        alpha_t = 2.0 / (t.astype(jnp.float64) + 3.0)
        z_next = (1.0 - alpha_t) * z + alpha_t * varphi_next
        return (nu_next, sigma2_next, varphi_next, z_next), z_next

    (_, _, _, z_T), z_hist = jax.lax.scan(
        step_fn, (nu_init, sigma2_init, varphi_init, z_0), jnp.arange(T, dtype=jnp.int64)
    )
    return z_T, z_hist


# ---------------------------------------------------------------------------
# Section 9.3: Persistence vs restarts (Exp. 1 reference, hold/refresh)
# ---------------------------------------------------------------------------

def solve_restarted_fixed_point_1d(
    pre: Dict[str, np.ndarray],
    lam: float,
    r: int,
    tol: float = 1e-12,
) -> Dict[str, np.ndarray]:
    """Solve the fixed point z = mu_r(z) where mu_r(z) = 2^{-r} m_Pi + (1 - 2^{-r}) mu(z)
    (MATH_BLUEPRINT.md §9.3).
    """
    from scipy.integrate import solve_ivp
    from pro_efp.reference import exp1_tilt_quantities_from_log_z

    n = pre["log_Phi"].shape[1]
    # Prior predictive m_Pi = E_Pi[Phi]
    log_w_pi = pre["log_w"] + pre["log_prior"]
    log_w_pi = log_w_pi - float(logsumexp(log_w_pi))
    m_pi = np.exp(logsumexp(log_w_pi[:, None] + pre["log_Phi"], axis=0))  # (n,)

    p_hold = 2.0 ** (-r)
    p_ref = 1.0 - p_hold

    def mu_r_and_jac(u: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        z = np.exp(u)
        q_info = exp1_tilt_quantities_from_log_z(u, pre, lam, compute_cov=True)
        mu = q_info["mu"]
        C = q_info["C"]
        mu_r = p_hold * m_pi + p_ref * mu
        D_mu_r = -p_ref * (lam / float(n)) * C / (z[None, :] ** 2)
        return mu_r, D_mu_r

    def ode_rhs(_t: float, u: np.ndarray) -> np.ndarray:
        z = np.exp(u)
        q_info = exp1_tilt_quantities_from_log_z(u, pre, lam, compute_cov=False)
        mu_r = p_hold * m_pi + p_ref * q_info["mu"]
        return mu_r / z - 1.0

    def ode_jac(_t: float, u: np.ndarray) -> np.ndarray:
        z = np.exp(u)
        mu_r, D_mu_r = mu_r_and_jac(u)
        J = D_mu_r * (z[None, :] / z[:, None])
        idx = np.arange(n)
        J[idx, idx] -= mu_r / z
        return J

    u_curr = np.log(m_pi)
    for t_end in (10.0, 100.0, 1000.0):
        if np.max(np.abs(ode_rhs(0.0, u_curr))) < 1e-6:
            break
        sol = solve_ivp(ode_rhs, (0.0, t_end), u_curr, method="BDF", jac=ode_jac, rtol=1e-8, atol=1e-10)
        u_curr = sol.y[:, -1]

    for _ in range(50):
        z_curr = np.exp(u_curr)
        mu_r, D_mu_r = mu_r_and_jac(u_curr)
        F_r = z_curr - mu_r
        rel_res = float(np.max(np.abs(F_r)) / np.max(np.abs(z_curr)))
        if rel_res <= tol:
            break
        Lambda_r = np.eye(n) - D_mu_r
        dz = np.linalg.solve(Lambda_r, -F_r)
        u_curr = u_curr + dz / z_curr

    z_r_star = np.exp(u_curr)
    mu_r, _ = mu_r_and_jac(u_curr)
    rel_res = float(np.max(np.abs(z_r_star - mu_r)) / np.max(np.abs(z_r_star)))
    return {
        "z_r_star": z_r_star,
        "log_z_r_star": np.log(z_r_star),
        "m_pi": m_pi,
        "rel_residual": rel_res,
    }


def run_persistence_vs_restarts_1d(
    key: jax.Array,
    model,
    grid: jnp.ndarray,
    log_w: jnp.ndarray,
    N: int,
    T: int,
    mode: str = "persistent",
    r: int = 1,
    alpha_const: float | None = None,
    gain_a: float = 2.0,
    gain_b: float = 20.0,
) -> Dict[str, jnp.ndarray]:
    """Run EFP on Exp. 1 model with hold/refresh kernel K_z = 0.5 I + 0.5 Q_z (MATH_BLUEPRINT.md §9.3).
    mode in {'persistent', 'restarted', 'constant_gain'}.
    """
    from pro_efp.core import bank_log_mu_hat, recursion_update_log_z

    k_bank, k_z0, k_loop = jax.random.split(key, 3)
    th_0 = model.sample_prior(k_bank, N)
    lp_0 = jax.vmap(model.log_phi)(th_0)
    # Initialize z_0 from M0 = 1024 prior draws
    th_m0 = model.sample_prior(k_z0, 1024)
    lp_m0 = jax.vmap(model.log_phi)(th_m0)
    log_z_0 = bank_log_mu_hat(lp_m0)

    log_pi_grid = jax.vmap(lambda x: model.log_prior(jnp.array([x])))(grid)
    log_phi_grid = jax.vmap(lambda x: model.log_phi(jnp.array([x])))(grid)

    def step_fn(carry, t):
        th, lp, lz = carry
        sk = jax.random.fold_in(k_loop, t)
        k_init_r, k_steps = jax.random.split(sk)

        if mode == "restarted":
            th_curr = model.sample_prior(k_init_r, N)
            lp_curr = jax.vmap(model.log_phi)(th_curr)
        else:
            th_curr = th
            lp_curr = lp

        # Apply r steps of hold/refresh K_z = 0.5 I + 0.5 Q_z
        log_tilt_g = log_pi_grid + (model.lam / float(model.n)) * jnp.sum(
            jnp.exp(log_phi_grid - lz[None, :]), axis=-1
        )
        log_weights = log_w + log_tilt_g
        log_probs = log_weights - jax.nn.logsumexp(log_weights)

        def inner_hr(state, step_idx):
            th_in, lp_in = state
            k_in = jax.random.fold_in(k_steps, step_idx)
            p_keys = jax.random.split(k_in, N)

            def one_p(pk, theta_j, lp_j):
                k_c, k_cat = jax.random.split(pk)
                do_ref = jax.random.uniform(k_c, shape=(), dtype=jnp.float64) < 0.5
                idx = jax.random.categorical(k_cat, log_probs)
                th_ref = jnp.array([grid[idx]], dtype=jnp.float64)
                lp_ref = log_phi_grid[idx]
                th_out = jnp.where(do_ref, th_ref, theta_j)
                lp_out = jnp.where(do_ref, lp_ref, lp_j)
                return th_out, lp_out

            th_next_in, lp_next_in = jax.vmap(one_p)(p_keys, th_in, lp_in)
            return (th_next_in, lp_next_in), None

        (th_next, lp_next), _ = jax.lax.scan(
            inner_hr, (th_curr, lp_curr), jnp.arange(r, dtype=jnp.int64)
        )

        log_mu_hat = bank_log_mu_hat(lp_next)
        if mode == "constant_gain":
            alpha_t = jnp.float64(alpha_const)
        else:
            alpha_t = gain_a / (t.astype(jnp.float64) + 1.0 + gain_b)
        lz_next = recursion_update_log_z(lz, log_mu_hat, alpha_t)
        return (th_next, lp_next, lz_next), lz_next

    (_, _, lz_final), lz_hist = jax.lax.scan(
        step_fn, (th_0, lp_0, log_z_0), jnp.arange(T, dtype=jnp.int64)
    )
    return {"log_z_final": lz_final, "log_z_hist": lz_hist}

