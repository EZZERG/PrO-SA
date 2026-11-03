"""Generate single-seed (run_seed = 10, dataset_seed = 0, final fit t = 20,000)
posterior and predictive distribution figures for all examples with dimension d <= 2:
  1. Experiment 1 (d = 1): `smooth` and `separated` across N in {1, 4, 8, 64}
     -> `figures/fig1_post_pred_exp1.{pdf,png}`
  2. Experiment 2 (d = 2): `gaussian_d2` across N in {4, 8, 64}
     -> `figures/fig2_post_pred_exp2_d2.{pdf,png}`
  3. Experiment 3 (d = 2): `bv_0.04` and `bv_0.004` across N in {4, 64}
     -> `figures/fig3_post_pred_exp3.{pdf,png}`

Explicitly highlights the true data-generating density p_0(y) (with shaded fill + bold curve)
on all predictive plots and the true mixing distribution P_0(theta) / true component atoms
on all posterior plots.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.special import logsumexp
from scipy.stats import gaussian_kde

from pro_efp.exp1 import make_exp1_model_and_ref
from pro_efp.exp2 import make_exp2_model_and_ref
from pro_efp.exp3 import make_exp3_model_and_ref

ROOT_DIR = Path(__file__).resolve().parents[1]
SNAPSHOTS_DIR = ROOT_DIR / "snapshots"
FIGURES_DIR = ROOT_DIR / "figures"

SEED_IDX = 0  # corresponds to run_seed = 10 (the first of EVAL_SEEDS = 10..19)
RUN_SEED_VAL = 10

TRUE_P0_COLOR = "#d95f02"  # high-contrast burnt orange / gold for true data-generating density p_0


def _normal_pdf(x: np.ndarray, mean: np.ndarray | float, std: np.ndarray | float) -> np.ndarray:
    """Evaluate 1-D normal density N(x | mean, std^2) with broadcasting."""
    z = (x - mean) / std
    return np.exp(-0.5 * z * z) / (np.sqrt(2.0 * np.pi) * std)


def _mixture_pdf(
    x: np.ndarray,
    weights: np.ndarray,
    means: np.ndarray,
    stds: np.ndarray,
) -> np.ndarray:
    """Evaluate 1-D Gaussian mixture density sum_k w_k N(x | mu_k, std_k^2)."""
    x_col = np.asarray(x, dtype=np.float64)[:, None]
    w_row = np.asarray(weights, dtype=np.float64)[None, :]
    m_row = np.asarray(means, dtype=np.float64)[None, :]
    s_row = np.asarray(stds, dtype=np.float64)[None, :]
    return np.sum(w_row * _normal_pdf(x_col, m_row, s_row), axis=1)


# ===========================================================================
# 1. Experiment 1 (d = 1): Posterior Q(theta) and Predictive p_Q(y)
# ===========================================================================

def generate_exp1_posterior_predictive_figure() -> None:
    """Plot Exp. 1 posterior Q(theta) and predictive p_Q(y) for `smooth` and `separated`
    across N in {1, 4, 8, 64} for single seed (run_seed = 10, dataset_seed = 0, t = 20,000),
    highlighting the true data-generating density p_0(y) and true mixing distribution P_0(theta).
    """
    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.titlesize": 9.5,
            "axes.labelsize": 9,
            "legend.fontsize": 7.5,
            "figure.dpi": 150,
        }
    )

    Ns = [1, 4, 8, 64]
    y_grid = np.linspace(-5.5, 5.5, 801, dtype=np.float64)

    method_specs = [
        ("EFP", "main", "#1f77b4", "-", 1.8, "EFP (MALA+jump)"),
        ("EFP-GHMC", "main", "#9467bd", "--", 1.5, "EFP-GHMC"),
        ("EFP-MEADS", "main", "#8c564b", "-", 1.8, "EFP-MEADS"),
        ("EFP-ULA", "main", "#ff7f0e", "-.", 1.4, "EFP-ULA"),
        ("WGF", "main", "#2ca02c", ":", 1.6, "WGF"),
        ("McLatchie2026", "main", "#d62728", "--", 1.5, "McLatchie2026 (Gibbs)"),
        ("McLatchie2026-HMC-MEADS", "main", "#17becf", "-.", 1.5, "McLatchie2026-HMC-MEADS"),
    ]

    fig, axes = plt.subplots(4, 4, figsize=(16.5, 13.2), constrained_layout=True)

    for t_idx, target in enumerate(("smooth", "separated")):
        model, ds, ref, pre = make_exp1_model_and_ref(target=target, dataset_seed=0)
        x_obs = np.asarray(ds["x"], dtype=np.float64)
        n = len(x_obs)
        lam = float(ds["lam"])
        s0 = float(ds["s0"])
        tau = float(ds["tau"])
        theta_grid = np.asarray(pre["grid"], dtype=np.float64)
        w_grid = np.asarray(pre["w"], dtype=np.float64)
        log_w_grid = np.asarray(pre["log_w"], dtype=np.float64)
        log_prior = np.asarray(pre["log_prior"], dtype=np.float64)
        Phi = np.asarray(pre["Phi"], dtype=np.float64)

        # Reference Q* posterior and predictive
        q_star = np.asarray(ref["q_star"], dtype=np.float64)
        wq_star = w_grid * q_star
        wq_star = wq_star / np.sum(wq_star)
        phi_y_theta = _normal_pdf(y_grid[:, None], theta_grid[None, :], s0)  # (My, G)
        pred_star = phi_y_theta @ wq_star

        # True data-generating density p_0(y)
        p0_y = _mixture_pdf(y_grid, ds["p0_weights"], ds["p0_means"], ds["p0_stds"])

        # True deconvolved mixing distribution P_0(theta) on theta_grid:
        # For `smooth`: p_0(y) = N(0, 2^2) and f_theta(y) = N(theta, 1^2) => P_0(theta) = N(0, sqrt(3)^2).
        # For `separated`: P_0(theta) = 0.75 * delta_{-1.5} + 0.25 * delta_{+1.5}, and p_0(theta) density also shown.
        th_mask = (theta_grid >= -3.8) & (theta_grid <= 3.8)
        th_sub = theta_grid[th_mask]
        p0_on_th = _mixture_pdf(th_sub, ds["p0_weights"], ds["p0_means"], ds["p0_stds"])
        if target == "smooth":
            true_mix_th = _normal_pdf(th_sub, 0.0, math.sqrt(max(float(ds["p0_stds"][0]) ** 2 - s0 * s0, 1e-6)))
        else:
            true_mix_th = None

        # Closed-form Tempered Bayes (lambda = sqrt(n) = 8) & Standard Bayes (lambda = n = 64)
        m_temp = float(ref["m1_qn1"])
        v_temp = float(ref["v1_qn1"])
        q_temp = _normal_pdf(theta_grid, m_temp, math.sqrt(v_temp))
        pred_temp = _normal_pdf(y_grid, m_temp, math.sqrt(s0 * s0 + v_temp))

        v_bayes = 1.0 / ((1.0 / (tau * tau)) + (n / (s0 * s0)))
        m_bayes = v_bayes * (float(np.sum(x_obs)) / (s0 * s0))
        q_bayes = _normal_pdf(theta_grid, m_bayes, math.sqrt(v_bayes))

        row_post = 2 * t_idx
        row_pred = 2 * t_idx + 1

        for c_idx, N in enumerate(Ns):
            ax_post = axes[row_post, c_idx]
            ax_pred = axes[row_pred, c_idx]

            # Plot True data-generating density / mixing distribution on Posterior panel
            ax_post.fill_between(th_sub, 0.0, p0_on_th, color=TRUE_P0_COLOR, alpha=0.12)
            ax_post.plot(
                th_sub, p0_on_th, color=TRUE_P0_COLOR, ls="-", lw=2.0, alpha=0.85,
                label=r"True data density $p_0(\cdot)$", zorder=3
            )
            if target == "smooth" and true_mix_th is not None:
                ax_post.plot(
                    th_sub, true_mix_th, color="#b2df8a", ls="--", lw=1.6,
                    label=r"True mixing $P_0(\theta)=\mathcal{N}(0,3)$", zorder=4
                )
            elif target == "separated":
                # True mixing atoms 0.75 * delta_{-1.5} + 0.25 * delta_{+1.5}
                ax_post.axvline(-1.5, color=TRUE_P0_COLOR, ls=":", lw=1.3, alpha=0.8, label=r"True atoms $\theta_0 \in \{-1.5,+1.5\}$")
                ax_post.axvline(+1.5, color=TRUE_P0_COLOR, ls=":", lw=1.3, alpha=0.8)

            # Plot reference Q* and closed-form baselines on Posterior panel
            ax_post.plot(th_sub, q_star[th_mask], color="black", lw=2.4, label=r"$Q^\star$ (exact fixed point)", zorder=10)
            ax_post.plot(th_sub, q_temp[th_mask], color="#7f7f7f", ls=":", lw=1.2, label=r"Tempered Bayes ($\lambda=\sqrt{n}$)")
            if c_idx == 0:
                ax_post.plot(th_sub, q_bayes[th_mask], color="#bcbd22", ls="--", lw=1.1, label=r"Standard Bayes ($\lambda=n$)")

            # Plot True data-generating density p_0(y) prominently on Predictive panel
            ax_pred.fill_between(y_grid, 0.0, p0_y, color=TRUE_P0_COLOR, alpha=0.15)
            ax_pred.plot(
                y_grid, p0_y, color=TRUE_P0_COLOR, ls="-", lw=2.3, alpha=0.95,
                label=r"True data-generating $p_0(y)$", zorder=9
            )
            ax_pred.plot(y_grid, pred_star, color="black", lw=2.4, label=r"$p_{Q^\star}(y)$ (exact fixed point)", zorder=10)
            ax_pred.plot(y_grid, pred_temp, color="#7f7f7f", ls=":", lw=1.2, label=r"Tempered Bayes pred.")
            # Observed data rug on predictive plot
            ax_pred.plot(x_obs, np.full_like(x_obs, 0.008), "|", color="black", alpha=0.40, markersize=5, label=r"Observed $x_{1:64}$")

            for m_name, var_name, col, ls, lw, lbl in method_specs:
                snap_path = SNAPSHOTS_DIR / f"exp1_{target}_{m_name}_{var_name}_N{N}_dseed0_t20000.npz"
                if not snap_path.exists():
                    continue
                snap = np.load(snap_path)
                if m_name.startswith("EFP"):
                    log_z_s = np.asarray(snap["log_z"][SEED_IDX], dtype=np.float64)
                    if not np.all(np.isfinite(log_z_s)):
                        continue
                    z_s = np.exp(log_z_s)
                    log_unnorm = log_prior + (lam / float(n)) * (Phi @ (1.0 / z_s))
                    log_Z_norm = float(logsumexp(log_w_grid + log_unnorm))
                    q_m = np.exp(log_unnorm - log_Z_norm)
                    wq_m = w_grid * q_m
                    wq_m = wq_m / np.sum(wq_m)
                    pred_m = phi_y_theta @ wq_m
                    ax_post.plot(th_sub, q_m[th_mask], color=col, ls=ls, lw=lw, label=lbl, alpha=0.9, zorder=6)
                    ax_pred.plot(y_grid, pred_m, color=col, ls=ls, lw=lw, label=lbl, alpha=0.9, zorder=6)
                else:
                    cloud_s = np.asarray(snap["cloud_thinned"][SEED_IDX], dtype=np.float64).reshape(-1)
                    finite_c = cloud_s[np.isfinite(cloud_s)]
                    if len(finite_c) < 50:
                        continue
                    try:
                        kde = gaussian_kde(finite_c, bw_method=0.06)
                        q_m_sub = kde(th_sub)
                        ax_post.plot(th_sub, q_m_sub, color=col, ls=ls, lw=lw, label=lbl, alpha=0.85, zorder=5)
                    except Exception:
                        pass
                    thin_c = finite_c[:: max(1, len(finite_c) // 2048)]
                    pred_m = np.mean(_normal_pdf(y_grid[:, None], thin_c[None, :], s0), axis=1)
                    ax_pred.plot(y_grid, pred_m, color=col, ls=ls, lw=lw, label=lbl, alpha=0.85, zorder=5)

            ax_post.set_title(f"Exp 1 `{target}` ($N={N}$, seed={RUN_SEED_VAL}): Posterior $Q(\\theta)$")
            ax_post.set_xlim(-3.5, 3.5)
            if target == "separated":
                ax_post.set_ylim(0.0, 3.95)
            ax_post.grid(True, alpha=0.25)
            if c_idx == 0:
                ax_post.set_ylabel("Posterior density $Q(\\theta)$")
            ax_post.set_xlabel(r"Parameter $\theta$")

            ax_pred.set_title(f"Exp 1 `{target}` ($N={N}$, seed={RUN_SEED_VAL}): Predictive $p_Q(y)$ vs. True $p_0(y)$")
            ax_pred.set_xlim(-5.2, 5.2)
            ax_pred.grid(True, alpha=0.25)
            if c_idx == 0:
                ax_pred.set_ylabel("Predictive density $p_Q(y)$")
            ax_pred.set_xlabel(r"Observation $y$")

            if t_idx == 0 and c_idx == 1:
                ax_post.legend(loc="upper right", frameon=True, fontsize=6.2)
                ax_pred.legend(loc="upper right", frameon=True, fontsize=6.2)

    fig.suptitle(
        f"Experiment 1 ($d=1$, $\\lambda=\\sqrt{{n}}=8$, $t=20,000$, `dataset_seed=0`, `run_seed={RUN_SEED_VAL}`): "
        "Single-Seed Posterior $Q(\\theta)$, Predictive $p_Q(y)$, and True Data-Generating Density $p_0(y)$",
        fontsize=11.5,
        fontweight="bold",
    )
    for ext in ("pdf", "png"):
        fig.savefig(FIGURES_DIR / f"fig1_post_pred_exp1.{ext}", bbox_inches="tight")
    plt.close(fig)
    print("Saved figures/fig1_post_pred_exp1.{pdf,png}")


# ===========================================================================
# 2. Experiment 2 (d = 2 Gaussian): 2-D Posterior Q(theta) & Predictive p_Q(y|x)
# ===========================================================================

def _eval_exp2_d2_tilt_on_grid(
    log_z: np.ndarray,
    u_grid_plot: np.ndarray,
    X_rot: np.ndarray,
    y: np.ndarray,
    sigma: float,
    tau: float,
    lam: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate 2-D rotated posterior density Q_z(u_1, u_2) on u_grid_plot x u_grid_plot
    and its 1-D marginals q(u_1), q(u_2).
    """
    n = len(y)
    sig2 = sigma * sigma
    tau2 = tau * tau
    eta = (lam / float(n)) * np.exp(-log_z)
    pred = u_grid_plot[:, None, None] * X_rot[None, :, 0] + u_grid_plot[None, :, None] * X_rot[None, :, 1]
    diff = y[None, None, :] - pred
    phi = np.exp(-0.5 * (diff * diff) / sig2) / math.sqrt(2.0 * math.pi * sig2)
    log_pri = -math.log(2.0 * math.pi * tau2) - 0.5 * (u_grid_plot[:, None] ** 2 + u_grid_plot[None, :] ** 2) / tau2
    ell = log_pri + np.einsum("ijk,k->ij", phi, eta)
    ell = ell - np.max(ell)
    q_unnorm = np.exp(ell)
    du = float(u_grid_plot[1] - u_grid_plot[0])
    Z = float(np.sum(q_unnorm) * du * du)
    q_2d = q_unnorm / max(Z, 1e-300)
    q_u1 = np.sum(q_2d, axis=1) * du
    q_u2 = np.sum(q_2d, axis=0) * du
    return q_2d, q_u1, q_u2


def generate_exp2_d2_posterior_predictive_figure() -> None:
    """Plot Exp. 2 d=2 Gaussian regression 2-D posterior contours, 1-D marginals,
    and predictive density slices for single seed (run_seed = 10, dataset_seed = 0, t = 20,000),
    highlighting the true 0.75:0.25 data-generating density p_0(y | x) and p_0(y).
    """
    _, ds, ref = make_exp2_model_and_ref("gaussian", 2, dataset_seed=0)
    X = np.asarray(ds["X"], dtype=np.float64)
    y = np.asarray(ds["y"], dtype=np.float64)
    X_test = np.asarray(ds["X_test"], dtype=np.float64)
    y_test = np.asarray(ds["y_test"], dtype=np.float64)
    n = len(y)
    lam = float(ds["lam"])
    sigma = float(ds["sigma"])
    tau = float(ds["tau"])
    v_d = np.asarray(ds["v_d"], dtype=np.float64)
    beta_plus = np.asarray(ds["beta_plus"], dtype=np.float64)
    beta_minus = np.asarray(ds["beta_minus"], dtype=np.float64)
    R = np.asarray(ref["R"], dtype=np.float64)  # (2, 2), first col is v_d
    X_rot = X @ R

    u_plot = np.linspace(-3.8, 3.8, 181, dtype=np.float64)
    du = float(u_plot[1] - u_plot[0])
    U1, U2 = np.meshgrid(u_plot, u_plot, indexing="ij")

    # Reference Q* on u_plot x u_plot
    log_z_star = np.asarray(ref["log_z_star"], dtype=np.float64)
    q2d_star, qu1_star, qu2_star = _eval_exp2_d2_tilt_on_grid(
        log_z_star, u_plot, X_rot, y, sigma, tau, lam
    )
    bp_u = R.T @ beta_plus
    bm_u = R.T @ beta_minus

    # Closed-form Tempered Bayes (lambda = 8) and Standard Bayes (lambda = 64) in rotated coordinates
    XtX_rot = X_rot.T @ X_rot
    Xty_rot = X_rot.T @ y
    prec_temp = (1.0 / (tau * tau)) * np.eye(2) + (lam / float(n)) * XtX_rot / (sigma * sigma)
    cov_temp = np.linalg.inv(prec_temp)
    mean_temp = cov_temp @ ((lam / float(n)) * Xty_rot / (sigma * sigma))

    prec_bayes = (1.0 / (tau * tau)) * np.eye(2) + XtX_rot / (sigma * sigma)
    cov_bayes = np.linalg.inv(prec_bayes)
    mean_bayes = cov_bayes @ (Xty_rot / (sigma * sigma))

    fig, axes = plt.subplots(3, 4, figsize=(16.5, 11.8), constrained_layout=True)

    # Row 0: 2-D Posterior Contours Q(u_1, u_2) at N = 4 and N = 64 for representative methods vs Q*
    contour_panels = [
        (4, "EFP-MEADS", "main", "EFP-MEADS ($N=4$)"),
        (4, "McLatchie2026-HMC-MEADS", "main", "McLatchie2026-HMC-MEADS ($N=4$)"),
        (64, "EFP-MEADS", "main", "EFP-MEADS ($N=64$)"),
        (64, "McLatchie2026", "main", "McLatchie2026 Gibbs ($N=64$)"),
    ]
    levels_star = np.linspace(0.05, 0.92, 6) * float(np.max(q2d_star))

    for idx_p, (N_p, m_name, var_name, title_p) in enumerate(contour_panels):
        ax = axes[0, idx_p]
        ax.contourf(U1, U2, q2d_star, levels=12, cmap="Greys", alpha=0.30)
        ax.contour(U1, U2, q2d_star, levels=levels_star, colors="black", linewidths=1.3, linestyles="-")
        # True mixing atoms: 0.75 at beta_- and 0.25 at beta_+
        ax.scatter(
            [bm_u[0]], [bm_u[1]], s=110, marker="*", c=TRUE_P0_COLOR, edgecolors="black", linewidths=0.7,
            zorder=12, label=r"True $\beta_-$ ($w_0=0.75$)"
        )
        ax.scatter(
            [bp_u[0]], [bp_u[1]], s=75, marker="*", c="#fdae6b", edgecolors="black", linewidths=0.7,
            zorder=12, label=r"True $\beta_+$ ($w_0=0.25$)"
        )

        snap_path = SNAPSHOTS_DIR / f"exp2_gaussian_d2_{m_name}_{var_name}_N{N_p}_dseed0_t20000.npz"
        if snap_path.exists():
            snap = np.load(snap_path)
            if m_name.startswith("EFP"):
                lz = np.asarray(snap["log_z"][SEED_IDX], dtype=np.float64)
                q2d_m, _, _ = _eval_exp2_d2_tilt_on_grid(lz, u_plot, X_rot, y, sigma, tau, lam)
                ax.contour(U1, U2, q2d_m, levels=levels_star, colors="#d62728", linewidths=1.5, linestyles="--")
                th_bank_u = np.asarray(snap["theta_bank"][SEED_IDX], dtype=np.float64) @ R
                ax.scatter(
                    th_bank_u[:, 0], th_bank_u[:, 1],
                    s=26, c="#1f77b4", edgecolors="white", linewidths=0.5, zorder=8, label=f"Bank $\\theta_T$ ($N={N_p}$)"
                )
            else:
                cloud_u = np.asarray(snap["cloud_thinned"][SEED_IDX], dtype=np.float64) @ R
                sub_u = cloud_u[:: max(1, len(cloud_u) // 1500)]
                ax.scatter(sub_u[:, 0], sub_u[:, 1], s=4, c="#d62728", alpha=0.20, label="Cloud draws")
                try:
                    kde2 = gaussian_kde(sub_u.T, bw_method=0.15)
                    pts = np.vstack([U1.ravel(), U2.ravel()])
                    q2d_kde = kde2(pts).reshape(U1.shape)
                    ax.contour(U1, U2, q2d_kde, levels=5, colors="#d62728", linewidths=1.4, linestyles="--")
                except Exception:
                    pass

        ax.axvline(0.0, color="gray", ls=":", lw=0.8)
        ax.set_xlim(-3.2, 3.2)
        ax.set_ylim(-2.5, 2.5)
        ax.set_title(f"2-D Posterior $Q(u_1, u_2)$: {title_p}\n(black solid = $Q^\\star$, red dashed = method)")
        ax.set_xlabel(r"Mode axis $u_1 = v_d^\top \theta$")
        if idx_p == 0:
            ax.set_ylabel(r"Orthogonal axis $u_2 = v_\perp^\top \theta$")
            ax.legend(loc="upper right", fontsize=6.6)
        ax.grid(True, alpha=0.2)

    # Row 1: 1-D Marginal Posteriors Q(u_1) for N in {4, 8, 64} and Q(u_2) for N = 4
    method_specs_2 = [
        ("EFP", "main", "#1f77b4", "-", 1.7, "EFP (MALA)"),
        ("EFP-GHMC", "main", "#9467bd", "--", 1.5, "EFP-GHMC"),
        ("EFP-MEADS", "main", "#8c564b", "-", 1.8, "EFP-MEADS"),
        ("EFP-ULA", "main", "#ff7f0e", "-.", 1.4, "EFP-ULA"),
        ("WGF", "main", "#2ca02c", ":", 1.6, "WGF"),
        ("McLatchie2026", "main", "#d62728", "--", 1.5, "McLatchie2026 (Gibbs)"),
        ("McLatchie2026-HMC-MEADS", "main", "#17becf", "-.", 1.5, "McLatchie2026-HMC-MEADS"),
    ]
    qu1_temp = _normal_pdf(u_plot, float(mean_temp[0]), math.sqrt(float(cov_temp[0, 0])))
    qu1_bayes = _normal_pdf(u_plot, float(mean_bayes[0]), math.sqrt(float(cov_bayes[0, 0])))

    for idx_n, N_val in enumerate((4, 8, 64)):
        ax = axes[1, idx_n]
        # True mixing atoms on u_1: 0.75 at bm_u[0], 0.25 at bp_u[0]
        ax.axvline(float(bm_u[0]), color=TRUE_P0_COLOR, ls=":", lw=1.4, alpha=0.85, label=r"True $u_{1,-}$ ($w_0=0.75$)")
        ax.axvline(float(bp_u[0]), color="#fdae6b", ls=":", lw=1.4, alpha=0.95, label=r"True $u_{1,+}$ ($w_0=0.25$)")
        ax.plot(u_plot, qu1_star, color="black", lw=2.3, label=r"$Q^\star(u_1)$", zorder=10)
        ax.plot(u_plot, qu1_temp, color="#7f7f7f", ls=":", lw=1.2, label=r"Tempered Bayes ($\lambda=8$)")
        if idx_n == 0:
            ax.plot(u_plot, qu1_bayes, color="#bcbd22", ls="--", lw=1.1, label=r"Standard Bayes ($\lambda=64$)")

        for m_name, var_name, col, ls, lw, lbl in method_specs_2:
            snap_path = SNAPSHOTS_DIR / f"exp2_gaussian_d2_{m_name}_{var_name}_N{N_val}_dseed0_t20000.npz"
            if not snap_path.exists():
                continue
            snap = np.load(snap_path)
            if m_name.startswith("EFP"):
                lz = np.asarray(snap["log_z"][SEED_IDX], dtype=np.float64)
                if not np.all(np.isfinite(lz)):
                    continue
                _, qu1_m, _ = _eval_exp2_d2_tilt_on_grid(lz, u_plot, X_rot, y, sigma, tau, lam)
                ax.plot(u_plot, qu1_m, color=col, ls=ls, lw=lw, label=lbl, alpha=0.9)
            else:
                cloud_u1 = (np.asarray(snap["cloud_thinned"][SEED_IDX], dtype=np.float64) @ v_d).reshape(-1)
                finite_u1 = cloud_u1[np.isfinite(cloud_u1)]
                if len(finite_u1) >= 50:
                    kde1 = gaussian_kde(finite_u1, bw_method=0.08)
                    ax.plot(u_plot, kde1(u_plot), color=col, ls=ls, lw=lw, label=lbl, alpha=0.85)

        ax.set_title(f"Marginal Posterior $Q(u_1)$ ($N={N_val}$, seed={RUN_SEED_VAL})")
        ax.set_xlim(-3.5, 3.5)
        ax.set_xlabel(r"Separation coordinate $u_1 = v_d^\top \theta$")
        if idx_n == 0:
            ax.set_ylabel("Marginal density $Q(u_1)$")
            ax.legend(loc="upper right", fontsize=6.2)
        ax.grid(True, alpha=0.25)

    # Panel (1, 3): Orthogonal marginal Q(u_2) at N = 4
    ax_u2 = axes[1, 3]
    ax_u2.axvline(0.0, color=TRUE_P0_COLOR, ls=":", lw=1.4, alpha=0.85, label=r"True $u_2 = 0$")
    ax_u2.plot(u_plot, qu2_star, color="black", lw=2.3, label=r"$Q^\star(u_2)$", zorder=10)
    for m_name, var_name, col, ls, lw, lbl in method_specs_2:
        snap_path = SNAPSHOTS_DIR / f"exp2_gaussian_d2_{m_name}_{var_name}_N4_dseed0_t20000.npz"
        if not snap_path.exists():
            continue
        snap = np.load(snap_path)
        if m_name.startswith("EFP"):
            lz = np.asarray(snap["log_z"][SEED_IDX], dtype=np.float64)
            if not np.all(np.isfinite(lz)):
                continue
            _, _, qu2_m = _eval_exp2_d2_tilt_on_grid(lz, u_plot, X_rot, y, sigma, tau, lam)
            ax_u2.plot(u_plot, qu2_m, color=col, ls=ls, lw=lw, label=lbl, alpha=0.9)
        else:
            cloud_u2 = (np.asarray(snap["cloud_thinned"][SEED_IDX], dtype=np.float64) @ R[:, 1]).reshape(-1)
            finite_u2 = cloud_u2[np.isfinite(cloud_u2)]
            if len(finite_u2) >= 50:
                kde2_1d = gaussian_kde(finite_u2, bw_method=0.10)
                ax_u2.plot(u_plot, kde2_1d(u_plot), color=col, ls=ls, lw=lw, label=lbl, alpha=0.85)
    ax_u2.set_title(f"Orthogonal Marginal $Q(u_2)$ ($N=4$, seed={RUN_SEED_VAL})")
    ax_u2.set_xlim(-2.5, 2.5)
    ax_u2.set_xlabel(r"Orthogonal coordinate $u_2 = v_\perp^\top \theta$")
    ax_u2.grid(True, alpha=0.25)

    # Row 2: Predictive distribution p_Q(y | x = s v_d) at s = 1.5 across N in {4, 8, 64}, plus held-out marginal p_Q(y)
    # True data-generating conditional density has exact weights 48/64 = 0.75 on beta_- and 16/64 = 0.25 on beta_+!
    y_grid = np.linspace(-6.0, 6.0, 601, dtype=np.float64)
    s_probe = 1.5  # probe covariate x_probe = s_probe * v_d (so x_probe^T theta = s_probe * u_1)
    p0_probe = 0.75 * _normal_pdf(y_grid, s_probe * float(bm_u[0]), sigma) + 0.25 * _normal_pdf(
        y_grid, s_probe * float(bp_u[0]), sigma
    )
    phi_y_u1 = _normal_pdf(y_grid[:, None], s_probe * u_plot[None, :], sigma)  # (My, G)
    wq_u1_star = qu1_star * du
    wq_u1_star = wq_u1_star / np.sum(wq_u1_star)
    pred_star_probe = phi_y_u1 @ wq_u1_star
    pred_temp_probe = _normal_pdf(
        y_grid, s_probe * float(mean_temp[0]), math.sqrt(sigma * sigma + (s_probe ** 2) * float(cov_temp[0, 0]))
    )

    for idx_n, N_val in enumerate((4, 8, 64)):
        ax = axes[2, idx_n]
        ax.fill_between(y_grid, 0.0, p0_probe, color=TRUE_P0_COLOR, alpha=0.15)
        ax.plot(
            y_grid, p0_probe, color=TRUE_P0_COLOR, ls="-", lw=2.3, alpha=0.95,
            label=r"True $p_0(y \mid x=1.5 v_d)$", zorder=9
        )
        ax.plot(y_grid, pred_star_probe, color="black", lw=2.4, label=r"$p_{Q^\star}(y \mid x=1.5 v_d)$", zorder=10)
        ax.plot(y_grid, pred_temp_probe, color="#7f7f7f", ls=":", lw=1.2, label="Tempered Bayes pred.")

        for m_name, var_name, col, ls, lw, lbl in method_specs_2:
            snap_path = SNAPSHOTS_DIR / f"exp2_gaussian_d2_{m_name}_{var_name}_N{N_val}_dseed0_t20000.npz"
            if not snap_path.exists():
                continue
            snap = np.load(snap_path)
            if m_name.startswith("EFP"):
                lz = np.asarray(snap["log_z"][SEED_IDX], dtype=np.float64)
                if not np.all(np.isfinite(lz)):
                    continue
                _, qu1_m, _ = _eval_exp2_d2_tilt_on_grid(lz, u_plot, X_rot, y, sigma, tau, lam)
                wq_m = (qu1_m * du) / np.sum(qu1_m * du)
                pred_m = phi_y_u1 @ wq_m
                ax.plot(y_grid, pred_m, color=col, ls=ls, lw=lw, label=lbl, alpha=0.9, zorder=6)
            else:
                cloud_u1 = (np.asarray(snap["cloud_thinned"][SEED_IDX], dtype=np.float64) @ v_d).reshape(-1)
                finite_u1 = cloud_u1[np.isfinite(cloud_u1)]
                if len(finite_u1) >= 50:
                    thin_u1 = finite_u1[:: max(1, len(finite_u1) // 2048)]
                    pred_m = np.mean(_normal_pdf(y_grid[:, None], s_probe * thin_u1[None, :], sigma), axis=1)
                    ax.plot(y_grid, pred_m, color=col, ls=ls, lw=lw, label=lbl, alpha=0.85, zorder=5)

        ax.set_title(f"Predictive $p_Q(y \\mid x=1.5 v_d)$ vs. True $p_0$ ($N={N_val}$)")
        ax.set_xlim(-5.8, 5.8)
        ax.set_xlabel(r"Response $y$")
        if idx_n == 0:
            ax.set_ylabel(r"Predictive density $p_Q(y \mid x)$")
            ax.legend(loc="upper right", fontsize=6.2)
        ax.grid(True, alpha=0.25)

    # Panel (2, 3): Held-out test set marginal predictive mixture 1/n_test sum_j p_Q(y | x_test_j) at N = 4
    ax_test = axes[2, 3]
    X_test_rot = X_test @ R
    sub_test_rot = X_test_rot[:200]  # 200 held-out covariates
    # Exact marginal true data-generating density: since x ~ N(0, Sigma_d/d) and beta_pm^T (Sigma_d/d) beta_pm = 1.0,
    # marginally y = x^T beta_pm + eps ~ N(0, 1 + sigma^2). We also plot the finite-test-covariate mixture p_0:
    p0_marg_exact = _normal_pdf(y_grid, 0.0, math.sqrt(1.0 + sigma * sigma))
    ax_test.hist(y_test, bins=35, density=True, color="#cccccc", alpha=0.45, label=r"Held-out $y_{\mathrm{test}}$ hist.")
    ax_test.fill_between(y_grid, 0.0, p0_marg_exact, color=TRUE_P0_COLOR, alpha=0.14)
    ax_test.plot(
        y_grid, p0_marg_exact, color=TRUE_P0_COLOR, ls="-", lw=2.3,
        label=r"True marginal $p_0(y)$", zorder=9
    )

    u_sub = u_plot[::3]
    U1_s, U2_s = np.meshgrid(u_sub, u_sub, indexing="ij")
    u_pts = np.stack([U1_s.ravel(), U2_s.ravel()], axis=1)  # (G_s^2, 2)
    lin_pred_grid = sub_test_rot @ u_pts.T  # (200, G_s^2)

    def _marg_pred_from_q2d(q2d_full: np.ndarray) -> np.ndarray:
        q_s = q2d_full[::3, ::3].ravel()
        w_s = q_s / np.sum(q_s)
        acc = np.zeros_like(y_grid)
        for j in range(len(sub_test_rot)):
            acc += _normal_pdf(y_grid[:, None], lin_pred_grid[j][None, :], sigma) @ w_s
        return acc / float(len(sub_test_rot))

    ax_test.plot(y_grid, _marg_pred_from_q2d(q2d_star), color="black", lw=2.4, label=r"$p_{Q^\star}(y)$", zorder=10)
    for m_name, var_name, col, ls, lw, lbl in [
        ("EFP-MEADS", "main", "#8c564b", "-", 1.8, "EFP-MEADS ($N=4$)"),
        ("EFP", "main", "#1f77b4", "--", 1.5, "EFP ($N=4$)"),
        ("WGF", "main", "#2ca02c", ":", 1.6, "WGF ($N=4$)"),
        ("McLatchie2026-HMC-MEADS", "main", "#17becf", "-.", 1.5, "McLatchie2026-HMC-MEADS ($N=4$)"),
    ]:
        snap_path = SNAPSHOTS_DIR / f"exp2_gaussian_d2_{m_name}_{var_name}_N4_dseed0_t20000.npz"
        if not snap_path.exists():
            continue
        snap = np.load(snap_path)
        if m_name.startswith("EFP"):
            lz = np.asarray(snap["log_z"][SEED_IDX], dtype=np.float64)
            q2d_m, _, _ = _eval_exp2_d2_tilt_on_grid(lz, u_plot, X_rot, y, sigma, tau, lam)
            ax_test.plot(y_grid, _marg_pred_from_q2d(q2d_m), color=col, ls=ls, lw=lw, label=lbl, zorder=6)
        else:
            cloud_u = np.asarray(snap["cloud_thinned"][SEED_IDX], dtype=np.float64) @ R
            thin_u = cloud_u[:: max(1, len(cloud_u) // 400)]
            lin_c = (sub_test_rot @ thin_u.T).ravel()
            pred_c = np.mean(_normal_pdf(y_grid[:, None], lin_c[None, :], sigma), axis=1)
            ax_test.plot(y_grid, pred_c, color=col, ls=ls, lw=lw, label=lbl, zorder=5)

    ax_test.set_title(f"Held-Out Marginal Predictive $p_Q(y)$ ($N=4$, seed={RUN_SEED_VAL})")
    ax_test.set_xlim(-5.8, 5.8)
    ax_test.set_xlabel(r"Held-out response $y_{\mathrm{test}}$")
    ax_test.legend(loc="upper right", fontsize=6.2)
    ax_test.grid(True, alpha=0.25)

    fig.suptitle(
        f"Experiment 2 ($d=2$ Gaussian Linear Regression, $\\lambda=\\sqrt{{n}}=8$, $t=20,000$, `dataset_seed=0`, `run_seed={RUN_SEED_VAL}`): "
        "Single-Seed Posterior $Q(\\theta)$, Predictive $p_Q(y \\mid x)$, and True Data-Generating Density $p_0$",
        fontsize=11.5,
        fontweight="bold",
    )
    for ext in ("pdf", "png"):
        fig.savefig(FIGURES_DIR / f"fig2_post_pred_exp2_d2.{ext}", bbox_inches="tight")
    plt.close(fig)
    print("Saved figures/fig2_post_pred_exp2_d2.{pdf,png}")


# ===========================================================================
# 3. Experiment 3 (d = 2 Funnel-Pinch): Posterior Q(nu, s) & Predictive p_Q(y)
# ===========================================================================

def _eval_exp3_marginals_and_predictive(
    log_z: np.ndarray,
    pre: dict,
    lam: float,
    n: int,
    nu_plot: np.ndarray,
    y_grid: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """From a tilt log_z on the Exp 3 adaptive 2-D quadrature grid, compute:
      - 1-D marginal density q_nu(nu_plot)
      - 1-D marginal density q_s(s_grid) on `pre['s_grid']`
      - 1-D predictive density p_Q(y_grid)
      - 2-D regular grid density q_2d(nu_plot, s_grid) for contour plotting
    """
    log_w = np.asarray(pre["log_w"], dtype=np.float64)
    log_prior = np.asarray(pre["log_prior"], dtype=np.float64)
    Phi = np.asarray(pre["Phi"], dtype=np.float64)
    nu_all = np.asarray(pre["nu"], dtype=np.float64)
    v_all = np.asarray(pre["v"], dtype=np.float64)
    s_grid = np.asarray(pre["s_grid"], dtype=np.float64)
    w_s = np.asarray(pre["w_s"], dtype=np.float64)
    w_nu = np.asarray(pre["w_nu"], dtype=np.float64)
    row_slices = np.asarray(pre["row_slices"], dtype=np.int64)

    z = np.exp(log_z)
    ell = log_prior + (lam / float(n)) * (Phi @ (1.0 / z))
    log_Z = float(logsumexp(log_w + ell))
    log_q = ell - log_Z
    q_all = np.exp(log_q)
    wq_all = np.exp(log_w + log_q)  # sums to 1

    M_s = len(s_grid)
    q_s = np.zeros(M_s, dtype=np.float64)
    q_2d = np.zeros((len(nu_plot), M_s), dtype=np.float64)
    for r_i in range(M_s):
        st, en = int(row_slices[r_i, 0]), int(row_slices[r_i, 1])
        q_row = q_all[st:en]
        wnu_row = w_nu[st:en]
        nu_row = nu_all[st:en]
        q_s[r_i] = float(np.sum(wnu_row * q_row))
        q_2d[:, r_i] = np.interp(nu_plot, nu_row, q_row, left=0.0, right=0.0)

    q_nu = q_2d @ w_s

    keep = wq_all > 1e-11
    wq_k = wq_all[keep]
    wq_k = wq_k / np.sum(wq_k)
    nu_k = nu_all[keep]
    std_k = np.sqrt(v_all[keep])
    pred_y = _normal_pdf(y_grid[:, None], nu_k[None, :], std_k[None, :]) @ wq_k

    return q_nu, q_s, pred_y, q_2d


def generate_exp3_posterior_predictive_figure() -> None:
    """Plot Exp. 3 d=2 funnel-pinch benchmark 2-D posterior (nu, s), 1-D marginals Q(nu) and Q(s),
    and 1-D predictive density p_Q(y) (both linear scale and log10 scale) for single seed (run_seed = 10, t = 20,000),
    highlighting the true data-generating density p_0(y) and true component atoms.
    """
    nu_plot = np.linspace(-2.8, 2.2, 401, dtype=np.float64)
    y_grid = np.linspace(-3.0, 2.5, 901, dtype=np.float64)

    fig, axes = plt.subplots(5, 4, figsize=(17.0, 16.8), constrained_layout=True)

    method_specs_3 = [
        ("EFP", "main", "#1f77b4", "-", 1.7, "EFP (GHMC+jump)"),
        ("EFP-MEADS", "main", "#8c564b", "-", 1.9, "EFP-MEADS"),
        ("EFP-GHMC-P", "main", "#17becf", "--", 1.5, "EFP-GHMC-P"),
        ("EFP-PoisGibbs", "main", "#9467bd", "-.", 1.5, "EFP-PoisGibbs"),
        ("EFP-ULA", "main", "#ff7f0e", ":", 1.4, "EFP-ULA"),
        ("WGF", "main", "#2ca02c", ":", 1.6, "WGF"),
        ("McLatchie2026", "main", "#d62728", "--", 1.6, "McLatchie2026 (Gibbs)"),
    ]

    # True component atoms in (nu, s = log v) space:
    # Component 1 (w=0.75): nu = -1.0, sigma = 0.30 => s = log(0.09) = -2.4079
    # Component 2 (w=0.25): nu = +1.0, sigma = 0.01 => s = log(0.0001) = -9.2103
    nu_true_1, s_true_1 = -1.0, math.log(0.30 ** 2)
    nu_true_2, s_true_2 = +1.0, math.log(0.01 ** 2)

    for b_idx, b_v in enumerate((0.04, 0.004)):
        _, ds, ref, pre = make_exp3_model_and_ref(b_v=b_v, dataset_seed=0)
        y_obs = np.asarray(ds["y"], dtype=np.float64)
        n = len(y_obs)
        lam = float(ds["lam"])
        s_grid = np.asarray(pre["s_grid"], dtype=np.float64)
        log_z_star = np.asarray(ref["log_z_star"], dtype=np.float64)

        q_nu_star, q_s_star, pred_star, q2d_star = _eval_exp3_marginals_and_predictive(
            log_z_star, pre, lam, n, nu_plot, y_grid
        )
        p0_y = _mixture_pdf(y_grid, ds["p0_weights"], ds["p0_means"], ds["p0_stds"])
        p0_nu = _mixture_pdf(nu_plot, ds["p0_weights"], ds["p0_means"], ds["p0_stds"])

        for n_idx, N_val in enumerate((4, 64)):
            col_base = 2 * b_idx + n_idx
            ax_2d = axes[0, col_base]
            ax_nu = axes[1, col_base]
            ax_s = axes[2, col_base]
            ax_pred_lin = axes[3, col_base]
            ax_pred_log = axes[4, col_base]

            # Row 0: 2-D log-density contour of Q*(nu, s) + EFP-MEADS contours & particle bank + McLatchie2026 cloud
            NU_G, S_G = np.meshgrid(nu_plot, s_grid, indexing="ij")
            log_q2d_star = np.log10(np.maximum(q2d_star, 1e-12))
            levels_2d = np.linspace(-3.5, float(np.max(log_q2d_star)) - 0.15, 7)
            ax_2d.contourf(NU_G, S_G, log_q2d_star, levels=levels_2d, cmap="Blues", alpha=0.35)
            ax_2d.contour(NU_G, S_G, log_q2d_star, levels=levels_2d, colors="black", linewidths=1.1)

            # Mark True component atoms on 2-D Posterior plot
            ax_2d.scatter(
                [nu_true_1], [s_true_1], s=110, marker="*", c=TRUE_P0_COLOR, edgecolors="black", linewidths=0.7,
                zorder=12, label=r"True comp. 1 ($w_0=0.75$)"
            )
            ax_2d.scatter(
                [nu_true_2], [s_true_2], s=85, marker="*", c="#fdae6b", edgecolors="black", linewidths=0.7,
                zorder=12, label=r"True comp. 2 ($w_0=0.25$)"
            )

            snap_mc = SNAPSHOTS_DIR / f"exp3_bv_{b_v}_McLatchie2026_main_N{N_val}_dseed0_t20000.npz"
            if snap_mc.exists():
                c_mc = np.load(snap_mc)["cloud_thinned"][SEED_IDX]
                sub_mc = c_mc[:: max(1, len(c_mc) // 800)]
                ax_2d.scatter(sub_mc[:, 0], sub_mc[:, 1], s=4, c="#d62728", alpha=0.22, label="McLatchie2026 cloud")

            snap_meads = SNAPSHOTS_DIR / f"exp3_bv_{b_v}_EFP-MEADS_main_N{N_val}_dseed0_t20000.npz"
            if snap_meads.exists():
                s_m = np.load(snap_meads)
                lz_m = np.asarray(s_m["log_z"][SEED_IDX], dtype=np.float64)
                _, _, _, q2d_m = _eval_exp3_marginals_and_predictive(lz_m, pre, lam, n, nu_plot, y_grid)
                ax_2d.contour(
                    NU_G, S_G, np.log10(np.maximum(q2d_m, 1e-12)),
                    levels=levels_2d, colors="#8c564b", linewidths=1.3, linestyles="--"
                )
                th_b = np.asarray(s_m["theta_bank"][SEED_IDX], dtype=np.float64)
                ax_2d.scatter(
                    th_b[:, 0], th_b[:, 1],
                    s=24, c="#8c564b", edgecolors="white", linewidths=0.5, zorder=9, label=f"EFP-MEADS bank ($N={N_val}$)"
                )

            ax_2d.set_title(f"Exp 3 ($b_v={b_v}, N={N_val}$): 2-D Posterior $\\log_{{10}} Q(\\nu, s)$")
            ax_2d.set_xlim(-2.5, 2.0)
            ax_2d.set_ylim(-12.5, 1.5)
            ax_2d.set_xlabel(r"Location $\nu$")
            if col_base == 0:
                ax_2d.set_ylabel(r"Log-variance $s = \log v$")
                ax_2d.legend(loc="lower left", fontsize=6.1)
            ax_2d.grid(True, alpha=0.2)

            # Row 1: 1-D Marginal Q(nu) + True data-generating density p_0 & component locations
            ax_nu.fill_between(nu_plot, 0.0, p0_nu, color=TRUE_P0_COLOR, alpha=0.12)
            ax_nu.plot(nu_plot, p0_nu, color=TRUE_P0_COLOR, ls="-", lw=1.8, alpha=0.80, label=r"True data density $p_0(\cdot)$")
            ax_nu.axvline(nu_true_1, color=TRUE_P0_COLOR, ls=":", lw=1.2, alpha=0.8)
            ax_nu.axvline(nu_true_2, color=TRUE_P0_COLOR, ls=":", lw=1.2, alpha=0.8)
            ax_nu.plot(nu_plot, q_nu_star, color="black", lw=2.3, label=r"$Q^\star(\nu)$", zorder=10)

            # Row 2: 1-D Marginal Q(s) + True component log-variances s_1, s_2
            ax_s.axvline(s_true_1, color=TRUE_P0_COLOR, ls=":", lw=1.4, alpha=0.9, label=r"True $s_1=\log(0.3^2)$ ($w_0=0.75$)")
            ax_s.axvline(s_true_2, color="#fdae6b", ls=":", lw=1.4, alpha=0.95, label=r"True $s_2=\log(0.01^2)$ ($w_0=0.25$)")
            ax_s.plot(s_grid, q_s_star, color="black", lw=2.3, label=r"$Q^\star(s)$", zorder=10)

            # Row 3: 1-D Linear-Scale Predictive p_Q(y) vs True data-generating p_0(y)
            ax_pred_lin.fill_between(y_grid, 0.0, p0_y, color=TRUE_P0_COLOR, alpha=0.15)
            ax_pred_lin.plot(
                y_grid, p0_y, color=TRUE_P0_COLOR, ls="-", lw=2.2, alpha=0.95,
                label=r"True data-generating $p_0(y)$", zorder=9
            )
            ax_pred_lin.plot(y_grid, pred_star, color="black", lw=2.4, label=r"$p_{Q^\star}(y)$ (exact fixed point)", zorder=10)
            ax_pred_lin.plot(y_obs, np.full_like(y_obs, 0.04), "|", color="black", markersize=6, alpha=0.6, label="Observed $y_{1:16}$")

            # Row 4: 1-D Log10-Scale Predictive log10 p_Q(y) vs True log10 p_0(y)
            log_p0_y = np.log10(np.maximum(p0_y, 1e-6))
            ax_pred_log.fill_between(y_grid, -4.0, log_p0_y, color=TRUE_P0_COLOR, alpha=0.12)
            ax_pred_log.plot(
                y_grid, log_p0_y, color=TRUE_P0_COLOR, ls="-", lw=2.2, alpha=0.95,
                label=r"True $\log_{10} p_0(y)$", zorder=9
            )
            ax_pred_log.plot(y_grid, np.log10(np.maximum(pred_star, 1e-6)), color="black", lw=2.4, label=r"$\log_{10} p_{Q^\star}(y)$", zorder=10)
            ax_pred_log.plot(y_obs, np.full_like(y_obs, -3.8), "|", color="black", markersize=6, alpha=0.6, label="Observed $y_{1:16}$")

            for m_name, var_name, col, ls, lw, lbl in method_specs_3:
                snap_path = SNAPSHOTS_DIR / f"exp3_bv_{b_v}_{m_name}_{var_name}_N{N_val}_dseed0_t20000.npz"
                if not snap_path.exists():
                    continue
                snap = np.load(snap_path)
                if m_name.startswith("EFP"):
                    lz = np.asarray(snap["log_z"][SEED_IDX], dtype=np.float64)
                    if not np.all(np.isfinite(lz)):
                        continue
                    q_nu_m, q_s_m, pred_m, _ = _eval_exp3_marginals_and_predictive(
                        lz, pre, lam, n, nu_plot, y_grid
                    )
                    ax_nu.plot(nu_plot, q_nu_m, color=col, ls=ls, lw=lw, label=lbl, alpha=0.9, zorder=6)
                    ax_s.plot(s_grid, q_s_m, color=col, ls=ls, lw=lw, label=lbl, alpha=0.9, zorder=6)
                    ax_pred_lin.plot(y_grid, pred_m, color=col, ls=ls, lw=lw, label=lbl, alpha=0.9, zorder=6)
                    ax_pred_log.plot(y_grid, np.log10(np.maximum(pred_m, 1e-6)), color=col, ls=ls, lw=lw, label=lbl, alpha=0.9, zorder=6)
                else:
                    cloud = np.asarray(snap["cloud_thinned"][SEED_IDX], dtype=np.float64)
                    valid = np.all(np.isfinite(cloud), axis=1)
                    cloud = cloud[valid]
                    if len(cloud) < 50:
                        continue
                    try:
                        kde_nu = gaussian_kde(cloud[:, 0], bw_method=0.06)
                        ax_nu.plot(nu_plot, kde_nu(nu_plot), color=col, ls=ls, lw=lw, label=lbl, alpha=0.85, zorder=5)
                    except Exception:
                        pass
                    try:
                        kde_s = gaussian_kde(cloud[:, 1], bw_method=0.06)
                        ax_s.plot(s_grid, kde_s(s_grid), color=col, ls=ls, lw=lw, label=lbl, alpha=0.85, zorder=5)
                    except Exception:
                        pass
                    thin_c = cloud[:: max(1, len(cloud) // 2048)]
                    std_c = np.exp(0.5 * np.clip(thin_c[:, 1], -30.0, 20.0))
                    pred_m = np.mean(_normal_pdf(y_grid[:, None], thin_c[:, 0][None, :], std_c[None, :]), axis=1)
                    ax_pred_lin.plot(y_grid, pred_m, color=col, ls=ls, lw=lw, label=lbl, alpha=0.85, zorder=5)
                    ax_pred_log.plot(y_grid, np.log10(np.maximum(pred_m, 1e-6)), color=col, ls=ls, lw=lw, label=lbl, alpha=0.85, zorder=5)

            ax_nu.set_title(f"Marginal Posterior $Q(\\nu)$ ($b_v={b_v}, N={N_val}$)")
            ax_nu.set_xlim(-2.5, 2.0)
            ax_nu.set_ylim(0.0, min(float(np.max(q_nu_star)) * 1.35, 14.0))
            ax_nu.set_xlabel(r"Location $\nu$")
            if col_base == 0:
                ax_nu.set_ylabel(r"Marginal density $Q(\nu)$")
                ax_nu.legend(loc="upper right", fontsize=6.1)
            ax_nu.grid(True, alpha=0.25)

            ax_s.set_title(f"Marginal Posterior $Q(s)$ ($b_v={b_v}, N={N_val}$)")
            ax_s.set_xlim(-13.0, 1.0)
            ax_s.set_ylim(0.0, min(float(np.max(q_s_star)) * 1.45, 0.85))
            ax_s.set_xlabel(r"Log-variance $s = \log v$")
            if col_base == 0:
                ax_s.set_ylabel(r"Marginal density $Q(s)$")
                ax_s.legend(loc="upper left", fontsize=6.1)
            ax_s.grid(True, alpha=0.25)

            ax_pred_lin.set_title(f"Linear Predictive $p_Q(y)$ vs. True $p_0(y)$ ($b_v={b_v}, N={N_val}$)")
            ax_pred_lin.set_xlim(-2.8, 2.2)
            ax_pred_lin.set_ylim(0.0, float(np.max(pred_star)) * 1.35)
            ax_pred_lin.set_xlabel(r"Observation $y$")
            if col_base == 0:
                ax_pred_lin.set_ylabel(r"Predictive density $p_Q(y)$")
                ax_pred_lin.legend(loc="upper left", fontsize=6.1)
            ax_pred_lin.grid(True, alpha=0.25)

            ax_pred_log.set_title(f"Log-Predictive $\\log_{{10}} p_Q(y)$ vs. True $\\log_{{10}} p_0(y)$ ($b_v={b_v}, N={N_val}$)")
            ax_pred_log.set_xlim(-2.8, 2.2)
            ax_pred_log.set_ylim(-4.0, 1.4)
            ax_pred_log.set_xlabel(r"Observation $y$")
            if col_base == 0:
                ax_pred_log.set_ylabel(r"Log-predictive $\log_{10} p_Q(y)$")
                ax_pred_log.legend(loc="lower left", fontsize=6.1)
            ax_pred_log.grid(True, alpha=0.25)

    fig.suptitle(
        f"Experiment 3 ($d=2$ Funnel-Pinch Benchmark, $\\lambda=\\sqrt{{n}}=4$, $t=20,000$, `dataset_seed=0`, `run_seed={RUN_SEED_VAL}`): "
        "Single-Seed 2-D Posterior $Q(\\nu, s)$, Marginals $Q(\\nu), Q(s)$, Predictive $p_Q(y)$, and True Data-Generating Density $p_0(y)$",
        fontsize=11.5,
        fontweight="bold",
    )
    for ext in ("pdf", "png"):
        fig.savefig(FIGURES_DIR / f"fig3_post_pred_exp3.{ext}", bbox_inches="tight")
    plt.close(fig)
    print("Saved figures/fig3_post_pred_exp3.{pdf,png}")


# ===========================================================================
# 4. Focused Comparison Figures (1 Best EFP, 1 Best McLatchie, 1 WGF,
#    with Separate 2-D Density Panels per Method and Per-N / Per-Cell Files)
# ===========================================================================

def generate_exp1_focused_figures() -> None:
    """Generate separate focused figures for Exp. 1 `smooth` and `separated`:
      - `figures/fig1_focused_smooth.{pdf,png}`
      - `figures/fig1_focused_separated.{pdf,png}`
    comparing only the best EFP (`EFP (MALA+jump, p_J=0.2)`), best McLatchie
    (`McLatchie2026 (Blocked Gibbs on Theta^N)`), and `WGF (ULA on Theta^N)` against
    `Q*` and the true data-generating density `p_0(y)`.
    """
    Ns = [1, 4, 8, 64]
    y_grid = np.linspace(-5.5, 5.5, 801, dtype=np.float64)

    focused_specs_1 = [
        ("EFP", "main", "#1f77b4", "-", 2.1, r"EFP (MALA+jump, $p_J=0.2$)"),
        ("McLatchie2026", "main", "#d62728", "--", 1.9, r"McLatchie2026 (Blocked Gibbs on $\Theta^N$)"),
        ("WGF", "main", "#2ca02c", "-.", 1.8, r"WGF (ULA on $\Theta^N$)"),
    ]

    for target in ("smooth", "separated"):
        _, ds, ref, pre = make_exp1_model_and_ref(target=target, dataset_seed=0)
        x_obs = np.asarray(ds["x"], dtype=np.float64)
        n = len(x_obs)
        lam = float(ds["lam"])
        s0 = float(ds["s0"])
        tau = float(ds["tau"])
        theta_grid = np.asarray(pre["grid"], dtype=np.float64)
        w_grid = np.asarray(pre["w"], dtype=np.float64)
        log_w_grid = np.asarray(pre["log_w"], dtype=np.float64)
        log_prior = np.asarray(pre["log_prior"], dtype=np.float64)
        Phi = np.asarray(pre["Phi"], dtype=np.float64)

        q_star = np.asarray(ref["q_star"], dtype=np.float64)
        wq_star = w_grid * q_star
        wq_star = wq_star / np.sum(wq_star)
        phi_y_theta = _normal_pdf(y_grid[:, None], theta_grid[None, :], s0)
        pred_star = phi_y_theta @ wq_star
        p0_y = _mixture_pdf(y_grid, ds["p0_weights"], ds["p0_means"], ds["p0_stds"])

        th_mask = (theta_grid >= -3.8) & (theta_grid <= 3.8)
        th_sub = theta_grid[th_mask]
        p0_on_th = _mixture_pdf(th_sub, ds["p0_weights"], ds["p0_means"], ds["p0_stds"])
        true_mix_th = (
            _normal_pdf(th_sub, 0.0, math.sqrt(max(float(ds["p0_stds"][0]) ** 2 - s0 * s0, 1e-6)))
            if target == "smooth"
            else None
        )

        m_temp = float(ref["m1_qn1"])
        v_temp = float(ref["v1_qn1"])
        q_temp = _normal_pdf(theta_grid, m_temp, math.sqrt(v_temp))
        pred_temp = _normal_pdf(y_grid, m_temp, math.sqrt(s0 * s0 + v_temp))

        v_bayes = 1.0 / ((1.0 / (tau * tau)) + (n / (s0 * s0)))
        m_bayes = v_bayes * (float(np.sum(x_obs)) / (s0 * s0))
        q_bayes = _normal_pdf(theta_grid, m_bayes, math.sqrt(v_bayes))

        fig, axes = plt.subplots(2, 4, figsize=(16.5, 7.2), constrained_layout=True)

        for c_idx, N in enumerate(Ns):
            ax_post = axes[0, c_idx]
            ax_pred = axes[1, c_idx]

            ax_post.fill_between(th_sub, 0.0, p0_on_th, color=TRUE_P0_COLOR, alpha=0.12)
            ax_post.plot(
                th_sub, p0_on_th, color=TRUE_P0_COLOR, ls="-", lw=2.0, alpha=0.85,
                label=r"True data density $p_0(\cdot)$", zorder=3
            )
            if target == "smooth" and true_mix_th is not None:
                ax_post.plot(
                    th_sub, true_mix_th, color="#66a61e", ls="--", lw=1.6,
                    label=r"True mixing $P_0(\theta)=\mathcal{N}(0,3)$", zorder=4
                )
            else:
                ax_post.axvline(-1.5, color=TRUE_P0_COLOR, ls=":", lw=1.3, alpha=0.85, label=r"True atoms $\theta_0 \in \{-1.5,+1.5\}$")
                ax_post.axvline(+1.5, color=TRUE_P0_COLOR, ls=":", lw=1.3, alpha=0.85)

            ax_post.plot(th_sub, q_star[th_mask], color="black", lw=2.5, label=r"$Q^\star$ (exact fixed point)", zorder=10)
            ax_post.plot(th_sub, q_temp[th_mask], color="#7f7f7f", ls=":", lw=1.2, label=r"Tempered Bayes ($\lambda=\sqrt{n}=8$)")
            if c_idx == 0:
                ax_post.plot(th_sub, q_bayes[th_mask], color="#bcbd22", ls="--", lw=1.1, label=r"Standard Bayes ($\lambda=n=64$)")

            ax_pred.fill_between(y_grid, 0.0, p0_y, color=TRUE_P0_COLOR, alpha=0.15)
            ax_pred.plot(
                y_grid, p0_y, color=TRUE_P0_COLOR, ls="-", lw=2.3, alpha=0.95,
                label=r"True data-generating $p_0(y)$", zorder=9
            )
            ax_pred.plot(y_grid, pred_star, color="black", lw=2.5, label=r"$p_{Q^\star}(y)$ (exact fixed point)", zorder=10)
            ax_pred.plot(y_grid, pred_temp, color="#7f7f7f", ls=":", lw=1.2, label=r"Tempered Bayes pred. ($\lambda=\sqrt{n}$)")
            ax_pred.plot(x_obs, np.full_like(x_obs, 0.008), "|", color="black", alpha=0.40, markersize=5, label=r"Observed $x_{1:64}$")

            for m_name, var_name, col, ls, lw, lbl in focused_specs_1:
                snap_path = SNAPSHOTS_DIR / f"exp1_{target}_{m_name}_{var_name}_N{N}_dseed0_t20000.npz"
                if not snap_path.exists():
                    continue
                snap = np.load(snap_path)
                if m_name.startswith("EFP"):
                    log_z_s = np.asarray(snap["log_z"][SEED_IDX], dtype=np.float64)
                    if not np.all(np.isfinite(log_z_s)):
                        continue
                    z_s = np.exp(log_z_s)
                    log_unnorm = log_prior + (lam / float(n)) * (Phi @ (1.0 / z_s))
                    log_Z_norm = float(logsumexp(log_w_grid + log_unnorm))
                    q_m = np.exp(log_unnorm - log_Z_norm)
                    wq_m = (w_grid * q_m) / np.sum(w_grid * q_m)
                    pred_m = phi_y_theta @ wq_m
                    ax_post.plot(th_sub, q_m[th_mask], color=col, ls=ls, lw=lw, label=lbl, zorder=7)
                    ax_pred.plot(y_grid, pred_m, color=col, ls=ls, lw=lw, label=lbl, zorder=7)
                else:
                    cloud_s = np.asarray(snap["cloud_thinned"][SEED_IDX], dtype=np.float64).reshape(-1)
                    finite_c = cloud_s[np.isfinite(cloud_s)]
                    if len(finite_c) < 50:
                        continue
                    try:
                        kde = gaussian_kde(finite_c, bw_method=0.06)
                        ax_post.plot(th_sub, kde(th_sub), color=col, ls=ls, lw=lw, label=lbl, zorder=6)
                    except Exception:
                        pass
                    thin_c = finite_c[:: max(1, len(finite_c) // 2048)]
                    pred_m = np.mean(_normal_pdf(y_grid[:, None], thin_c[None, :], s0), axis=1)
                    ax_pred.plot(y_grid, pred_m, color=col, ls=ls, lw=lw, label=lbl, zorder=6)

            ax_post.set_title(f"Exp 1 `{target}` ($N={N}$, seed={RUN_SEED_VAL}): Posterior $Q(\\theta)$")
            ax_post.set_xlim(-3.5, 3.5)
            if target == "separated":
                ax_post.set_ylim(0.0, 2.2)
            ax_post.grid(True, alpha=0.25)
            if c_idx == 0:
                ax_post.set_ylabel("Posterior density $Q(\\theta)$")
            ax_post.set_xlabel(r"Parameter $\theta$")

            ax_pred.set_title(f"Exp 1 `{target}` ($N={N}$, seed={RUN_SEED_VAL}): Predictive $p_Q(y)$ vs. True $p_0(y)$")
            ax_pred.set_xlim(-5.2, 5.2)
            ax_pred.grid(True, alpha=0.25)
            if c_idx == 0:
                ax_pred.set_ylabel("Predictive density $p_Q(y)$")
            ax_pred.set_xlabel(r"Observation $y$")

            if c_idx == 1:
                ax_post.legend(loc="upper right", frameon=True, fontsize=6.6)
                ax_pred.legend(loc="upper right", frameon=True, fontsize=6.6)

        fig.suptitle(
            f"Experiment 1 Focused Comparison (`{target}`, $d=1, \\lambda=\\sqrt{{n}}=8, t=20,000$, `dataset_seed=0`, `run_seed={RUN_SEED_VAL}`): "
            "Best EFP vs. Best McLatchie2026 vs. WGF vs. True $p_0(y)$",
            fontsize=11.5,
            fontweight="bold",
        )
        for ext in ("pdf", "png"):
            fig.savefig(FIGURES_DIR / f"fig1_focused_{target}.{ext}", bbox_inches="tight")
        plt.close(fig)
        print(f"Saved figures/fig1_focused_{target}.{{pdf,png}}")


def generate_exp2_d2_focused_per_N_figures() -> None:
    """Generate one focused figure per N in {4, 8, 64} for Exp. 2 d=2 Gaussian regression:
      - `figures/fig2_focused_d2_N4.{pdf,png}`
      - `figures/fig2_focused_d2_N8.{pdf,png}`
      - `figures/fig2_focused_d2_N64.{pdf,png}`
    Row 0 shows the 2-D posterior density Q(u_1, u_2) in 4 SEPARATE panels (no overlapping
    contours from different methods!):
      Col 0: Exact Fixed-Point Posterior Q*(u_1, u_2)
      Col 1: Best EFP (`EFP-MEADS (GHMC-MEADS+jump, p_J=0.2)`)
      Col 2: Best McLatchie (`McLatchie2026 (Conjugate Blocked Gibbs)`)
      Col 3: `WGF (ULA on Theta^N)`
    Row 1 compares the 1-D marginals Q(u_1), Q(u_2), conditional predictive p_Q(y | x = 1.5 v_d),
    and held-out marginal predictive p_Q(y) for those 3 focused methods against Q* and True p_0.
    """
    _, ds, ref = make_exp2_model_and_ref("gaussian", 2, dataset_seed=0)
    X = np.asarray(ds["X"], dtype=np.float64)
    y = np.asarray(ds["y"], dtype=np.float64)
    X_test = np.asarray(ds["X_test"], dtype=np.float64)
    y_test = np.asarray(ds["y_test"], dtype=np.float64)
    n = len(y)
    lam = float(ds["lam"])
    sigma = float(ds["sigma"])
    tau = float(ds["tau"])
    v_d = np.asarray(ds["v_d"], dtype=np.float64)
    beta_plus = np.asarray(ds["beta_plus"], dtype=np.float64)
    beta_minus = np.asarray(ds["beta_minus"], dtype=np.float64)
    R = np.asarray(ref["R"], dtype=np.float64)
    X_rot = X @ R

    u_plot = np.linspace(-3.8, 3.8, 181, dtype=np.float64)
    du = float(u_plot[1] - u_plot[0])
    U1, U2 = np.meshgrid(u_plot, u_plot, indexing="ij")

    log_z_star = np.asarray(ref["log_z_star"], dtype=np.float64)
    q2d_star, qu1_star, qu2_star = _eval_exp2_d2_tilt_on_grid(
        log_z_star, u_plot, X_rot, y, sigma, tau, lam
    )
    bp_u = R.T @ beta_plus
    bm_u = R.T @ beta_minus

    XtX_rot = X_rot.T @ X_rot
    Xty_rot = X_rot.T @ y
    prec_temp = (1.0 / (tau * tau)) * np.eye(2) + (lam / float(n)) * XtX_rot / (sigma * sigma)
    cov_temp = np.linalg.inv(prec_temp)
    mean_temp = cov_temp @ ((lam / float(n)) * Xty_rot / (sigma * sigma))

    qu1_temp = _normal_pdf(u_plot, float(mean_temp[0]), math.sqrt(float(cov_temp[0, 0])))

    y_grid = np.linspace(-6.0, 6.0, 601, dtype=np.float64)
    s_probe = 1.5
    p0_probe = 0.75 * _normal_pdf(y_grid, s_probe * float(bm_u[0]), sigma) + 0.25 * _normal_pdf(
        y_grid, s_probe * float(bp_u[0]), sigma
    )
    phi_y_u1 = _normal_pdf(y_grid[:, None], s_probe * u_plot[None, :], sigma)
    wq_u1_star = (qu1_star * du) / np.sum(qu1_star * du)
    pred_star_probe = phi_y_u1 @ wq_u1_star
    pred_temp_probe = _normal_pdf(
        y_grid, s_probe * float(mean_temp[0]), math.sqrt(sigma * sigma + (s_probe ** 2) * float(cov_temp[0, 0]))
    )
    p0_marg_exact = _normal_pdf(y_grid, 0.0, math.sqrt(1.0 + sigma * sigma))

    X_test_rot = X_test @ R
    sub_test_rot = X_test_rot[:200]
    u_sub = u_plot[::3]
    U1_s, U2_s = np.meshgrid(u_sub, u_sub, indexing="ij")
    u_pts = np.stack([U1_s.ravel(), U2_s.ravel()], axis=1)
    lin_pred_grid = sub_test_rot @ u_pts.T

    def _marg_pred_from_q2d(q2d_full: np.ndarray) -> np.ndarray:
        q_s = q2d_full[::3, ::3].ravel()
        w_s = q_s / np.sum(q_s)
        acc = np.zeros_like(y_grid)
        for j in range(len(sub_test_rot)):
            acc += _normal_pdf(y_grid[:, None], lin_pred_grid[j][None, :], sigma) @ w_s
        return acc / float(len(sub_test_rot))

    pred_star_marg = _marg_pred_from_q2d(q2d_star)

    focused_specs_2 = [
        ("EFP-MEADS", "main", "#1f77b4", "-", 2.1, r"EFP-MEADS (GHMC-MEADS+jump, $p_J=0.2$)", "Blues"),
        ("McLatchie2026", "main", "#d62728", "--", 1.9, r"McLatchie2026 (Conjugate Blocked Gibbs)", "Reds"),
        ("WGF", "main", "#2ca02c", "-.", 1.8, r"WGF (ULA on $\Theta^N$)", "Greens"),
    ]
    zmax_ref = float(np.max(q2d_star))
    levels_2d = np.linspace(0.05 * zmax_ref, 0.95 * zmax_ref, 8)

    for N_val in (4, 8, 64):
        fig, axes = plt.subplots(2, 4, figsize=(16.8, 8.2), constrained_layout=True)

        # Row 0, Col 0: Exact Fixed-Point Posterior Q*(u_1, u_2) alone
        ax0 = axes[0, 0]
        ax0.contourf(U1, U2, q2d_star, levels=levels_2d, cmap="Greys", alpha=0.55, extend="max")
        ax0.contour(U1, U2, q2d_star, levels=levels_2d, colors="black", linewidths=1.3)
        ax0.scatter([bm_u[0]], [bm_u[1]], s=110, marker="*", c=TRUE_P0_COLOR, edgecolors="black", linewidths=0.7, zorder=12, label=r"True $\beta_-$ ($w_0=0.75$)")
        ax0.scatter([bp_u[0]], [bp_u[1]], s=75, marker="*", c="#fdae6b", edgecolors="black", linewidths=0.7, zorder=12, label=r"True $\beta_+$ ($w_0=0.25$)")
        ax0.axvline(0.0, color="gray", ls=":", lw=0.8)
        ax0.set_xlim(-3.2, 3.2)
        ax0.set_ylim(-2.5, 2.5)
        ax0.set_title(r"Exact Reference Posterior $Q^\star(u_1, u_2)$")
        ax0.set_xlabel(r"Mode axis $u_1 = v_d^\top \theta$")
        ax0.set_ylabel(r"Orthogonal axis $u_2 = v_\perp^\top \theta$")
        ax0.legend(loc="upper right", fontsize=6.6)
        ax0.grid(True, alpha=0.2)

        # Row 1 setup: 1-D marginals & predictives
        ax_u1 = axes[1, 0]
        ax_u2 = axes[1, 1]
        ax_pr = axes[1, 2]
        ax_mg = axes[1, 3]

        ax_u1.axvline(float(bm_u[0]), color=TRUE_P0_COLOR, ls=":", lw=1.4, alpha=0.85, label=r"True $u_{1,-}$ ($w_0=0.75$)")
        ax_u1.axvline(float(bp_u[0]), color="#fdae6b", ls=":", lw=1.4, alpha=0.95, label=r"True $u_{1,+}$ ($w_0=0.25$)")
        ax_u1.plot(u_plot, qu1_star, color="black", lw=2.5, label=r"$Q^\star(u_1)$ (exact fixed point)", zorder=10)
        ax_u1.plot(u_plot, qu1_temp, color="#7f7f7f", ls=":", lw=1.2, label=r"Tempered Bayes ($\lambda=8$)")

        ax_u2.axvline(0.0, color=TRUE_P0_COLOR, ls=":", lw=1.4, alpha=0.85, label=r"True $u_2 = 0$")
        ax_u2.plot(u_plot, qu2_star, color="black", lw=2.5, label=r"$Q^\star(u_2)$ (exact fixed point)", zorder=10)

        ax_pr.fill_between(y_grid, 0.0, p0_probe, color=TRUE_P0_COLOR, alpha=0.15)
        ax_pr.plot(y_grid, p0_probe, color=TRUE_P0_COLOR, ls="-", lw=2.3, label=r"True $p_0(y \mid x=1.5 v_d)$", zorder=9)
        ax_pr.plot(y_grid, pred_star_probe, color="black", lw=2.5, label=r"$p_{Q^\star}(y \mid x=1.5 v_d)$", zorder=10)
        ax_pr.plot(y_grid, pred_temp_probe, color="#7f7f7f", ls=":", lw=1.2, label="Tempered Bayes pred.")

        ax_mg.hist(y_test, bins=35, density=True, color="#cccccc", alpha=0.45, label=r"Held-out $y_{\mathrm{test}}$ hist.")
        ax_mg.fill_between(y_grid, 0.0, p0_marg_exact, color=TRUE_P0_COLOR, alpha=0.14)
        ax_mg.plot(y_grid, p0_marg_exact, color=TRUE_P0_COLOR, ls="-", lw=2.3, label=r"True marginal $p_0(y)$", zorder=9)
        ax_mg.plot(y_grid, pred_star_marg, color="black", lw=2.5, label=r"$p_{Q^\star}(y)$ (exact fixed point)", zorder=10)

        # Row 0, Cols 1..3: Separate 2-D posterior panel for each method
        for m_idx, (m_name, var_name, col, ls, lw, lbl, cmap_name) in enumerate(focused_specs_2):
            ax_m = axes[0, m_idx + 1]
            snap_path = SNAPSHOTS_DIR / f"exp2_gaussian_d2_{m_name}_{var_name}_N{N_val}_dseed0_t20000.npz"
            ax_m.scatter([bm_u[0]], [bm_u[1]], s=110, marker="*", c=TRUE_P0_COLOR, edgecolors="black", linewidths=0.7, zorder=12)
            ax_m.scatter([bp_u[0]], [bp_u[1]], s=75, marker="*", c="#fdae6b", edgecolors="black", linewidths=0.7, zorder=12)

            if snap_path.exists():
                snap = np.load(snap_path)
                if m_name.startswith("EFP"):
                    lz = np.asarray(snap["log_z"][SEED_IDX], dtype=np.float64)
                    q2d_m, qu1_m, qu2_m = _eval_exp2_d2_tilt_on_grid(lz, u_plot, X_rot, y, sigma, tau, lam)
                    ax_m.contourf(U1, U2, q2d_m, levels=levels_2d, cmap=cmap_name, alpha=0.50, extend="max")
                    ax_m.contour(U1, U2, q2d_m, levels=levels_2d, colors=col, linewidths=1.3)
                    th_bank_u = np.asarray(snap["theta_bank"][SEED_IDX], dtype=np.float64) @ R
                    ax_m.scatter(
                        th_bank_u[:, 0], th_bank_u[:, 1],
                        s=26, c=col, edgecolors="white", linewidths=0.5, zorder=10,
                        label=f"Bank $\\theta_T$ ($N={N_val}$)"
                    )
                    ax_m.legend(loc="upper right", fontsize=6.6)

                    # 1-D marginals & predictives
                    ax_u1.plot(u_plot, qu1_m, color=col, ls=ls, lw=lw, label=lbl, zorder=7)
                    ax_u2.plot(u_plot, qu2_m, color=col, ls=ls, lw=lw, label=lbl, zorder=7)
                    wq_m = (qu1_m * du) / np.sum(qu1_m * du)
                    ax_pr.plot(y_grid, phi_y_u1 @ wq_m, color=col, ls=ls, lw=lw, label=lbl, zorder=7)
                    ax_mg.plot(y_grid, _marg_pred_from_q2d(q2d_m), color=col, ls=ls, lw=lw, label=lbl, zorder=7)
                else:
                    cloud_u = np.asarray(snap["cloud_thinned"][SEED_IDX], dtype=np.float64) @ R
                    sub_u = cloud_u[:: max(1, len(cloud_u) // 1500)]
                    try:
                        kde2 = gaussian_kde(sub_u.T, bw_method=0.14)
                        pts = np.vstack([U1.ravel(), U2.ravel()])
                        q2d_kde = kde2(pts).reshape(U1.shape)
                        ax_m.contourf(U1, U2, q2d_kde, levels=levels_2d, cmap=cmap_name, alpha=0.45, extend="max")
                        ax_m.contour(U1, U2, q2d_kde, levels=levels_2d, colors=col, linewidths=1.3)
                    except Exception:
                        pass
                    ax_m.scatter(sub_u[:, 0], sub_u[:, 1], s=4, c=col, alpha=0.22, label="Thinned cloud draws")
                    ax_m.legend(loc="upper right", fontsize=6.6)

                    # 1-D marginals & predictives
                    kde_u1 = gaussian_kde(cloud_u[:, 0], bw_method=0.08)
                    kde_u2 = gaussian_kde(cloud_u[:, 1], bw_method=0.10)
                    ax_u1.plot(u_plot, kde_u1(u_plot), color=col, ls=ls, lw=lw, label=lbl, zorder=6)
                    ax_u2.plot(u_plot, kde_u2(u_plot), color=col, ls=ls, lw=lw, label=lbl, zorder=6)
                    thin_u1 = cloud_u[:: max(1, len(cloud_u) // 2048), 0]
                    pred_m = np.mean(_normal_pdf(y_grid[:, None], s_probe * thin_u1[None, :], sigma), axis=1)
                    ax_pr.plot(y_grid, pred_m, color=col, ls=ls, lw=lw, label=lbl, zorder=6)
                    thin_u = cloud_u[:: max(1, len(cloud_u) // 400)]
                    lin_c = (sub_test_rot @ thin_u.T).ravel()
                    pred_c = np.mean(_normal_pdf(y_grid[:, None], lin_c[None, :], sigma), axis=1)
                    ax_mg.plot(y_grid, pred_c, color=col, ls=ls, lw=lw, label=lbl, zorder=6)

            ax_m.axvline(0.0, color="gray", ls=":", lw=0.8)
            ax_m.set_xlim(-3.2, 3.2)
            ax_m.set_ylim(-2.5, 2.5)
            ax_m.set_title(f"2-D Posterior $Q(u_1, u_2)$:\n{lbl}")
            ax_m.set_xlabel(r"Mode axis $u_1 = v_d^\top \theta$")
            ax_m.grid(True, alpha=0.2)

        ax_u1.set_title(f"Marginal Posterior $Q(u_1)$ ($N={N_val}$)")
        ax_u1.set_xlim(-3.5, 3.5)
        ax_u1.set_xlabel(r"Separation coordinate $u_1 = v_d^\top \theta$")
        ax_u1.set_ylabel("Marginal density $Q(u_1)$")
        ax_u1.legend(loc="upper right", fontsize=6.3)
        ax_u1.grid(True, alpha=0.25)

        ax_u2.set_title(f"Orthogonal Marginal $Q(u_2)$ ($N={N_val}$)")
        ax_u2.set_xlim(-2.5, 2.5)
        ax_u2.set_xlabel(r"Orthogonal coordinate $u_2 = v_\perp^\top \theta$")
        ax_u2.set_ylabel("Marginal density $Q(u_2)$")
        ax_u2.legend(loc="upper right", fontsize=6.3)
        ax_u2.grid(True, alpha=0.25)

        ax_pr.set_title(f"Conditional Predictive $p_Q(y \\mid x=1.5 v_d)$ ($N={N_val}$)")
        ax_pr.set_xlim(-5.8, 5.8)
        ax_pr.set_xlabel(r"Response $y$")
        ax_pr.set_ylabel(r"Predictive density $p_Q(y \mid x)$")
        ax_pr.legend(loc="upper right", fontsize=6.3)
        ax_pr.grid(True, alpha=0.25)

        ax_mg.set_title(f"Held-Out Marginal Predictive $p_Q(y)$ ($N={N_val}$)")
        ax_mg.set_xlim(-5.8, 5.8)
        ax_mg.set_xlabel(r"Held-out response $y_{\mathrm{test}}$")
        ax_mg.set_ylabel(r"Marginal predictive $p_Q(y)$")
        ax_mg.legend(loc="upper right", fontsize=6.3)
        ax_mg.grid(True, alpha=0.25)

        fig.suptitle(
            f"Experiment 2 Focused Comparison at $N={N_val}$ ($d=2$ Conjugate Gaussian Regression, $\\lambda=\\sqrt{{n}}=8, t=20,000$, `dataset_seed=0`, `run_seed={RUN_SEED_VAL}`):\n"
            "Row 1: Separate 2-D Posterior Densities $Q(u_1, u_2)$ per Method | Row 2: 1-D Marginals & Predictive Fits vs. True $p_0$",
            fontsize=11.0,
            fontweight="bold",
        )
        for ext in ("pdf", "png"):
            fig.savefig(FIGURES_DIR / f"fig2_focused_d2_N{N_val}.{ext}", bbox_inches="tight")
        plt.close(fig)
        print(f"Saved figures/fig2_focused_d2_N{N_val}.{{pdf,png}}")


def generate_exp3_focused_per_cell_figures() -> None:
    """Generate one focused figure per (b_v, N) cell in {(0.04, 4), (0.04, 64), (0.004, 4), (0.004, 64)}:
      - `figures/fig3_focused_bv0.04_N4.{pdf,png}`
      - `figures/fig3_focused_bv0.04_N64.{pdf,png}`
      - `figures/fig3_focused_bv0.004_N4.{pdf,png}`
      - `figures/fig3_focused_bv0.004_N64.{pdf,png}`
    Row 0 shows the 2-D log-posterior log10 Q(nu, s) in 4 SEPARATE panels (no overlapping
    contours from different methods!):
      Col 0: Exact Fixed-Point Posterior log10 Q*(nu, s)
      Col 1: Best EFP (`EFP-MEADS (GHMC-MEADS+jump, p_J=0.2)`)
      Col 2: Best McLatchie (`McLatchie2026 (Blocked Gibbs on Theta^N)`)
      Col 3: `WGF (ULA on Theta^N)`
    Row 1 compares the 1-D marginals Q(nu), Q(s), linear predictive p_Q(y), and log10 predictive
    log10 p_Q(y) for those 3 focused methods against Q* and True p_0(y).
    """
    nu_plot = np.linspace(-2.8, 2.2, 401, dtype=np.float64)
    y_grid = np.linspace(-3.0, 2.5, 901, dtype=np.float64)
    nu_true_1, s_true_1 = -1.0, math.log(0.30 ** 2)
    nu_true_2, s_true_2 = +1.0, math.log(0.01 ** 2)

    focused_specs_3 = [
        ("EFP-MEADS", "main", "#1f77b4", "-", 2.1, r"EFP-MEADS (GHMC-MEADS+jump, $p_J=0.2$)", "Blues"),
        ("McLatchie2026", "main", "#d62728", "--", 1.9, r"McLatchie2026 (Blocked Gibbs on $\Theta^N$)", "Reds"),
        ("WGF", "main", "#2ca02c", "-.", 1.8, r"WGF (ULA on $\Theta^N$)", "Greens"),
    ]

    for b_v in (0.04, 0.004):
        _, ds, ref, pre = make_exp3_model_and_ref(b_v=b_v, dataset_seed=0)
        y_obs = np.asarray(ds["y"], dtype=np.float64)
        n = len(y_obs)
        lam = float(ds["lam"])
        s_grid = np.asarray(pre["s_grid"], dtype=np.float64)
        log_z_star = np.asarray(ref["log_z_star"], dtype=np.float64)

        q_nu_star, q_s_star, pred_star, q2d_star = _eval_exp3_marginals_and_predictive(
            log_z_star, pre, lam, n, nu_plot, y_grid
        )
        p0_y = _mixture_pdf(y_grid, ds["p0_weights"], ds["p0_means"], ds["p0_stds"])
        p0_nu = _mixture_pdf(nu_plot, ds["p0_weights"], ds["p0_means"], ds["p0_stds"])

        NU_G, S_G = np.meshgrid(nu_plot, s_grid, indexing="ij")
        log_q2d_star = np.log10(np.maximum(q2d_star, 1e-12))
        levels_2d = np.linspace(-3.5, float(np.max(log_q2d_star)) - 0.15, 7)

        # Subsampled grid for fast 2-D KDE evaluation of cloud methods
        nu_kde_g = np.linspace(-2.6, 2.1, 141, dtype=np.float64)
        s_kde_g = np.linspace(-12.5, 1.5, 141, dtype=np.float64)
        NU_K, S_K = np.meshgrid(nu_kde_g, s_kde_g, indexing="ij")
        pts_k = np.vstack([NU_K.ravel(), S_K.ravel()])

        for N_val in (4, 64):
            fig, axes = plt.subplots(2, 4, figsize=(16.8, 8.4), constrained_layout=True)

            # Row 0, Col 0: Exact Fixed-Point Posterior log10 Q*(nu, s) alone
            ax0 = axes[0, 0]
            ax0.contourf(NU_G, S_G, log_q2d_star, levels=levels_2d, cmap="Greys", alpha=0.55, extend="max")
            ax0.contour(NU_G, S_G, log_q2d_star, levels=levels_2d, colors="black", linewidths=1.2)
            ax0.scatter([nu_true_1], [s_true_1], s=110, marker="*", c=TRUE_P0_COLOR, edgecolors="black", linewidths=0.7, zorder=12, label=r"True comp. 1 ($w_0=0.75$)")
            ax0.scatter([nu_true_2], [s_true_2], s=85, marker="*", c="#fdae6b", edgecolors="black", linewidths=0.7, zorder=12, label=r"True comp. 2 ($w_0=0.25$)")
            ax0.set_xlim(-2.5, 2.0)
            ax0.set_ylim(-12.5, 1.5)
            ax0.set_title(r"Exact Reference $\log_{10} Q^\star(\nu, s)$")
            ax0.set_xlabel(r"Location $\nu$")
            ax0.set_ylabel(r"Log-variance $s = \log v$")
            ax0.legend(loc="lower left", fontsize=6.4)
            ax0.grid(True, alpha=0.2)

            # Row 1 panels
            ax_nu = axes[1, 0]
            ax_s = axes[1, 1]
            ax_plin = axes[1, 2]
            ax_plog = axes[1, 3]

            ax_nu.fill_between(nu_plot, 0.0, p0_nu, color=TRUE_P0_COLOR, alpha=0.12)
            ax_nu.plot(nu_plot, p0_nu, color=TRUE_P0_COLOR, ls="-", lw=1.8, alpha=0.80, label=r"True data density $p_0(\cdot)$")
            ax_nu.axvline(nu_true_1, color=TRUE_P0_COLOR, ls=":", lw=1.2, alpha=0.8)
            ax_nu.axvline(nu_true_2, color=TRUE_P0_COLOR, ls=":", lw=1.2, alpha=0.8)
            ax_nu.plot(nu_plot, q_nu_star, color="black", lw=2.5, label=r"$Q^\star(\nu)$ (exact fixed point)", zorder=10)

            ax_s.axvline(s_true_1, color=TRUE_P0_COLOR, ls=":", lw=1.4, alpha=0.9, label=r"True $s_1=\log(0.3^2)$ ($w_0=0.75$)")
            ax_s.axvline(s_true_2, color="#fdae6b", ls=":", lw=1.4, alpha=0.95, label=r"True $s_2=\log(0.01^2)$ ($w_0=0.25$)")
            ax_s.plot(s_grid, q_s_star, color="black", lw=2.5, label=r"$Q^\star(s)$ (exact fixed point)", zorder=10)

            ax_plin.fill_between(y_grid, 0.0, p0_y, color=TRUE_P0_COLOR, alpha=0.15)
            ax_plin.plot(y_grid, p0_y, color=TRUE_P0_COLOR, ls="-", lw=2.2, alpha=0.95, label=r"True data-generating $p_0(y)$", zorder=9)
            ax_plin.plot(y_grid, pred_star, color="black", lw=2.5, label=r"$p_{Q^\star}(y)$ (exact fixed point)", zorder=10)
            ax_plin.plot(y_obs, np.full_like(y_obs, 0.04), "|", color="black", markersize=6, alpha=0.6, label="Observed $y_{1:16}$")

            log_p0_y = np.log10(np.maximum(p0_y, 1e-6))
            ax_plog.fill_between(y_grid, -4.0, log_p0_y, color=TRUE_P0_COLOR, alpha=0.12)
            ax_plog.plot(y_grid, log_p0_y, color=TRUE_P0_COLOR, ls="-", lw=2.2, alpha=0.95, label=r"True $\log_{10} p_0(y)$", zorder=9)
            ax_plog.plot(y_grid, np.log10(np.maximum(pred_star, 1e-6)), color="black", lw=2.5, label=r"$\log_{10} p_{Q^\star}(y)$", zorder=10)
            ax_plog.plot(y_obs, np.full_like(y_obs, -3.8), "|", color="black", markersize=6, alpha=0.6, label="Observed $y_{1:16}$")

            # Row 0, Cols 1..3: Separate 2-D posterior panel per method
            for m_idx, (m_name, var_name, col, ls, lw, lbl, cmap_name) in enumerate(focused_specs_3):
                ax_m = axes[0, m_idx + 1]
                snap_path = SNAPSHOTS_DIR / f"exp3_bv_{b_v}_{m_name}_{var_name}_N{N_val}_dseed0_t20000.npz"
                ax_m.scatter([nu_true_1], [s_true_1], s=110, marker="*", c=TRUE_P0_COLOR, edgecolors="black", linewidths=0.7, zorder=12)
                ax_m.scatter([nu_true_2], [s_true_2], s=85, marker="*", c="#fdae6b", edgecolors="black", linewidths=0.7, zorder=12)

                if snap_path.exists():
                    snap = np.load(snap_path)
                    if m_name.startswith("EFP"):
                        lz = np.asarray(snap["log_z"][SEED_IDX], dtype=np.float64)
                        q_nu_m, q_s_m, pred_m, q2d_m = _eval_exp3_marginals_and_predictive(
                            lz, pre, lam, n, nu_plot, y_grid
                        )
                        log_q2d_m = np.log10(np.maximum(q2d_m, 1e-12))
                        ax_m.contourf(NU_G, S_G, log_q2d_m, levels=levels_2d, cmap=cmap_name, alpha=0.50, extend="max")
                        ax_m.contour(NU_G, S_G, log_q2d_m, levels=levels_2d, colors=col, linewidths=1.2)
                        th_b = np.asarray(snap["theta_bank"][SEED_IDX], dtype=np.float64)
                        ax_m.scatter(
                            th_b[:, 0], th_b[:, 1],
                            s=26, c=col, edgecolors="white", linewidths=0.5, zorder=10,
                            label=f"Bank $\\theta_T$ ($N={N_val}$)"
                        )
                        ax_m.legend(loc="lower left", fontsize=6.4)

                        ax_nu.plot(nu_plot, q_nu_m, color=col, ls=ls, lw=lw, label=lbl, zorder=7)
                        ax_s.plot(s_grid, q_s_m, color=col, ls=ls, lw=lw, label=lbl, zorder=7)
                        ax_plin.plot(y_grid, pred_m, color=col, ls=ls, lw=lw, label=lbl, zorder=7)
                        ax_plog.plot(y_grid, np.log10(np.maximum(pred_m, 1e-6)), color=col, ls=ls, lw=lw, label=lbl, zorder=7)
                    else:
                        cloud = np.asarray(snap["cloud_thinned"][SEED_IDX], dtype=np.float64)
                        valid = np.all(np.isfinite(cloud), axis=1)
                        cloud = cloud[valid]
                        if len(cloud) >= 50:
                            sub_c = cloud[:: max(1, len(cloud) // 1500)]
                            try:
                                kde2 = gaussian_kde(sub_c.T, bw_method=0.14)
                                q2d_kde = kde2(pts_k).reshape(NU_K.shape)
                                log_q2d_kde = np.log10(np.maximum(q2d_kde, 1e-12))
                                ax_m.contourf(NU_K, S_K, log_q2d_kde, levels=levels_2d, cmap=cmap_name, alpha=0.45, extend="max")
                                ax_m.contour(NU_K, S_K, log_q2d_kde, levels=levels_2d, colors=col, linewidths=1.2)
                            except Exception:
                                pass
                            ax_m.scatter(sub_c[:, 0], sub_c[:, 1], s=4, c=col, alpha=0.22, label="Thinned cloud draws")
                            ax_m.legend(loc="lower left", fontsize=6.4)

                            try:
                                kde_nu = gaussian_kde(cloud[:, 0], bw_method=0.06)
                                ax_nu.plot(nu_plot, kde_nu(nu_plot), color=col, ls=ls, lw=lw, label=lbl, zorder=6)
                            except Exception:
                                pass
                            try:
                                kde_s = gaussian_kde(cloud[:, 1], bw_method=0.06)
                                ax_s.plot(s_grid, kde_s(s_grid), color=col, ls=ls, lw=lw, label=lbl, zorder=6)
                            except Exception:
                                pass
                            thin_c = cloud[:: max(1, len(cloud) // 2048)]
                            std_c = np.exp(0.5 * np.clip(thin_c[:, 1], -30.0, 20.0))
                            pred_m = np.mean(_normal_pdf(y_grid[:, None], thin_c[:, 0][None, :], std_c[None, :]), axis=1)
                            ax_plin.plot(y_grid, pred_m, color=col, ls=ls, lw=lw, label=lbl, zorder=6)
                            ax_plog.plot(y_grid, np.log10(np.maximum(pred_m, 1e-6)), color=col, ls=ls, lw=lw, label=lbl, zorder=6)

                ax_m.set_xlim(-2.5, 2.0)
                ax_m.set_ylim(-12.5, 1.5)
                ax_m.set_title(f"2-D Posterior $\\log_{{10}} Q(\\nu, s)$:\n{lbl}")
                ax_m.set_xlabel(r"Location $\nu$")
                ax_m.grid(True, alpha=0.2)

            ax_nu.set_title(f"Marginal Posterior $Q(\\nu)$ ($b_v={b_v}, N={N_val}$)")
            ax_nu.set_xlim(-2.5, 2.0)
            ax_nu.set_ylim(0.0, min(float(np.max(q_nu_star)) * 1.35, 14.0))
            ax_nu.set_xlabel(r"Location $\nu$")
            ax_nu.set_ylabel(r"Marginal density $Q(\nu)$")
            ax_nu.legend(loc="upper right", fontsize=6.2)
            ax_nu.grid(True, alpha=0.25)

            ax_s.set_title(f"Marginal Posterior $Q(s)$ ($b_v={b_v}, N={N_val}$)")
            ax_s.set_xlim(-13.0, 1.0)
            ax_s.set_ylim(0.0, min(float(np.max(q_s_star)) * 1.45, 0.85))
            ax_s.set_xlabel(r"Log-variance $s = \log v$")
            ax_s.set_ylabel(r"Marginal density $Q(s)$")
            ax_s.legend(loc="upper left", fontsize=6.2)
            ax_s.grid(True, alpha=0.25)

            ax_plin.set_title(f"Linear Predictive $p_Q(y)$ vs. True $p_0(y)$ ($b_v={b_v}, N={N_val}$)")
            ax_plin.set_xlim(-2.8, 2.2)
            ax_plin.set_ylim(0.0, float(np.max(pred_star)) * 1.35)
            ax_plin.set_xlabel(r"Observation $y$")
            ax_plin.set_ylabel(r"Predictive density $p_Q(y)$")
            ax_plin.legend(loc="upper left", fontsize=6.2)
            ax_plin.grid(True, alpha=0.25)

            ax_plog.set_title(f"Log-Predictive $\\log_{{10}} p_Q(y)$ vs. True $\\log_{{10}} p_0(y)$ ($b_v={b_v}, N={N_val}$)")
            ax_plog.set_xlim(-2.8, 2.2)
            ax_plog.set_ylim(-4.0, 1.4)
            ax_plog.set_xlabel(r"Observation $y$")
            ax_plog.set_ylabel(r"Log-predictive $\log_{10} p_Q(y)$")
            ax_plog.legend(loc="lower left", fontsize=6.2)
            ax_plog.grid(True, alpha=0.25)

            fig.suptitle(
                f"Experiment 3 Focused Comparison at $b_v={b_v}, N={N_val}$ ($d=2$ Funnel-Pinch, $\\lambda=\\sqrt{{n}}=4, t=20,000$, `dataset_seed=0`, `run_seed={RUN_SEED_VAL}`):\n"
                "Row 1: Separate 2-D Log-Posterior Densities $\\log_{10} Q(\\nu, s)$ per Method | Row 2: 1-D Marginals & Predictive Fits vs. True $p_0(y)$",
                fontsize=11.0,
                fontweight="bold",
            )
            for ext in ("pdf", "png"):
                fig.savefig(FIGURES_DIR / f"fig3_focused_bv{b_v}_N{N_val}.{ext}", bbox_inches="tight")
            plt.close(fig)
            print(f"Saved figures/fig3_focused_bv{b_v}_N{N_val}.{{pdf,png}}")


# ===========================================================================
# 5. Per-Method Separate Subplot Figures (Each Selected Method Plotted Alone
#    Against Q* and True p_0 in Every Posterior and Predictive Subplot)
# ===========================================================================

def generate_exp1_by_method_figures() -> None:
    """For Exp. 1 (`smooth` and `separated`), generate:
      - `figures/fig1_by_method_smooth.{pdf,png}`
      - `figures/fig1_by_method_separated.{pdf,png}`
    6 rows x 4 cols (cols = N in {1, 4, 8, 64}):
      Rows 0..2: Posterior Q(theta) for EFP, McLatchie2026, WGF (each method in its own panel + Q* + True p_0)
      Rows 3..5: Predictive p_Q(y) for EFP, McLatchie2026, WGF (each method in its own panel + p_{Q*} + True p_0)
    """
    Ns = [1, 4, 8, 64]
    y_grid = np.linspace(-5.5, 5.5, 801, dtype=np.float64)

    focused_specs_1 = [
        ("EFP", "main", "#1f77b4", "-", 2.1, r"EFP (MALA+jump, $p_J=0.2$)"),
        ("McLatchie2026", "main", "#d62728", "-", 2.1, r"McLatchie2026 (Blocked Gibbs on $\Theta^N$)"),
        ("WGF", "main", "#2ca02c", "-", 2.1, r"WGF (ULA on $\Theta^N$)"),
    ]

    for target in ("smooth", "separated"):
        _, ds, ref, pre = make_exp1_model_and_ref(target=target, dataset_seed=0)
        x_obs = np.asarray(ds["x"], dtype=np.float64)
        n = len(x_obs)
        lam = float(ds["lam"])
        s0 = float(ds["s0"])
        theta_grid = np.asarray(pre["grid"], dtype=np.float64)
        w_grid = np.asarray(pre["w"], dtype=np.float64)
        log_w_grid = np.asarray(pre["log_w"], dtype=np.float64)
        log_prior = np.asarray(pre["log_prior"], dtype=np.float64)
        Phi = np.asarray(pre["Phi"], dtype=np.float64)

        q_star = np.asarray(ref["q_star"], dtype=np.float64)
        wq_star = (w_grid * q_star) / np.sum(w_grid * q_star)
        phi_y_theta = _normal_pdf(y_grid[:, None], theta_grid[None, :], s0)
        pred_star = phi_y_theta @ wq_star
        p0_y = _mixture_pdf(y_grid, ds["p0_weights"], ds["p0_means"], ds["p0_stds"])

        th_mask = (theta_grid >= -3.8) & (theta_grid <= 3.8)
        th_sub = theta_grid[th_mask]
        p0_on_th = _mixture_pdf(th_sub, ds["p0_weights"], ds["p0_means"], ds["p0_stds"])
        true_mix_th = (
            _normal_pdf(th_sub, 0.0, math.sqrt(max(float(ds["p0_stds"][0]) ** 2 - s0 * s0, 1e-6)))
            if target == "smooth"
            else None
        )

        fig, axes = plt.subplots(6, 4, figsize=(16.8, 17.5), constrained_layout=True)

        for m_idx, (m_name, var_name, col, ls, lw, lbl) in enumerate(focused_specs_1):
            row_post = m_idx
            row_pred = m_idx + 3
            for c_idx, N in enumerate(Ns):
                ax_post = axes[row_post, c_idx]
                ax_pred = axes[row_pred, c_idx]

                # Reference + True p_0 on Posterior panel
                ax_post.fill_between(th_sub, 0.0, p0_on_th, color=TRUE_P0_COLOR, alpha=0.12)
                ax_post.plot(th_sub, p0_on_th, color=TRUE_P0_COLOR, ls="--", lw=1.6, alpha=0.85, label=r"True data density $p_0(\cdot)$")
                if target == "smooth" and true_mix_th is not None:
                    ax_post.plot(th_sub, true_mix_th, color="#66a61e", ls=":", lw=1.5, label=r"True mixing $P_0(\theta)=\mathcal{N}(0,3)$")
                else:
                    ax_post.axvline(-1.5, color=TRUE_P0_COLOR, ls=":", lw=1.2, alpha=0.85, label=r"True atoms $\theta_0 \in \{-1.5,+1.5\}$")
                    ax_post.axvline(+1.5, color=TRUE_P0_COLOR, ls=":", lw=1.2, alpha=0.85)
                ax_post.plot(th_sub, q_star[th_mask], color="black", lw=2.3, ls="--", label=r"$Q^\star(\theta)$ (exact fixed point)", zorder=8)

                # Reference + True p_0 on Predictive panel
                ax_pred.fill_between(y_grid, 0.0, p0_y, color=TRUE_P0_COLOR, alpha=0.15)
                ax_pred.plot(y_grid, p0_y, color=TRUE_P0_COLOR, ls="--", lw=2.0, alpha=0.95, label=r"True data-generating $p_0(y)$", zorder=7)
                ax_pred.plot(y_grid, pred_star, color="black", lw=2.3, ls="--", label=r"$p_{Q^\star}(y)$ (exact fixed point)", zorder=8)
                ax_pred.plot(x_obs, np.full_like(x_obs, 0.008), "|", color="black", alpha=0.35, markersize=4.5, label=r"Observed $x_{1:64}$")

                # Single method curve
                snap_path = SNAPSHOTS_DIR / f"exp1_{target}_{m_name}_{var_name}_N{N}_dseed0_t20000.npz"
                if snap_path.exists():
                    snap = np.load(snap_path)
                    if m_name.startswith("EFP"):
                        log_z_s = np.asarray(snap["log_z"][SEED_IDX], dtype=np.float64)
                        if np.all(np.isfinite(log_z_s)):
                            z_s = np.exp(log_z_s)
                            log_unnorm = log_prior + (lam / float(n)) * (Phi @ (1.0 / z_s))
                            log_Z_norm = float(logsumexp(log_w_grid + log_unnorm))
                            q_m = np.exp(log_unnorm - log_Z_norm)
                            wq_m = (w_grid * q_m) / np.sum(w_grid * q_m)
                            pred_m = phi_y_theta @ wq_m
                            ax_post.plot(th_sub, q_m[th_mask], color=col, ls=ls, lw=lw, label=lbl, zorder=10)
                            ax_pred.plot(y_grid, pred_m, color=col, ls=ls, lw=lw, label=lbl, zorder=10)
                    else:
                        cloud_s = np.asarray(snap["cloud_thinned"][SEED_IDX], dtype=np.float64).reshape(-1)
                        finite_c = cloud_s[np.isfinite(cloud_s)]
                        if len(finite_c) >= 50:
                            try:
                                kde = gaussian_kde(finite_c, bw_method=0.06)
                                ax_post.plot(th_sub, kde(th_sub), color=col, ls=ls, lw=lw, label=lbl, zorder=10)
                            except Exception:
                                pass
                            thin_c = finite_c[:: max(1, len(finite_c) // 2048)]
                            pred_m = np.mean(_normal_pdf(y_grid[:, None], thin_c[None, :], s0), axis=1)
                            ax_pred.plot(y_grid, pred_m, color=col, ls=ls, lw=lw, label=lbl, zorder=10)
                else:
                    ax_post.text(0.5, 0.5, f"N/A at N={N}\n(defined for N >= 2)", ha="center", va="center", transform=ax_post.transAxes, fontsize=8.5, color="#555555")
                    ax_pred.text(0.5, 0.5, f"N/A at N={N}\n(defined for N >= 2)", ha="center", va="center", transform=ax_pred.transAxes, fontsize=8.5, color="#555555")

                ax_post.set_title(f"Posterior $Q(\\theta)$ — {m_name} ($N={N}$)", fontsize=9.0)
                ax_post.set_xlim(-3.5, 3.5)
                if target == "separated":
                    ax_post.set_ylim(0.0, 2.2)
                else:
                    ax_post.set_ylim(0.0, 0.85)
                ax_post.grid(True, alpha=0.25)
                if c_idx == 0:
                    ax_post.set_ylabel(f"{m_name}\nPosterior $Q(\\theta)$")
                ax_post.set_xlabel(r"Parameter $\theta$")
                if c_idx == 1:
                    ax_post.legend(loc="upper right", fontsize=6.3)

                ax_pred.set_title(f"Predictive $p_Q(y)$ — {m_name} ($N={N}$)", fontsize=9.0)
                ax_pred.set_xlim(-5.2, 5.2)
                if target == "separated":
                    ax_pred.set_ylim(0.0, 1.18)
                else:
                    ax_pred.set_ylim(0.0, 0.38)
                ax_pred.grid(True, alpha=0.25)
                if c_idx == 0:
                    ax_pred.set_ylabel(f"{m_name}\nPredictive $p_Q(y)$")
                ax_pred.set_xlabel(r"Observation $y$")
                if c_idx == 1:
                    ax_pred.legend(loc="upper right", fontsize=6.3)

        fig.suptitle(
            f"Experiment 1 Per-Method Separate Panels (`{target}`, $d=1, \\lambda=\\sqrt{{n}}=8, t=20,000$, `dataset_seed=0`, `run_seed={RUN_SEED_VAL}`):\n"
            "Rows 1–3: Posterior $Q(\\theta)$ per Method vs. $Q^\\star$ & True $p_0$ | Rows 4–6: Predictive $p_Q(y)$ per Method vs. $p_{Q^\\star}$ & True $p_0(y)$",
            fontsize=11.2,
            fontweight="bold",
        )
        for ext in ("pdf", "png"):
            fig.savefig(FIGURES_DIR / f"fig1_by_method_{target}.{ext}", bbox_inches="tight")
        plt.close(fig)
        print(f"Saved figures/fig1_by_method_{target}.{{pdf,png}}")


def generate_exp2_d2_by_method_figures() -> None:
    """For Exp. 2 d=2 Conjugate Gaussian Regression, generate one 5-row x 3-col figure per N in {4, 8, 64}:
      - `figures/fig2_by_method_d2_N4.{pdf,png}`
      - `figures/fig2_by_method_d2_N8.{pdf,png}`
      - `figures/fig2_by_method_d2_N64.{pdf,png}`
    where the 3 columns are the 3 methods (EFP-MEADS, McLatchie2026, WGF) and every panel plots
    ONLY that column's method against Q* and True p_0:
      Row 0: 2-D Posterior Q(u_1, u_2) (method filled contours + black Q* contour lines + true atoms)
      Row 1: 1-D Marginal Posterior Q(u_1) (method curve + Q*(u_1) + true atoms u_{1,-}, u_{1,+})
      Row 2: 1-D Orthogonal Marginal Posterior Q(u_2) (method curve + Q*(u_2) + true atom u_2=0)
      Row 3: Conditional Predictive p_Q(y | x = 1.5 v_d) (method curve + p_{Q*} + True p_0)
      Row 4: Held-Out Marginal Predictive p_Q(y) (method curve + p_{Q*} + True marginal p_0 + held-out hist)
    """
    _, ds, ref = make_exp2_model_and_ref("gaussian", 2, dataset_seed=0)
    X = np.asarray(ds["X"], dtype=np.float64)
    y = np.asarray(ds["y"], dtype=np.float64)
    X_test = np.asarray(ds["X_test"], dtype=np.float64)
    y_test = np.asarray(ds["y_test"], dtype=np.float64)
    n = len(y)
    lam = float(ds["lam"])
    sigma = float(ds["sigma"])
    tau = float(ds["tau"])
    beta_plus = np.asarray(ds["beta_plus"], dtype=np.float64)
    beta_minus = np.asarray(ds["beta_minus"], dtype=np.float64)
    R = np.asarray(ref["R"], dtype=np.float64)
    X_rot = X @ R

    u_plot = np.linspace(-3.8, 3.8, 181, dtype=np.float64)
    du = float(u_plot[1] - u_plot[0])
    U1, U2 = np.meshgrid(u_plot, u_plot, indexing="ij")

    log_z_star = np.asarray(ref["log_z_star"], dtype=np.float64)
    q2d_star, qu1_star, qu2_star = _eval_exp2_d2_tilt_on_grid(
        log_z_star, u_plot, X_rot, y, sigma, tau, lam
    )
    bp_u = R.T @ beta_plus
    bm_u = R.T @ beta_minus

    y_grid = np.linspace(-6.0, 6.0, 601, dtype=np.float64)
    s_probe = 1.5
    p0_probe = 0.75 * _normal_pdf(y_grid, s_probe * float(bm_u[0]), sigma) + 0.25 * _normal_pdf(
        y_grid, s_probe * float(bp_u[0]), sigma
    )
    phi_y_u1 = _normal_pdf(y_grid[:, None], s_probe * u_plot[None, :], sigma)
    wq_u1_star = (qu1_star * du) / np.sum(qu1_star * du)
    pred_star_probe = phi_y_u1 @ wq_u1_star
    p0_marg_exact = _normal_pdf(y_grid, 0.0, math.sqrt(1.0 + sigma * sigma))

    X_test_rot = X_test @ R
    sub_test_rot = X_test_rot[:200]
    u_sub = u_plot[::3]
    U1_s, U2_s = np.meshgrid(u_sub, u_sub, indexing="ij")
    u_pts = np.stack([U1_s.ravel(), U2_s.ravel()], axis=1)
    lin_pred_grid = sub_test_rot @ u_pts.T

    def _marg_pred_from_q2d(q2d_full: np.ndarray) -> np.ndarray:
        q_s = q2d_full[::3, ::3].ravel()
        w_s = q_s / np.sum(q_s)
        acc = np.zeros_like(y_grid)
        for j in range(len(sub_test_rot)):
            acc += _normal_pdf(y_grid[:, None], lin_pred_grid[j][None, :], sigma) @ w_s
        return acc / float(len(sub_test_rot))

    pred_star_marg = _marg_pred_from_q2d(q2d_star)

    focused_specs_2 = [
        ("EFP-MEADS", "main", "#1f77b4", "-", 2.2, r"EFP-MEADS (GHMC-MEADS+jump, $p_J=0.2$)", "Blues"),
        ("McLatchie2026", "main", "#d62728", "-", 2.2, r"McLatchie2026 (Conjugate Blocked Gibbs)", "Reds"),
        ("WGF", "main", "#2ca02c", "-", 2.2, r"WGF (ULA on $\Theta^N$)", "Greens"),
    ]
    zmax_ref = float(np.max(q2d_star))
    levels_2d = np.linspace(0.05 * zmax_ref, 0.95 * zmax_ref, 7)

    for N_val in (4, 8, 64):
        fig, axes = plt.subplots(5, 3, figsize=(14.8, 17.5), constrained_layout=True)

        for m_idx, (m_name, var_name, col, ls, lw, lbl, cmap_name) in enumerate(focused_specs_2):
            ax_2d = axes[0, m_idx]
            ax_u1 = axes[1, m_idx]
            ax_u2 = axes[2, m_idx]
            ax_pr = axes[3, m_idx]
            ax_mg = axes[4, m_idx]

            # Row 0: 2-D posterior for this method alone + true atoms (no overlaid contours)
            ax_2d.scatter([bm_u[0]], [bm_u[1]], s=105, marker="*", c=TRUE_P0_COLOR, edgecolors="black", linewidths=0.7, zorder=12, label=r"True $\beta_-$ ($w_0=0.75$)")
            ax_2d.scatter([bp_u[0]], [bp_u[1]], s=75, marker="*", c="#fdae6b", edgecolors="black", linewidths=0.7, zorder=12, label=r"True $\beta_+$ ($w_0=0.25$)")

            # Row 1: 1-D Marginal Q(u_1) baselines
            ax_u1.axvline(float(bm_u[0]), color=TRUE_P0_COLOR, ls=":", lw=1.4, alpha=0.85, label=r"True $u_{1,-}$ ($w_0=0.75$)")
            ax_u1.axvline(float(bp_u[0]), color="#fdae6b", ls=":", lw=1.4, alpha=0.95, label=r"True $u_{1,+}$ ($w_0=0.25$)")
            ax_u1.plot(u_plot, qu1_star, color="black", lw=2.3, ls="--", label=r"$Q^\star(u_1)$ (exact fixed point)", zorder=8)

            # Row 2: 1-D Marginal Q(u_2) baselines
            ax_u2.axvline(0.0, color=TRUE_P0_COLOR, ls=":", lw=1.4, alpha=0.85, label=r"True $u_2 = 0$")
            ax_u2.plot(u_plot, qu2_star, color="black", lw=2.3, ls="--", label=r"$Q^\star(u_2)$ (exact fixed point)", zorder=8)

            # Row 3: Conditional Predictive p_Q(y | x = 1.5 v_d) baselines
            ax_pr.fill_between(y_grid, 0.0, p0_probe, color=TRUE_P0_COLOR, alpha=0.15)
            ax_pr.plot(y_grid, p0_probe, color=TRUE_P0_COLOR, ls="--", lw=2.0, label=r"True $p_0(y \mid x=1.5 v_d)$", zorder=7)
            ax_pr.plot(y_grid, pred_star_probe, color="black", lw=2.3, ls="--", label=r"$p_{Q^\star}(y \mid x=1.5 v_d)$", zorder=8)

            # Row 4: Held-Out Marginal Predictive p_Q(y) baselines
            ax_mg.hist(y_test, bins=35, density=True, color="#cccccc", alpha=0.45, label=r"Held-out $y_{\mathrm{test}}$ hist.")
            ax_mg.fill_between(y_grid, 0.0, p0_marg_exact, color=TRUE_P0_COLOR, alpha=0.14)
            ax_mg.plot(y_grid, p0_marg_exact, color=TRUE_P0_COLOR, ls="--", lw=2.0, label=r"True marginal $p_0(y)$", zorder=7)
            ax_mg.plot(y_grid, pred_star_marg, color="black", lw=2.3, ls="--", label=r"$p_{Q^\star}(y)$ (exact fixed point)", zorder=8)

            snap_path = SNAPSHOTS_DIR / f"exp2_gaussian_d2_{m_name}_{var_name}_N{N_val}_dseed0_t20000.npz"
            if snap_path.exists():
                snap = np.load(snap_path)
                if m_name.startswith("EFP"):
                    lz = np.asarray(snap["log_z"][SEED_IDX], dtype=np.float64)
                    q2d_m, qu1_m, qu2_m = _eval_exp2_d2_tilt_on_grid(lz, u_plot, X_rot, y, sigma, tau, lam)
                    ax_2d.contourf(U1, U2, q2d_m, levels=levels_2d, cmap=cmap_name, alpha=0.50, extend="max")
                    ax_2d.contour(U1, U2, q2d_m, levels=levels_2d, colors=col, linewidths=1.3)
                    th_bank_u = np.asarray(snap["theta_bank"][SEED_IDX], dtype=np.float64) @ R
                    ax_2d.scatter(th_bank_u[:, 0], th_bank_u[:, 1], s=26, c=col, edgecolors="white", linewidths=0.5, zorder=10, label=f"Bank $\\theta_T$ ($N={N_val}$)")

                    ax_u1.plot(u_plot, qu1_m, color=col, ls=ls, lw=lw, label=lbl, zorder=10)
                    ax_u2.plot(u_plot, qu2_m, color=col, ls=ls, lw=lw, label=lbl, zorder=10)
                    wq_m = (qu1_m * du) / np.sum(qu1_m * du)
                    ax_pr.plot(y_grid, phi_y_u1 @ wq_m, color=col, ls=ls, lw=lw, label=lbl, zorder=10)
                    ax_mg.plot(y_grid, _marg_pred_from_q2d(q2d_m), color=col, ls=ls, lw=lw, label=lbl, zorder=10)
                else:
                    cloud_u = np.asarray(snap["cloud_thinned"][SEED_IDX], dtype=np.float64) @ R
                    sub_u = cloud_u[:: max(1, len(cloud_u) // 1500)]
                    try:
                        kde2 = gaussian_kde(sub_u.T, bw_method=0.14)
                        pts = np.vstack([U1.ravel(), U2.ravel()])
                        q2d_kde = kde2(pts).reshape(U1.shape)
                        ax_2d.contourf(U1, U2, q2d_kde, levels=levels_2d, cmap=cmap_name, alpha=0.45, extend="max")
                        ax_2d.contour(U1, U2, q2d_kde, levels=levels_2d, colors=col, linewidths=1.3)
                    except Exception:
                        pass
                    ax_2d.scatter(sub_u[:, 0], sub_u[:, 1], s=4, c=col, alpha=0.22, label="Thinned cloud draws")

                    kde_u1 = gaussian_kde(cloud_u[:, 0], bw_method=0.08)
                    kde_u2 = gaussian_kde(cloud_u[:, 1], bw_method=0.10)
                    ax_u1.plot(u_plot, kde_u1(u_plot), color=col, ls=ls, lw=lw, label=lbl, zorder=10)
                    ax_u2.plot(u_plot, kde_u2(u_plot), color=col, ls=ls, lw=lw, label=lbl, zorder=10)
                    thin_u1 = cloud_u[:: max(1, len(cloud_u) // 2048), 0]
                    pred_m = np.mean(_normal_pdf(y_grid[:, None], s_probe * thin_u1[None, :], sigma), axis=1)
                    ax_pr.plot(y_grid, pred_m, color=col, ls=ls, lw=lw, label=lbl, zorder=10)
                    thin_u = cloud_u[:: max(1, len(cloud_u) // 400)]
                    lin_c = (sub_test_rot @ thin_u.T).ravel()
                    pred_c = np.mean(_normal_pdf(y_grid[:, None], lin_c[None, :], sigma), axis=1)
                    ax_mg.plot(y_grid, pred_c, color=col, ls=ls, lw=lw, label=lbl, zorder=10)

            ax_2d.axvline(0.0, color="gray", ls=":", lw=0.8)
            ax_2d.set_xlim(-3.2, 3.2)
            ax_2d.set_ylim(-2.5, 2.5)
            ax_2d.set_title(f"2-D Posterior $Q(u_1, u_2)$:\n{lbl}", fontsize=9.2)
            ax_2d.set_xlabel(r"Mode axis $u_1 = v_d^\top \theta$")
            if m_idx == 0:
                ax_2d.set_ylabel(r"Orthogonal axis $u_2 = v_\perp^\top \theta$")
            ax_2d.legend(loc="upper right", fontsize=6.4)
            ax_2d.grid(True, alpha=0.2)

            ax_u1.set_title(f"Marginal Posterior $Q(u_1)$ — {m_name} ($N={N_val}$)", fontsize=9.2)
            ax_u1.set_xlim(-3.5, 3.5)
            ax_u1.set_ylim(0.0, 0.56)
            ax_u1.set_xlabel(r"Separation coordinate $u_1 = v_d^\top \theta$")
            if m_idx == 0:
                ax_u1.set_ylabel("Marginal density $Q(u_1)$")
            ax_u1.legend(loc="upper right", fontsize=6.4)
            ax_u1.grid(True, alpha=0.25)

            ax_u2.set_title(f"Orthogonal Marginal $Q(u_2)$ — {m_name} ($N={N_val}$)", fontsize=9.2)
            ax_u2.set_xlim(-2.5, 2.5)
            ax_u2.set_ylim(0.0, 0.34)
            ax_u2.set_xlabel(r"Orthogonal coordinate $u_2 = v_\perp^\top \theta$")
            if m_idx == 0:
                ax_u2.set_ylabel("Marginal density $Q(u_2)$")
            ax_u2.legend(loc="upper right", fontsize=6.4)
            ax_u2.grid(True, alpha=0.25)

            ax_pr.set_title(f"Conditional Predictive $p_Q(y \\mid x=1.5 v_d)$ — {m_name}", fontsize=9.2)
            ax_pr.set_xlim(-5.8, 5.8)
            ax_pr.set_ylim(0.0, 0.44)
            ax_pr.set_xlabel(r"Response $y$")
            if m_idx == 0:
                ax_pr.set_ylabel(r"Predictive density $p_Q(y \mid x)$")
            ax_pr.legend(loc="upper right", fontsize=6.4)
            ax_pr.grid(True, alpha=0.25)

            ax_mg.set_title(f"Held-Out Marginal Predictive $p_Q(y)$ — {m_name}", fontsize=9.2)
            ax_mg.set_xlim(-5.8, 5.8)
            ax_mg.set_ylim(0.0, 0.36)
            ax_mg.set_xlabel(r"Held-out response $y_{\mathrm{test}}$")
            if m_idx == 0:
                ax_mg.set_ylabel(r"Marginal predictive $p_Q(y)$")
            ax_mg.legend(loc="upper right", fontsize=6.4)
            ax_mg.grid(True, alpha=0.25)

        fig.suptitle(
            f"Experiment 2 Per-Method Separate Panels at $N={N_val}$ ($d=2$ Conjugate Gaussian Regression, $\\lambda=\\sqrt{{n}}=8, t=20,000$, `dataset_seed=0`, `run_seed={RUN_SEED_VAL}`):\n"
            "Each Column Plots One Method Alone Against Exact $Q^\\star$ and True Data-Generating Density $p_0$",
            fontsize=11.2,
            fontweight="bold",
        )
        for ext in ("pdf", "png"):
            fig.savefig(FIGURES_DIR / f"fig2_by_method_d2_N{N_val}.{ext}", bbox_inches="tight")
        plt.close(fig)
        print(f"Saved figures/fig2_by_method_d2_N{N_val}.{{pdf,png}}")


def generate_exp3_by_method_figures() -> None:
    """For Exp. 3 d=2 Funnel-Pinch Benchmark, generate one 5-row x 3-col figure per (b_v, N) cell:
      - `figures/fig3_by_method_bv0.04_N4.{pdf,png}`
      - `figures/fig3_by_method_bv0.04_N64.{pdf,png}`
      - `figures/fig3_by_method_bv0.004_N4.{pdf,png}`
      - `figures/fig3_by_method_bv0.004_N64.{pdf,png}`
    where the 3 columns are the 3 methods (EFP-MEADS, McLatchie2026, WGF) and every panel plots
    ONLY that column's method against Q* and True p_0:
      Row 0: 2-D Log-Posterior log10 Q(nu, s) (method filled contours + black Q* contour lines + true atoms)
      Row 1: 1-D Marginal Posterior Q(nu) (method curve + Q*(nu) + True data density p_0)
      Row 2: 1-D Marginal Posterior Q(s = log v) (method curve + Q*(s) + true s_1, s_2)
      Row 3: Linear Predictive p_Q(y) (method curve + p_{Q*}(y) + True p_0(y))
      Row 4: Log10 Predictive log10 p_Q(y) (method curve + log10 p_{Q*}(y) + True log10 p_0(y))
    """
    nu_plot = np.linspace(-2.8, 2.2, 401, dtype=np.float64)
    y_grid = np.linspace(-3.0, 2.5, 901, dtype=np.float64)
    nu_true_1, s_true_1 = -1.0, math.log(0.30 ** 2)
    nu_true_2, s_true_2 = +1.0, math.log(0.01 ** 2)

    focused_specs_3 = [
        ("EFP-MEADS", "main", "#1f77b4", "-", 2.2, r"EFP-MEADS (GHMC-MEADS+jump, $p_J=0.2$)", "Blues"),
        ("McLatchie2026", "main", "#d62728", "-", 2.2, r"McLatchie2026 (Blocked Gibbs on $\Theta^N$)", "Reds"),
        ("WGF", "main", "#2ca02c", "-", 2.2, r"WGF (ULA on $\Theta^N$)", "Greens"),
    ]

    for b_v in (0.04, 0.004):
        _, ds, ref, pre = make_exp3_model_and_ref(b_v=b_v, dataset_seed=0)
        y_obs = np.asarray(ds["y"], dtype=np.float64)
        n = len(y_obs)
        lam = float(ds["lam"])
        s_grid = np.asarray(pre["s_grid"], dtype=np.float64)
        log_z_star = np.asarray(ref["log_z_star"], dtype=np.float64)

        q_nu_star, q_s_star, pred_star, q2d_star = _eval_exp3_marginals_and_predictive(
            log_z_star, pre, lam, n, nu_plot, y_grid
        )
        p0_y = _mixture_pdf(y_grid, ds["p0_weights"], ds["p0_means"], ds["p0_stds"])
        p0_nu = _mixture_pdf(nu_plot, ds["p0_weights"], ds["p0_means"], ds["p0_stds"])

        NU_G, S_G = np.meshgrid(nu_plot, s_grid, indexing="ij")
        log_q2d_star = np.log10(np.maximum(q2d_star, 1e-12))
        levels_2d = np.linspace(-3.5, float(np.max(log_q2d_star)) - 0.15, 7)

        nu_kde_g = np.linspace(-2.6, 2.1, 141, dtype=np.float64)
        s_kde_g = np.linspace(-12.5, 1.5, 141, dtype=np.float64)
        NU_K, S_K = np.meshgrid(nu_kde_g, s_kde_g, indexing="ij")
        pts_k = np.vstack([NU_K.ravel(), S_K.ravel()])

        for N_val in (4, 64):
            fig, axes = plt.subplots(5, 3, figsize=(14.8, 17.8), constrained_layout=True)

            for m_idx, (m_name, var_name, col, ls, lw, lbl, cmap_name) in enumerate(focused_specs_3):
                ax_2d = axes[0, m_idx]
                ax_nu = axes[1, m_idx]
                ax_s = axes[2, m_idx]
                ax_plin = axes[3, m_idx]
                ax_plog = axes[4, m_idx]

                # Row 0: 2-D log-posterior for this method alone + true component stars (no overlaid contours)
                ax_2d.scatter([nu_true_1], [s_true_1], s=105, marker="*", c=TRUE_P0_COLOR, edgecolors="black", linewidths=0.7, zorder=12, label=r"True comp. 1 ($w_0=0.75$)")
                ax_2d.scatter([nu_true_2], [s_true_2], s=80, marker="*", c="#fdae6b", edgecolors="black", linewidths=0.7, zorder=12, label=r"True comp. 2 ($w_0=0.25$)")

                # Row 1: 1-D Marginal Q(nu) baselines
                ax_nu.fill_between(nu_plot, 0.0, p0_nu, color=TRUE_P0_COLOR, alpha=0.12)
                ax_nu.plot(nu_plot, p0_nu, color=TRUE_P0_COLOR, ls="--", lw=1.6, alpha=0.85, label=r"True data density $p_0(\cdot)$")
                ax_nu.axvline(nu_true_1, color=TRUE_P0_COLOR, ls=":", lw=1.2, alpha=0.8)
                ax_nu.axvline(nu_true_2, color=TRUE_P0_COLOR, ls=":", lw=1.2, alpha=0.8)
                ax_nu.plot(nu_plot, q_nu_star, color="black", lw=2.3, ls="--", label=r"$Q^\star(\nu)$ (exact fixed point)", zorder=8)

                # Row 2: 1-D Marginal Q(s) baselines
                ax_s.axvline(s_true_1, color=TRUE_P0_COLOR, ls=":", lw=1.4, alpha=0.9, label=r"True $s_1=\log(0.3^2)$ ($w_0=0.75$)")
                ax_s.axvline(s_true_2, color="#fdae6b", ls=":", lw=1.4, alpha=0.95, label=r"True $s_2=\log(0.01^2)$ ($w_0=0.25$)")
                ax_s.plot(s_grid, q_s_star, color="black", lw=2.3, ls="--", label=r"$Q^\star(s)$ (exact fixed point)", zorder=8)

                # Row 3: Linear Predictive p_Q(y) baselines
                ax_plin.fill_between(y_grid, 0.0, p0_y, color=TRUE_P0_COLOR, alpha=0.15)
                ax_plin.plot(y_grid, p0_y, color=TRUE_P0_COLOR, ls="--", lw=2.0, alpha=0.95, label=r"True data-generating $p_0(y)$", zorder=7)
                ax_plin.plot(y_grid, pred_star, color="black", lw=2.3, ls="--", label=r"$p_{Q^\star}(y)$ (exact fixed point)", zorder=8)
                ax_plin.plot(y_obs, np.full_like(y_obs, 0.04), "|", color="black", markersize=5.5, alpha=0.6, label="Observed $y_{1:16}$")

                # Row 4: Log10 Predictive log10 p_Q(y) baselines
                log_p0_y = np.log10(np.maximum(p0_y, 1e-6))
                ax_plog.fill_between(y_grid, -4.0, log_p0_y, color=TRUE_P0_COLOR, alpha=0.12)
                ax_plog.plot(y_grid, log_p0_y, color=TRUE_P0_COLOR, ls="--", lw=2.0, alpha=0.95, label=r"True $\log_{10} p_0(y)$", zorder=7)
                ax_plog.plot(y_grid, np.log10(np.maximum(pred_star, 1e-6)), color="black", lw=2.3, ls="--", label=r"$\log_{10} p_{Q^\star}(y)$", zorder=8)
                ax_plog.plot(y_obs, np.full_like(y_obs, -3.8), "|", color="black", markersize=5.5, alpha=0.6, label="Observed $y_{1:16}$")

                snap_path = SNAPSHOTS_DIR / f"exp3_bv_{b_v}_{m_name}_{var_name}_N{N_val}_dseed0_t20000.npz"
                if snap_path.exists():
                    snap = np.load(snap_path)
                    if m_name.startswith("EFP"):
                        lz = np.asarray(snap["log_z"][SEED_IDX], dtype=np.float64)
                        q_nu_m, q_s_m, pred_m, q2d_m = _eval_exp3_marginals_and_predictive(
                            lz, pre, lam, n, nu_plot, y_grid
                        )
                        log_q2d_m = np.log10(np.maximum(q2d_m, 1e-12))
                        ax_2d.contourf(NU_G, S_G, log_q2d_m, levels=levels_2d, cmap=cmap_name, alpha=0.50, extend="max")
                        ax_2d.contour(NU_G, S_G, log_q2d_m, levels=levels_2d, colors=col, linewidths=1.2)
                        th_b = np.asarray(snap["theta_bank"][SEED_IDX], dtype=np.float64)
                        ax_2d.scatter(th_b[:, 0], th_b[:, 1], s=26, c=col, edgecolors="white", linewidths=0.5, zorder=10, label=f"Bank $\\theta_T$ ($N={N_val}$)")

                        ax_nu.plot(nu_plot, q_nu_m, color=col, ls=ls, lw=lw, label=lbl, zorder=10)
                        ax_s.plot(s_grid, q_s_m, color=col, ls=ls, lw=lw, label=lbl, zorder=10)
                        ax_plin.plot(y_grid, pred_m, color=col, ls=ls, lw=lw, label=lbl, zorder=10)
                        ax_plog.plot(y_grid, np.log10(np.maximum(pred_m, 1e-6)), color=col, ls=ls, lw=lw, label=lbl, zorder=10)
                    else:
                        cloud = np.asarray(snap["cloud_thinned"][SEED_IDX], dtype=np.float64)
                        valid = np.all(np.isfinite(cloud), axis=1)
                        cloud = cloud[valid]
                        if len(cloud) >= 50:
                            sub_c = cloud[:: max(1, len(cloud) // 1500)]
                            try:
                                kde2 = gaussian_kde(sub_c.T, bw_method=0.14)
                                q2d_kde = kde2(pts_k).reshape(NU_K.shape)
                                log_q2d_kde = np.log10(np.maximum(q2d_kde, 1e-12))
                                ax_2d.contourf(NU_K, S_K, log_q2d_kde, levels=levels_2d, cmap=cmap_name, alpha=0.45, extend="max")
                                ax_2d.contour(NU_K, S_K, log_q2d_kde, levels=levels_2d, colors=col, linewidths=1.2)
                            except Exception:
                                pass
                            ax_2d.scatter(sub_c[:, 0], sub_c[:, 1], s=4, c=col, alpha=0.22, label="Thinned cloud draws")

                            try:
                                kde_nu = gaussian_kde(cloud[:, 0], bw_method=0.06)
                                ax_nu.plot(nu_plot, kde_nu(nu_plot), color=col, ls=ls, lw=lw, label=lbl, zorder=10)
                            except Exception:
                                pass
                            try:
                                kde_s = gaussian_kde(cloud[:, 1], bw_method=0.06)
                                ax_s.plot(s_grid, kde_s(s_grid), color=col, ls=ls, lw=lw, label=lbl, zorder=10)
                            except Exception:
                                pass
                            thin_c = cloud[:: max(1, len(cloud) // 2048)]
                            std_c = np.exp(0.5 * np.clip(thin_c[:, 1], -30.0, 20.0))
                            pred_m = np.mean(_normal_pdf(y_grid[:, None], thin_c[:, 0][None, :], std_c[None, :]), axis=1)
                            ax_plin.plot(y_grid, pred_m, color=col, ls=ls, lw=lw, label=lbl, zorder=10)
                            ax_plog.plot(y_grid, np.log10(np.maximum(pred_m, 1e-6)), color=col, ls=ls, lw=lw, label=lbl, zorder=10)

                ax_2d.set_xlim(-2.5, 2.0)
                ax_2d.set_ylim(-12.5, 1.5)
                ax_2d.set_title(f"2-D Posterior $\\log_{{10}} Q(\\nu, s)$:\n{lbl}", fontsize=9.2)
                ax_2d.set_xlabel(r"Location $\nu$")
                if m_idx == 0:
                    ax_2d.set_ylabel(r"Log-variance $s = \log v$")
                ax_2d.legend(loc="lower left", fontsize=6.3)
                ax_2d.grid(True, alpha=0.2)

                ax_nu.set_title(f"Marginal Posterior $Q(\\nu)$ — {m_name} ($b_v={b_v}, N={N_val}$)", fontsize=9.2)
                ax_nu.set_xlim(-2.5, 2.0)
                ax_nu.set_ylim(0.0, min(float(np.max(q_nu_star)) * 1.35, 14.0))
                ax_nu.set_xlabel(r"Location $\nu$")
                if m_idx == 0:
                    ax_nu.set_ylabel(r"Marginal density $Q(\nu)$")
                ax_nu.legend(loc="upper right", fontsize=6.3)
                ax_nu.grid(True, alpha=0.25)

                ax_s.set_title(f"Marginal Posterior $Q(s)$ — {m_name} ($b_v={b_v}, N={N_val}$)", fontsize=9.2)
                ax_s.set_xlim(-13.0, 1.0)
                ax_s.set_ylim(0.0, min(float(np.max(q_s_star)) * 1.45, 0.85))
                ax_s.set_xlabel(r"Log-variance $s = \log v$")
                if m_idx == 0:
                    ax_s.set_ylabel(r"Marginal density $Q(s)$")
                ax_s.legend(loc="upper left", fontsize=6.3)
                ax_s.grid(True, alpha=0.25)

                ax_plin.set_title(f"Linear Predictive $p_Q(y)$ — {m_name} ($b_v={b_v}, N={N_val}$)", fontsize=9.2)
                ax_plin.set_xlim(-2.8, 2.2)
                ax_plin.set_ylim(0.0, float(np.max(pred_star)) * 1.35)
                ax_plin.set_xlabel(r"Observation $y$")
                if m_idx == 0:
                    ax_plin.set_ylabel(r"Predictive density $p_Q(y)$")
                ax_plin.legend(loc="upper left", fontsize=6.3)
                ax_plin.grid(True, alpha=0.25)

                ax_plog.set_title(f"Log-Predictive $\\log_{{10}} p_Q(y)$ — {m_name} ($b_v={b_v}, N={N_val}$)", fontsize=9.2)
                ax_plog.set_xlim(-2.8, 2.2)
                ax_plog.set_ylim(-4.0, 1.4)
                ax_plog.set_xlabel(r"Observation $y$")
                if m_idx == 0:
                    ax_plog.set_ylabel(r"Log-predictive $\log_{10} p_Q(y)$")
                ax_plog.legend(loc="lower left", fontsize=6.3)
                ax_plog.grid(True, alpha=0.25)

            fig.suptitle(
                f"Experiment 3 Per-Method Separate Panels at $b_v={b_v}, N={N_val}$ ($d=2$ Funnel-Pinch, $\\lambda=\\sqrt{{n}}=4, t=20,000$, `dataset_seed=0`, `run_seed={RUN_SEED_VAL}`):\n"
                "Each Column Plots One Method Alone Against Exact $Q^\\star$ and True Data-Generating Density $p_0(y)$",
                fontsize=11.2,
                fontweight="bold",
            )
            for ext in ("pdf", "png"):
                fig.savefig(FIGURES_DIR / f"fig3_by_method_bv{b_v}_N{N_val}.{ext}", bbox_inches="tight")
            plt.close(fig)
            print(f"Saved figures/fig3_by_method_bv{b_v}_N{N_val}.{{pdf,png}}")


def main() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    generate_exp1_posterior_predictive_figure()
    generate_exp2_d2_posterior_predictive_figure()
    generate_exp3_posterior_predictive_figure()
    generate_exp1_focused_figures()
    generate_exp2_d2_focused_per_N_figures()
    generate_exp3_focused_per_cell_figures()
    generate_exp1_by_method_figures()
    generate_exp2_d2_by_method_figures()
    generate_exp3_by_method_figures()


if __name__ == "__main__":
    main()
