#!/usr/bin/env python3
"""2D Parameter-Space Density Comparison for Theophylline (Bateman, Seed 10):
Empirical 2D KDE (12 subjects) vs. STRIDE (N=1, seed 10) vs. Exact Q* vs. Bayes.

Uses the cached GL_240x80x80 quadrature grid and saved seed-10 dual vector
`log_z_stride_nrpt_n1` (ZERO new fits).

Outputs:
  - figures/paper_plots/theoph/exp_theoph_2d_fit_vs_kde_seed10.{pdf,png}
  - figures/paper_plots/theoph/exp_theoph_2d_fit_vs_kde_seed10_sharpkde.{pdf,png} (diagnostic comparison if needed)
"""

from __future__ import annotations

import os
os.environ.setdefault("JAX_PLATFORMS", "cpu")

from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.special import logsumexp
from scipy.stats import gaussian_kde

ROOT = Path("/home/dev/pro_efp")
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from paper_plots.final_panels.common import DATA_ROOT, PAL, apply_final_style
from run_theoph import make_theoph_model_and_ref

OUT_DIR = ROOT / "figures/paper_plots/theoph"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def _hpd_levels(Z: np.ndarray, dx_w: np.ndarray, dy_w: np.ndarray, probs=(0.50, 0.80, 0.95)) -> list[float]:
    """Return sorted ascending density thresholds containing `probs` of probability mass."""
    W = np.outer(dx_w, dy_w)
    mass = (Z * W).ravel()
    z_flat = Z.ravel()
    order = np.argsort(-z_flat)
    cdf = np.cumsum(mass[order])
    cdf /= max(float(cdf[-1]), 1e-300)
    levels = []
    for p in probs:
        idx = int(np.searchsorted(cdf, p))
        idx = min(idx, len(z_flat) - 1)
        levels.append(float(z_flat[order[idx]]))
    levels = sorted(set(lv for lv in levels if lv > 0.0))
    return levels


def _build_grid_figure(
    nodes: list[np.ndarray],
    w1d: list[np.ndarray],
    p2d_by_pair: dict[tuple[int, int], dict[str, np.ndarray]],
    th_nls: np.ndarray,
    *,
    kde_bw: str | float = "scott",
    out_stem: str = "exp_theoph_2d_fit_vs_kde_seed10",
) -> None:
    apply_final_style()
    plt.rcParams.update({
        "font.size": 7.5,
        "axes.labelsize": 7.5,
        "axes.titlesize": 7.8,
        "xtick.labelsize": 6.5,
        "ytick.labelsize": 6.5,
    })

    dim_labels = [r"$\log k_a$", r"$\log k_e$", r"$\log V$"]
    # Tight, informative windows covering both the 12 subjects and the posterior support
    dim_lims = [
        (-1.25, 2.55),   # log k_a
        (-3.45, -1.75),  # log k_e
        (-1.35, -0.35),  # log V
    ]

    pairs = [(0, 1), (0, 2), (1, 2)]
    kde_title = "Empirical 2D KDE\n(12 subjects, Scott)" if kde_bw == "scott" else f"Empirical 2D KDE\n(12 subjects, bw={kde_bw})"
    col_specs = [
        ("kde",    kde_title,                  "Reds",   "#9e1b1b"),
        ("stride", "STRIDE ($N=1$, seed 10)\n(exact 2D marginal)", "Blues",  "#004c7a"),
        ("qstar",  "Exact $Q^\\star$\n(reference)",               "Blues",  "#111111"),
        ("bayes",  "Bayes\n(tempered)",                           "Greys",  "#333333"),
    ]

    fig, axes = plt.subplots(3, 4, figsize=(8.2, 5.95), gridspec_kw=dict(wspace=0.14, hspace=0.28, left=0.085, right=0.985, top=0.90, bottom=0.115))

    for ri, (d0, d1) in enumerate(pairs):
        x_nodes, y_nodes = nodes[d0], nodes[d1]
        wx, wy = w1d[d0], w1d[d1]
        xlim, ylim = dim_lims[d0], dim_lims[d1]

        # Fine uniform grid for smooth 2D Empirical KDE
        xg = np.linspace(xlim[0], xlim[1], 160)
        yg = np.linspace(ylim[0], ylim[1], 160)
        Xg, Yg = np.meshgrid(xg, yg, indexing="ij")
        kde = gaussian_kde(np.vstack([th_nls[:, d0], th_nls[:, d1]]), bw_method=kde_bw)
        Z_kde = kde(np.vstack([Xg.ravel(), Yg.ravel()])).reshape(Xg.shape)
        wxg = np.full(len(xg), xg[1] - xg[0])
        wyg = np.full(len(yg), yg[1] - yg[0])

        # Local-peak count check inside the plotting window
        mx = (x_nodes >= xlim[0]) & (x_nodes <= xlim[1])
        my = (y_nodes >= ylim[0]) & (y_nodes <= ylim[1])
        X_gl, Y_gl = np.meshgrid(x_nodes[mx], y_nodes[my], indexing="ij")

        # Shared vmax for STRIDE & Exact Q* so their visual comparison is 1-to-1
        zmax_pro = max(
            float(np.max(p2d_by_pair[(d0, d1)]["stride"][np.ix_(mx, my)])),
            float(np.max(p2d_by_pair[(d0, d1)]["qstar"][np.ix_(mx, my)])),
        )

        for ci, (key, title, cmap, c_line) in enumerate(col_specs):
            ax = axes[ri, ci]
            if key == "kde":
                X, Y, Z = Xg, Yg, Z_kde
                lvls_hpd = _hpd_levels(Z, wxg, wyg, probs=(0.50, 0.80, 0.95))
                zmax = float(np.max(Z))
            else:
                Z_full = p2d_by_pair[(d0, d1)][key]
                X, Y = X_gl, Y_gl
                Z = Z_full[np.ix_(mx, my)]
                lvls_hpd = _hpd_levels(Z_full, wx, wy, probs=(0.50, 0.80, 0.95))
                zmax = zmax_pro if key in ("stride", "qstar") else float(np.max(Z))

            # Soft filled density + crisp 50% / 80% / 95% HPD contour lines
            fill_lvls = np.linspace(0.02 * zmax, zmax, 14)
            ax.contourf(X, Y, Z, levels=fill_lvls, cmap=cmap, alpha=0.88, extend="max", zorder=1)
            if len(lvls_hpd) >= 1:
                # lvls_hpd sorted ascending: [95%, 80%, 50%]
                lws = [0.55, 0.80, 1.05][-len(lvls_hpd):]
                lss = [":", "--", "-"][-len(lvls_hpd):]
                ax.contour(X, Y, Z, levels=lvls_hpd, colors=c_line, linewidths=lws, linestyles=lss, zorder=3)

            # Overlay the 12 individual subjects' NLS fits on every panel for direct alignment check
            ax.scatter(
                th_nls[:, d0], th_nls[:, d1],
                s=13, facecolor="#d62728" if key != "kde" else "#111111",
                edgecolor="white", linewidths=0.35, marker="D", alpha=0.92, zorder=5,
            )

            ax.set_xlim(xlim)
            ax.set_ylim(ylim)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.grid(True, which="major", color="#e8e8e8", lw=0.45, zorder=0)

            if ri == 0:
                ax.set_title(title, pad=5, fontweight="bold")
            if ci == 0:
                ax.set_ylabel(dim_labels[d1])
            else:
                ax.tick_params(labelleft=False)
            ax.set_xlabel(dim_labels[d0])

    # Shared footer note explaining contours and markers
    fig.text(
        0.535, 0.012,
        "Contours mark 50% (solid), 80% (dashed), and 95% (dotted) highest-density regions. "
        "Diamonds mark the 12 individual subjects' NLS parameter fits.",
        ha="center", va="bottom", fontsize=6.5, color="#444444",
    )

    out_pdf = OUT_DIR / f"{out_stem}.pdf"
    out_png = OUT_DIR / f"{out_stem}.png"
    fig.savefig(out_pdf, format="pdf")
    fig.savefig(out_png, format="png", dpi=300)
    plt.close(fig)
    print(f"[SAVED] {out_pdf} & {out_png}", flush=True)


def main() -> None:
    model_bat, _, ref_bat, pre_bat = make_theoph_model_and_ref(tier="bateman", mode="pointwise", grid="gl")
    d10 = np.load(DATA_ROOT / "theoph/posterior_predictive_seed10.npz")
    log_z_n1 = np.asarray(d10["log_z_stride_nrpt_n1"], dtype=np.float64)
    th_nls = np.asarray(d10["theta_nls_bateman"], dtype=np.float64)

    shape_3d = tuple(int(x) for x in ref_bat["grid_shape"])
    nodes = [np.asarray(ref_bat[f"nodes_1d_{k}"], dtype=np.float64) for k in range(3)]
    w1d = [np.asarray(ref_bat[f"w_1d_{k}"], dtype=np.float64) for k in range(3)]

    Phi = np.asarray(pre_bat["Phi"], dtype=np.float64)
    log_w = np.asarray(pre_bat["log_w"], dtype=np.float64)
    log_pi = np.asarray(pre_bat["log_prior"], dtype=np.float64)
    lam = float(ref_bat["lam"])
    n_obs = int(model_bat.n)

    def _norm(lu: np.ndarray) -> np.ndarray:
        lw = log_w + lu
        lw -= logsumexp(lw)
        return np.exp(lw)

    w_qs = _norm(np.asarray(ref_bat["log_q_star"], dtype=np.float64))
    w_s1 = _norm(log_pi + Phi @ ((lam / float(n_obs)) * np.exp(-log_z_n1)))
    w_tb = _norm(log_pi + (lam / float(n_obs)) * np.sum(np.log(np.maximum(Phi, 1e-300)), axis=1))

    def _marg2d(w_flat: np.ndarray, d0: int, d1: int) -> np.ndarray:
        ax_out = ({0, 1, 2} - {d0, d1}).pop()
        w2 = np.sum(w_flat.reshape(shape_3d), axis=ax_out)
        return w2 / np.outer(w1d[d0], w1d[d1])

    p2d_by_pair: dict[tuple[int, int], dict[str, np.ndarray]] = {}
    for d0, d1 in [(0, 1), (0, 2), (1, 2)]:
        p2d_by_pair[(d0, d1)] = {
            "stride": _marg2d(w_s1, d0, d1),
            "qstar": _marg2d(w_qs, d0, d1),
            "bayes": _marg2d(w_tb, d0, d1),
        }

    # Standard Scott's-rule 2D KDE + sharper bw=0.45 2D KDE companion to inspect local sub-modes
    _build_grid_figure(nodes, w1d, p2d_by_pair, th_nls, kde_bw="scott", out_stem="exp_theoph_2d_fit_vs_kde_seed10")
    _build_grid_figure(nodes, w1d, p2d_by_pair, th_nls, kde_bw=0.45, out_stem="exp_theoph_2d_fit_vs_kde_seed10_bw045")


if __name__ == "__main__":
    main()
