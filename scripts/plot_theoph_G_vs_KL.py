#!/usr/bin/env python3
"""Plot Seed-10 Theophylline log-score trace curves of G(z) vs. KL(Q_z || Q*) and KL(Q* || Q_z).

Produces 4 publication-ready figures (separate by tier and iterate type, separate panels per method x N):
  1. figures/theoph/fig_theoph_bateman_G_vs_KL_raw_zt.png
  2. figures/theoph/fig_theoph_bateman_G_vs_KL_polyak.png
  3. figures/theoph/fig_theoph_mm_ode_G_vs_KL_raw_zt.png
  4. figures/theoph/fig_theoph_mm_ode_G_vs_KL_polyak.png

Reads strictly from: results/theoph_seed10_dense_G_vs_KL.csv
"""

from __future__ import annotations

import math
from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR / "src"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from pro_efp.plot_labels import apply_pub_style

RESULTS_CSV = ROOT_DIR / "results" / "theoph_seed10_dense_G_vs_KL.csv"
FIG_DIR = ROOT_DIR / "figures" / "theoph"
FIG_DIR.mkdir(parents=True, exist_ok=True)


def _fmt_sci(v: float) -> str:
    if not np.isfinite(v) or v <= 0:
        return "n/a"
    exp = int(math.floor(math.log10(v)))
    mant = v / (10.0 ** exp)
    return f"{mant:.1f}e{exp}"


def _cert_label(df: pd.DataFrame, z_sym: str) -> str:
    if "cert_steps" in df.columns and "cert_chains" in df.columns:
        st = int(df["cert_steps"].dropna().iloc[0])
        ch = int(df["cert_chains"].dropna().iloc[0])
        st_str = f"{st // 1000}k" if (st >= 1000 and st % 1000 == 0) else str(st)
        return rf"Estimated $\widehat G({z_sym})$ (NRPT: {st_str} steps, {ch} parallel)"
    return rf"Estimated $\widehat G({z_sym})$ (NRPT)"


def make_figure(df: pd.DataFrame, tier: str, iterate: str) -> Path:
    apply_pub_style(font_size=9.6)

    sub_ti = df[(df["tier"] == tier) & (df["iterate"] == iterate)].copy()
    ns = [4, 32]
    methods = [
        ("EFP-NRPT-GHMC", "STRIDE-NRPT"),
        ("2026-HMC-MEADS", "PP-MCMC"),
        ("WGF", "MFLD ($h=2^{-7}$)"),
    ]

    # Global y-limits for this figure so all 6 panels share an identical log scale
    pos_vals = []
    for col in ("G_exact", "G_cert_plug", "kl_fwd", "kl_rev"):
        arr = sub_ti[col].dropna().to_numpy(dtype=float)
        arr = arr[np.isfinite(arr) & (arr > 0)]
        if arr.size > 0:
            pos_vals.append(arr)
    all_pos = np.concatenate(pos_vals)
    y_min = max(1e-7, 10.0 ** (math.floor(math.log10(float(np.min(all_pos)))) - 0.35))
    y_max = 10.0 ** (math.ceil(math.log10(float(np.max(all_pos)))) + 0.35)

    fig, axes = plt.subplots(2, 3, figsize=(15.4, 8.2), dpi=220, sharex=True, sharey=True)
    fig.subplots_adjust(top=0.845, bottom=0.085, left=0.068, right=0.985, hspace=0.28, wspace=0.11)

    mark_ckpts = {100, 1000, 2500, 5000, 10000, 14000, 20000}
    z_sym = "z_t" if iterate == "raw" else r"\bar z_t"
    iter_title = "Raw Iterate $z_t$" if iterate == "raw" else r"Polyak / Tail Average $\bar z_t$"
    tier_title = "Tier 1: Bateman (Analytical PK)" if tier == "bateman" else "Tier 2: Michaelis–Menten RK4 ODE"

    legend_handles, legend_labels = None, None

    for r_idx, N in enumerate(ns):
        for c_idx, (m_key, m_label) in enumerate(methods):
            ax = axes[r_idx, c_idx]
            cur = sub_ti[(sub_ti["method"] == m_key) & (sub_ti["N"] == N)].sort_values("checkpoint")
            xs = cur["checkpoint"].to_numpy(dtype=float) / 1000.0
            ckpts = cur["checkpoint"].to_numpy(dtype=int)
            mark_idx = [i for i, c in enumerate(ckpts) if c in mark_ckpts]

            g_ex = cur["G_exact"].to_numpy(dtype=float)
            kl_f = cur["kl_fwd"].to_numpy(dtype=float)
            kl_r = cur["kl_rev"].to_numpy(dtype=float)
            g_cp = cur["G_cert_plug"].to_numpy(dtype=float)

            # Subtle dominance envelope shading between max(KL_fwd, KL_rev) and G_exact
            kl_max = np.maximum(kl_f, kl_r)
            valid_fill = np.isfinite(g_ex) & np.isfinite(kl_max) & (g_ex > 0) & (kl_max > 0)
            ax.fill_between(
                xs[valid_fill], kl_max[valid_fill], g_ex[valid_fill],
                color="#005AB5", alpha=0.08, zorder=1,
            )

            # 1. Exact G(z)
            ax.semilogy(
                xs, g_ex,
                color="#005AB5", ls="-", lw=2.35, marker="o", ms=4.6,
                markevery=mark_idx, markeredgecolor="white", markeredgewidth=0.5,
                label=rf"Exact $G({z_sym}) = \lambda D_L(\mu({z_sym}), {z_sym})$",
                zorder=6,
            )

            # 2. Practical NRPT certifier estimate G_hat(z)
            c_mask = np.isfinite(g_cp) & (g_cp > 0)
            ax.semilogy(
                xs[c_mask], g_cp[c_mask],
                color="#009E73", ls=":", lw=1.35, marker="o", ms=5.8,
                markerfacecolor="none", markeredgecolor="#009E73", markeredgewidth=1.35,
                label=_cert_label(df, z_sym),
                zorder=7,
            )

            # 3. Forward KL(Q_z || Q*)
            ax.semilogy(
                xs, kl_f,
                color="#D55E00", ls="--", lw=1.9, marker="^", ms=4.6,
                markevery=mark_idx, markeredgecolor="white", markeredgewidth=0.45,
                label=rf"$\mathrm{{KL}}(Q_{{{z_sym}}} \Vert Q_{{z^*}})$",
                zorder=4,
            )

            # 4. Reverse KL(Q* || Q_z)
            ax.semilogy(
                xs, kl_r,
                color="#CC3377", ls="-.", lw=1.85, marker="D", ms=4.2,
                markevery=mark_idx, markeredgecolor="white", markeredgewidth=0.45,
                label=rf"$\mathrm{{KL}}(Q_{{z^*}} \Vert Q_{{{z_sym}}})$",
                zorder=4,
            )

            if r_idx == 0 and c_idx == 0:
                legend_handles, legend_labels = ax.get_legend_handles_labels()

            ax.set_title(f"{m_label} ($N={N}$)", fontsize=10.2, fontweight="bold")
            ax.set_xlim(-0.4, 20.6)
            ax.set_ylim(y_min, y_max)
            ax.grid(True, which="major", alpha=0.25)
            ax.grid(True, which="minor", alpha=0.10)

            if r_idx == 1:
                ax.set_xlabel("Outer Iteration $t$ (×1,000)")
            if c_idx == 0:
                ax.set_ylabel("Divergence / Gap [nats] ↓ (log scale)")

            # Crisp final-iterate summary box positioned in open whitespace
            g_end = float(g_ex[-1])
            kf_end = float(kl_f[-1])
            kr_end = float(kl_r[-1])
            ratio = g_end / max(kf_end + kr_end, 1e-30)
            box_txt = (
                f"At $t=20$k:\n"
                f"$G$: {_fmt_sci(g_end)}\n"
                f"$\\mathrm{{KL}}_{{\\mathrm{{fwd}}}}$: {_fmt_sci(kf_end)}\n"
                f"$\\mathrm{{KL}}_{{\\mathrm{{rev}}}}$: {_fmt_sci(kr_end)}\n"
                f"$G/(\\mathrm{{KL}}_{{\\mathrm{{fwd}}}}+\\mathrm{{KL}}_{{\\mathrm{{rev}}}})$: {ratio:.2f}×"
            )
            if m_key == "EFP-NRPT-GHMC":
                bx, by, ha, va = 0.965, 0.955, "right", "top"
            else:
                bx, by, ha, va = 0.035, 0.055, "left", "bottom"
            ax.text(
                bx, by, box_txt,
                transform=ax.transAxes, ha=ha, va=va, fontsize=7.6,
                bbox=dict(boxstyle="round,pad=0.30", fc="white", ec="#CCCCCC", alpha=0.93),
                zorder=9,
            )

    fig.legend(
        legend_handles, legend_labels,
        loc="upper center", bbox_to_anchor=(0.525, 0.928),
        ncol=4, frameon=True, fontsize=8.8, handlelength=2.4, columnspacing=1.4,
    )
    fig.suptitle(
        f"Theophylline Log-Score ({tier_title}) — {iter_title} (Seed 10): $G(z)$ Certificate Dominating Forward & Reverse KL",
        fontsize=11.4, fontweight="bold", y=0.978,
    )

    out_name = f"fig_theoph_{tier}_G_vs_KL_{'raw_zt' if iterate == 'raw' else 'polyak'}.png"
    out_path = FIG_DIR / out_name
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out_path}")
    return out_path


def make_stride_only_figure(df: pd.DataFrame, iterate: str) -> Path:
    """2x2 STRIDE-NRPT-only figure (rows: Bateman & MM-ODE; cols: N=4 & N=32)."""
    apply_pub_style(font_size=9.8)

    sub = df[(df["method"] == "EFP-NRPT-GHMC") & (df["iterate"] == iterate)].copy()
    tiers = [
        ("bateman", "Tier 1: Bateman (Analytical PK)"),
        ("mm_ode", "Tier 2: Michaelis–Menten RK4 ODE"),
    ]
    ns = [4, 32]

    pos_vals = []
    for col in ("G_exact", "G_cert_plug", "kl_fwd", "kl_rev"):
        arr = sub[col].dropna().to_numpy(dtype=float)
        arr = arr[np.isfinite(arr) & (arr > 0)]
        if arr.size > 0:
            pos_vals.append(arr)
    all_pos = np.concatenate(pos_vals)
    y_min = max(1e-7, 10.0 ** (math.floor(math.log10(float(np.min(all_pos)))) - 0.25))
    y_max = 10.0 ** (math.ceil(math.log10(float(np.max(all_pos)))) + 0.30)

    fig, axes = plt.subplots(2, 2, figsize=(12.4, 8.0), dpi=220, sharex=True, sharey=True)
    fig.subplots_adjust(top=0.845, bottom=0.085, left=0.082, right=0.985, hspace=0.27, wspace=0.12)

    mark_ckpts = {100, 1000, 2500, 5000, 10000, 14000, 20000}
    z_sym = "z_t" if iterate == "raw" else r"\bar z_t"
    iter_title = "Raw Iterate $z_t$" if iterate == "raw" else r"Polyak / Tail Average $\bar z_t$"

    legend_handles, legend_labels = None, None

    for r_idx, (tier, tier_lbl) in enumerate(tiers):
        for c_idx, N in enumerate(ns):
            ax = axes[r_idx, c_idx]
            cur = sub[(sub["tier"] == tier) & (sub["N"] == N)].sort_values("checkpoint")
            xs = cur["checkpoint"].to_numpy(dtype=float) / 1000.0
            ckpts = cur["checkpoint"].to_numpy(dtype=int)
            mark_idx = [i for i, c in enumerate(ckpts) if c in mark_ckpts]

            g_ex = cur["G_exact"].to_numpy(dtype=float)
            kl_f = cur["kl_fwd"].to_numpy(dtype=float)
            kl_r = cur["kl_rev"].to_numpy(dtype=float)
            g_cp = cur["G_cert_plug"].to_numpy(dtype=float)

            kl_max = np.maximum(kl_f, kl_r)
            valid_fill = np.isfinite(g_ex) & np.isfinite(kl_max) & (g_ex > 0) & (kl_max > 0)
            ax.fill_between(
                xs[valid_fill], kl_max[valid_fill], g_ex[valid_fill],
                color="#005AB5", alpha=0.09, zorder=1,
            )

            ax.semilogy(
                xs, g_ex,
                color="#005AB5", ls="-", lw=2.45, marker="o", ms=4.8,
                markevery=mark_idx, markeredgecolor="white", markeredgewidth=0.5,
                label=rf"Exact $G({z_sym}) = \lambda D_L(\mu({z_sym}), {z_sym})$",
                zorder=6,
            )
            c_mask = np.isfinite(g_cp) & (g_cp > 0)
            ax.semilogy(
                xs[c_mask], g_cp[c_mask],
                color="#009E73", ls=":", lw=1.45, marker="o", ms=6.0,
                markerfacecolor="none", markeredgecolor="#009E73", markeredgewidth=1.4,
                label=_cert_label(df, z_sym),
                zorder=7,
            )
            ax.semilogy(
                xs, kl_f,
                color="#D55E00", ls="--", lw=2.0, marker="^", ms=4.8,
                markevery=mark_idx, markeredgecolor="white", markeredgewidth=0.45,
                label=rf"$\mathrm{{KL}}(Q_{{{z_sym}}} \Vert Q_{{z^*}})$",
                zorder=4,
            )
            ax.semilogy(
                xs, kl_r,
                color="#CC3377", ls="-.", lw=1.95, marker="D", ms=4.4,
                markevery=mark_idx, markeredgecolor="white", markeredgewidth=0.45,
                label=rf"$\mathrm{{KL}}(Q_{{z^*}} \Vert Q_{{{z_sym}}})$",
                zorder=4,
            )

            if r_idx == 0 and c_idx == 0:
                legend_handles, legend_labels = ax.get_legend_handles_labels()

            ax.set_title(f"{tier_lbl} — STRIDE-NRPT ($N={N}$)", fontsize=10.0, fontweight="bold")
            ax.set_xlim(-0.4, 20.6)
            ax.set_ylim(y_min, y_max)
            ax.grid(True, which="major", alpha=0.25)
            ax.grid(True, which="minor", alpha=0.10)

            if r_idx == 1:
                ax.set_xlabel("Outer Iteration $t$ (×1,000)")
            if c_idx == 0:
                ax.set_ylabel("Divergence / Gap [nats] ↓ (log scale)")

            g_end = float(g_ex[-1])
            kf_end = float(kl_f[-1])
            kr_end = float(kl_r[-1])
            ratio = g_end / max(kf_end + kr_end, 1e-30)
            box_txt = (
                f"At $t=20$k:\n"
                f"$G$: {_fmt_sci(g_end)}\n"
                f"$\\mathrm{{KL}}_{{\\mathrm{{fwd}}}}$: {_fmt_sci(kf_end)}\n"
                f"$\\mathrm{{KL}}_{{\\mathrm{{rev}}}}$: {_fmt_sci(kr_end)}\n"
                f"$G/(\\mathrm{{KL}}_{{\\mathrm{{fwd}}}}+\\mathrm{{KL}}_{{\\mathrm{{rev}}}})$: {ratio:.2f}×"
            )
            ax.text(
                0.968, 0.955, box_txt,
                transform=ax.transAxes, ha="right", va="top", fontsize=7.9,
                bbox=dict(boxstyle="round,pad=0.32", fc="white", ec="#CCCCCC", alpha=0.94),
                zorder=9,
            )

    fig.legend(
        legend_handles, legend_labels,
        loc="upper center", bbox_to_anchor=(0.535, 0.928),
        ncol=4, frameon=True, fontsize=8.6, handlelength=2.3, columnspacing=1.2,
    )
    fig.suptitle(
        f"Theophylline Log-Score (STRIDE-NRPT Only) — {iter_title} (Seed 10): $G(z)$ Dominating Forward & Reverse KL",
        fontsize=11.3, fontweight="bold", y=0.978,
    )

    out_name = f"fig_theoph_stride_only_G_vs_KL_{'raw_zt' if iterate == 'raw' else 'polyak'}.png"
    out_path = FIG_DIR / out_name
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out_path}")
    return out_path


def main() -> None:
    df = pd.read_csv(RESULTS_CSV)
    for tier in ("bateman", "mm_ode"):
        for iterate in ("raw", "polyak"):
            make_figure(df, tier, iterate)
    for iterate in ("raw", "polyak"):
        make_stride_only_figure(df, iterate)


if __name__ == "__main__":
    main()
