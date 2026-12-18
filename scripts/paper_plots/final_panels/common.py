"""Shared ICML one-file-per-panel styling, palette, and export helpers for `figures/paper_plots/final/`.

Strictly follows `markdowns/extra_plots.md` and `markdowns/plots_to_generate.md`:
  - Output directory: `figures/paper_plots/final/`
  - Every panel saved as `<stem>.pdf` (vector, Type-42 fonts), `<stem>.png` (300 dpi), and `<stem>.csv`
  - Separate legend files: `<fig_id>_legend.pdf` and `<fig_id>_legend.png`
  - No panel letters and no titles inside panel files (LaTeX subcaptions carry them)
  - Exact print dimensions: 2.2 x 1.75 in (3-across), 3.3 x 1.9 in (2-across)
  - Unified STRIDE (N=1) style everywhere: dashed line + filled star at endpoint
  - Never draw MFLD or PP-MCMC at N = 1
  - Clean terminology: STRIDE, MFLD, PP-MCMC, particle ensemble, tilt Q_z_bar, estimated dual certificate
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, List, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path("/home/dev/pro_efp")
DATA_ROOT = ROOT / "results" / "paper_plots"
FINAL_DIR = ROOT / "figures" / "paper_plots" / "final"
FINAL_DIR.mkdir(parents=True, exist_ok=True)

# Exact physical print sizes from markdowns/extra_plots.md
SIZE_3: Tuple[float, float] = (2.20, 1.75)   # 3 panels across
SIZE_2: Tuple[float, float] = (3.30, 1.90)   # 2 panels across

# Colorblind-safe Okabe-Ito palette
PAL = {
    "stride":      "#0072B2",  # Strong blue (primary)
    "stride_dark": "#004488",  # Deep navy (STRIDE-NRPT / secondary STRIDE)
    "stride_lt":   "#56B4E9",  # Sky blue
    "pp_block":    "#009E73",  # Bluish green (PP-MCMC block)
    "pp_joint":    "#117733",  # Dark teal-green (PP-MCMC joint)
    "mfld":        "#D55E00",  # Vermilion (MFLD)
    "exact":       "#111111",  # Black (Exact Q* / G)
    "cert":        "#009E73",  # Emerald (Estimated dual certificate)
    "kl_fwd":      "#D55E00",  # Vermilion (Forward KL)
    "kl_rev":      "#882255",  # Deep wine/purple (Reverse KL)
    "bayes_1":     "#666666",  # Dark neutral gray (Bayes k=1 / Tempered Bayes / D=2 fixed)
    "bayes_2":     "#7B4EA3",  # Muted purple (Bayes k=2 / D=10)
    "bayes_flex":  "#8C564B",  # Warm brown (Bayes D=2 learnt sigma_0)
    "accent":      "#CC79A7",  # Reddish purple
}


def apply_final_style() -> None:
    """Apply consistent ICML print-size matplotlib styling (Type-42 fonts)."""
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 6.8,
        "axes.labelsize": 7.0,
        "axes.titlesize": 7.0,
        "xtick.labelsize": 6.0,
        "ytick.labelsize": 6.0,
        "legend.fontsize": 6.2,
        "axes.linewidth": 0.65,
        "lines.linewidth": 1.15,
        "lines.markersize": 3.5,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 2.6,
        "ytick.major.size": 2.6,
        "xtick.minor.size": 1.5,
        "ytick.minor.size": 1.5,
        "grid.linewidth": 0.4,
        "grid.alpha": 0.32,
        "grid.color": "#cccccc",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.dpi": 300,
    })


def clean_ax(ax: plt.Axes, *, ygrid: bool = True, xgrid: bool = False) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if ygrid and xgrid:
        ax.grid(True, which="major", axis="both", linestyle="-", alpha=0.30, zorder=0)
    elif ygrid:
        ax.grid(True, which="major", axis="y", linestyle="-", alpha=0.30, zorder=0)
    elif xgrid:
        ax.grid(True, which="major", axis="x", linestyle="-", alpha=0.30, zorder=0)
    else:
        ax.grid(False)
    ax.set_axisbelow(True)


def make_panel_fig(size: Tuple[float, float] = SIZE_3) -> Tuple[plt.Figure, plt.Axes]:
    fig, ax = plt.subplots(figsize=size, constrained_layout=True)
    return fig, ax


def save_panel(
    fig: plt.Figure,
    stem: str,
    df_csv: pd.DataFrame | None = None,
) -> Tuple[Path, Path, Path | None]:
    """Save vector PDF, 300 dpi PNG, and optional plotted-values CSV into `figures/paper_plots/final/`."""
    pdf_p = FINAL_DIR / f"{stem}.pdf"
    png_p = FINAL_DIR / f"{stem}.png"
    fig.savefig(pdf_p, bbox_inches="tight", pad_inches=0.03)
    fig.savefig(png_p, dpi=300, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    csv_p = None
    if df_csv is not None:
        csv_p = FINAL_DIR / f"{stem}.csv"
        df_csv.to_csv(csv_p, index=False)
    print(f"  [FINAL] {stem}.{{pdf,png{',csv' if csv_p else ''}}}", flush=True)
    return pdf_p, png_p, csv_p


def save_legend(
    handles: Sequence[Any],
    labels: Sequence[str],
    fig_id: str,
    *,
    ncol: int | None = None,
    fontsize: float = 6.3,
) -> Tuple[Path, Path]:
    """Export standalone legend PDF + PNG (`<fig_id>_legend.{pdf,png}`)."""
    nc = ncol if ncol is not None else len(labels)
    fig = plt.figure(figsize=(6.6, 0.45))
    fig.legend(
        handles,
        labels,
        loc="center",
        ncol=nc,
        frameon=False,
        fontsize=fontsize,
        handlelength=1.8,
        columnspacing=1.2,
        handletextpad=0.45,
    )
    pdf_p = FINAL_DIR / f"{fig_id}_legend.pdf"
    png_p = FINAL_DIR / f"{fig_id}_legend.png"
    fig.savefig(pdf_p, bbox_inches="tight", pad_inches=0.02, transparent=True)
    fig.savefig(png_p, dpi=300, bbox_inches="tight", pad_inches=0.02, transparent=True)
    plt.close(fig)
    print(f"  [LEGEND] {fig_id}_legend.{{pdf,png}}", flush=True)
    return pdf_p, png_p
