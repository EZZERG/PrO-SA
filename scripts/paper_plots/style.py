"""Shared ICML 2026 styling, palette, labels, and export helpers for Section 5 plots.

Strictly matches `markdowns/plots_to_generate.md`:
- Single-column width 3.25 in, full-width 6.75 in
- Serif STIX typography (font.size=7, ticks=6, legend=6.5, pdf.fonttype=42)
- Fixed palette: STRIDE (#257de0), MFLD (#f47230), PP-MCMC (#00b894),
  STRIDE-ULA (#6baed6 / #1b4f8c), Exact/Bayes (#191919, #666666, #7b5ea7)
- Centralized terminology rules (no "PS-MCMC", "feature floor", "particle cloud", "frozen tilt")
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

import matplotlib as mpl
import matplotlib.pyplot as plt

ROOT_DIR = Path("/home/dev/pro_efp")
DATA_ROOT = ROOT_DIR / "results/paper_plots"
FIG_ROOT = ROOT_DIR / "figures/paper_plots"

# Configurable method name (can be overridden by CLI arg if needed)
METHOD_NAME = "PrO-SA"

SINGLE_COL_W = 3.25
FULL_WIDTH_W = 6.75

PALETTE: Dict[str, str] = {
    "stride": "#257de0",
    "stride_dark": "#1b4f8c",
    "stride_light": "#6baed6",
    "mfld": "#f47230",
    "pp_mcmc": "#00b894",
    "pp_joint": "#008066",
    "exact": "#191919",
    "bayes_1": "#666666",
    "bayes_2": "#7b5ea7",
    "bayes_flex": "#8c6d46",
    "two_stage": "#b03a2e",
    "grid": "#e6e6e6",
}

STYLES: Dict[str, Dict[str, Any]] = {
    "stride": dict(color=PALETTE["stride"], ls="-", marker="o", lw=1.35, ms=3.5, zorder=6),
    "stride_nrpt": dict(color=PALETTE["stride_dark"], ls="-", marker="P", lw=1.35, ms=3.8, zorder=6),
    "stride_ula": dict(color=PALETTE["stride_light"], ls=":", marker="d", lw=1.25, ms=3.3, zorder=5),
    "mfld": dict(color=PALETTE["mfld"], ls="--", marker="s", lw=1.25, ms=3.3, zorder=4),
    "pp_mcmc": dict(color=PALETTE["pp_mcmc"], ls="-.", marker="^", lw=1.25, ms=3.6, zorder=4),
    "pp_block": dict(color=PALETTE["pp_mcmc"], ls="-.", marker="^", lw=1.25, ms=3.6, zorder=4),
    "pp_joint": dict(color=PALETTE["pp_joint"], ls=":", marker="v", lw=1.2, ms=3.4, zorder=3),
    "exact": dict(color=PALETTE["exact"], ls="-", marker=None, lw=1.2, ms=0, zorder=5),
    "bayes_1": dict(color=PALETTE["bayes_1"], ls=":", marker=None, lw=1.0, ms=0, zorder=2),
    "bayes_2": dict(color=PALETTE["bayes_2"], ls="--", marker=None, lw=1.0, ms=0, zorder=2),
    "bayes_flex": dict(color=PALETTE["bayes_flex"], ls="-.", marker=None, lw=1.0, ms=0, zorder=2),
    "two_stage": dict(color=PALETTE["two_stage"], ls=":", marker=None, lw=1.1, ms=0, zorder=3),
}


def labels_dict(method_name: str = METHOD_NAME) -> Dict[str, str]:
    """Centralized label dictionary enforcing all terminology rules."""
    return {
        "stride": method_name,
        "stride_block": f"{method_name} (Block)",
        "stride_nrpt": f"{method_name} (NRPT)",
        "stride_ula": f"{method_name} (ULA)",
        "stride_mb": f"{method_name} (MB)",
        "mfld": "MFLD",
        "pp_mcmc": "PP-MCMC",
        "pp_block": "PP-MCMC (Block)",
        "pp_joint": "PP-MCMC (Joint)",
        "exact": r"Exact $Q^\star$",
        "rff_error": r"$R=64$ RFF error",
        "ensemble": "Particle ensemble",
        "tilt": r"Tilt $Q_{\bar z}$",
    }


def apply_icml_style() -> None:
    """Apply ICML 2026 two-column serif styling."""
    mpl.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["STIXGeneral", "Times New Roman", "DejaVu Serif"],
            "mathtext.fontset": "stix",
            "font.size": 7.0,
            "axes.labelsize": 7.0,
            "axes.titlesize": 7.0,
            "axes.titleweight": "normal",
            "xtick.labelsize": 6.0,
            "ytick.labelsize": 6.0,
            "legend.fontsize": 6.5,
            "legend.frameon": True,
            "legend.facecolor": "white",
            "legend.edgecolor": "#cccccc",
            "legend.framealpha": 0.92,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.6,
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "xtick.minor.width": 0.4,
            "ytick.minor.width": 0.4,
            "grid.color": PALETTE["grid"],
            "grid.linewidth": 0.5,
            "axes.axisbelow": True,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.03,
        }
    )


def style_axes(ax: plt.Axes, *, ygrid: bool = True, xgrid: bool = False) -> None:
    """Hide top/right spines and apply subtle grid matching the spec."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if ygrid and xgrid:
        ax.grid(True, which="major", color=PALETTE["grid"], linewidth=0.5)
    elif ygrid:
        ax.grid(True, axis="y", which="major", color=PALETTE["grid"], linewidth=0.5)
    elif xgrid:
        ax.grid(True, axis="x", which="major", color=PALETTE["grid"], linewidth=0.5)
    else:
        ax.grid(False)


def _figure_subdir(stem: str) -> str:
    if stem.startswith("exp_theoph_"):
        return "theoph"
    if stem.startswith("exp_rollcall_"):
        return "rollcall"
    if stem.startswith("exp_movielens_"):
        return "movielens"
    if stem.startswith("exp_runtime_"):
        return "runtime"
    return ""


def save_figure(fig: plt.Figure, stem: str, *, out_dir: Path | None = None) -> tuple[Path, Path]:
    """Save both vector .pdf and 300 dpi .png to `figures/paper_plots/<group>/`."""
    if out_dir is None:
        sub = _figure_subdir(stem)
        out_dir = FIG_ROOT / sub if sub else FIG_ROOT
    out_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = out_dir / f"{stem}.pdf"
    png_path = out_dir / f"{stem}.png"
    fig.savefig(pdf_path, format="pdf")
    fig.savefig(png_path, format="png", dpi=300)
    plt.close(fig)
    print(f"[SAVED] {pdf_path} & {png_path}", flush=True)
    return pdf_path, png_path


def update_manifest(section: str, key: str, info: Dict[str, Any]) -> None:
    """Update `results/paper_plots/manifest.json` cleanly."""
    DATA_ROOT.mkdir(parents=True, exist_ok=True)
    mpath = DATA_ROOT / "manifest.json"
    if mpath.exists():
        manifest = json.loads(mpath.read_text(encoding="utf-8"))
    else:
        manifest = {
            "hardware": "NVIDIA GeForce RTX 4090 Laptop GPU (16 GB VRAM), 32-core CPU, IEEE float64 JAX",
            "locked_lambdas": {
                "theophylline": "sqrt(n) = sqrt(120) ≈ 10.95445",
                "rollcall": "n (bpv = 1.0; Senate n=42222, House n=290550)",
                "movielens": "n (lam_over_n = 1.0; n=798742, rank D=2, sigma0=0.60)",
            },
            "baseline_policy": "Baselines (MFLD, PP-MCMC) evaluated at higher N (N>=4 Theoph, N>=8 Roll-Call, N>=4/16 MovieLens); STRIDE N=1 included as N-invariance confirmation.",
            "datasets": {},
            "figures": {},
        }
    manifest.setdefault(section, {})[key] = info
    mpath.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
