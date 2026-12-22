"""Central publication naming, colorblind-safe palette, and matplotlib styling for STRIDE plots & tables.

Maps internal repository keys (e.g. `PrO-EFP`, `PT-EFP`, `PS-MCMC`) to canonical publication
display labels (`STRIDE`, `STRIDE-NRPT`, `PP-MCMC`) without refactoring solver code or breaking
cached JSON/NPZ artifacts.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict

import matplotlib as mpl


@dataclass(frozen=True)
class MethodStyle:
    """Canonical display label and visual styling for a method."""

    label: str
    short_label: str
    color: str
    marker: str
    linestyle: str = "-"
    linewidth: float = 2.0
    zorder: int = 3


# Colorblind-safe publication palette (Okabe-Ito / Tol inspired, high print contrast):
#   - STRIDE family: Cobalt Blue (#005AB5) & Teal (#009E73)
#   - PP-MCMC family: Vermilion (#D55E00) & Slate Purple (#7570B3)
#   - MFLD: Magenta (#CC3377)
#   - Bayes references: Charcoal / Warm Gray / Olive / Ochre Gold
METHOD_STYLES: Dict[str, MethodStyle] = {
    # PrO-SA family (our method)
    "stride": MethodStyle("PrO-SA", "PrO-SA", "#005AB5", "o", "-", 2.3, 6),
    "stride_nrpt": MethodStyle("PrO-SA (NRPT)", "PrO-SA (NRPT)", "#009E73", "P", "-", 2.2, 6),
    "stride_cert": MethodStyle("PrO-SA ($Q_{\\bar z}$)", "PrO-SA ($Q_{\\bar z}$)", "#003B7A", "*", "-", 2.2, 6),
    "stride_mb": MethodStyle("PrO-SA (MB)", "PrO-SA (MB)", "#CC3377", "^", "-", 2.1, 6),
    # PP-MCMC family (McLatchie et al. product-space MCMC)
    "pp_mcmc": MethodStyle("PP-MCMC", "PP-MCMC", "#D55E00", "s", "-", 1.9, 4),
    "pp_bip": MethodStyle("PP-MCMC-Bip", "PP-Bip", "#D55E00", "s", "-", 1.9, 4),
    "pp_joint": MethodStyle("PP-MCMC-Joint", "PP-Joint", "#7570B3", "^", "--", 1.9, 4),
    # MFLD
    "mfld": MethodStyle("MFLD", "MFLD", "#CC3377", "D", "-.", 1.9, 4),
    # Bayes baselines
    "bayes": MethodStyle("Bayes", "Bayes", "#4D4D4D", "X", ":", 1.6, 2),
    "bayes_d2": MethodStyle("Bayes-D2", "Bayes-D2", "#4D4D4D", "X", ":", 1.6, 2),
    "temp_bayes": MethodStyle("Temp-Bayes", "Temp-Bayes", "#8C8C8C", "v", ":", 1.6, 2),
    "bayes_d2_flex": MethodStyle("Bayes-D2-Flex", "D2-Flex", "#66A61E", "h", ":", 1.7, 2),
    "bayes_d10_flex": MethodStyle("Bayes-D10-Flex", "D10-Flex", "#B8860B", "p", "--", 1.7, 2),
    # Empirical / ground truth reference
    "empirical": MethodStyle("Empirical (Held-Out)", "Empirical", "#1A1A1A", "o", "-", 2.0, 5),
}


# Aliases from internal solver / JSON keys to canonical style keys
_KEY_ALIASES: Dict[str, str] = {
    "efp": "stride",
    "pro_efp": "stride",
    "pro-efp": "stride",
    "efp_untemp": "stride",
    "pt_efp": "stride_nrpt",
    "pt-efp": "stride_nrpt",
    "efp_nrpt": "stride_nrpt",
    "bipartite_pt_efp": "stride_nrpt",
    "ps_mcmc": "pp_mcmc",
    "ps-mcmc": "pp_mcmc",
    "ps_bip": "pp_bip",
    "ps-bip": "pp_bip",
    "ps_mcmc_bipartite": "pp_bip",
    "ps-mcmc-bipartite": "pp_bip",
    "ps_joint": "pp_joint",
    "ps-joint": "pp_joint",
    "ps_mcmc_joint": "pp_joint",
    "ps-mcmc-joint": "pp_joint",
    "baseline_mfld": "mfld",
    "bayes_d2_same": "bayes_d2",
    "tempered_bayes_d2": "temp_bayes",
    "tempered_bayes": "temp_bayes",
}


def resolve_style_key(key: str) -> str:
    """Resolve an internal method identifier or slug to a canonical key in `METHOD_STYLES`."""
    k = key.strip().lower()
    if k in METHOD_STYLES:
        return k
    if k in _KEY_ALIASES:
        return _KEY_ALIASES[k]
    # Substring fallback for slugs like `efp_N16_T20k`, `ps_bip_N4_T20k`, `cert_efp_untemp_N16`
    if "pt_efp" in k or "nrpt" in k and ("efp" in k or "stride" in k):
        return "stride_nrpt"
    if "cert" in k and ("efp" in k or "stride" in k):
        return "stride_cert"
    if "efp" in k or "stride" in k:
        return "stride"
    if ("ps_bip" in k or "ps-bip" in k or "bipartite" in k or "pp_bip" in k) and ("ps" in k or "pp" in k):
        return "pp_bip"
    if ("ps_joint" in k or "ps-joint" in k or "joint" in k or "pp_joint" in k) and ("ps" in k or "pp" in k):
        return "pp_joint"
    if "ps_mcmc" in k or "ps-mcmc" in k or "pp_mcmc" in k or "pp-mcmc" in k:
        return "pp_mcmc"
    if "mfld" in k:
        return "mfld"
    if "d10" in k:
        return "bayes_d10_flex"
    if "flex" in k:
        return "bayes_d2_flex"
    if "temp" in k:
        return "temp_bayes"
    if "bayes" in k:
        return "bayes_d2"
    if "emp" in k or "true" in k or "data" in k:
        return "empirical"
    raise KeyError(f"Unrecognized method style key: {key!r}")


def style_for(key: str) -> MethodStyle:
    """Return the canonical `MethodStyle` for any method name or slug."""
    return METHOD_STYLES[resolve_style_key(key)]


def display_name(key: str, *, short: bool = False, suffix: str = "") -> str:
    """Return canonical display label (`STRIDE`, `STRIDE-NRPT`, `PP-MCMC-Bip`, ...)."""
    st = style_for(key)
    base = st.short_label if short else st.label
    return f"{base}{suffix}"


def relabel_text(text: str) -> str:
    """Normalize legacy internal method names in free text / table strings to publication names."""
    replacements = [
        ("Bipartite-PT-EFP", "PrO-SA (NRPT)"),
        ("EFP-NRPT-GHMC", "PrO-SA (NRPT)"),
        ("PT-EFP", "PrO-SA (NRPT)"),
        ("PrO-EFP", "PrO-SA"),
        ("MB-STRIDE", "PrO-SA (MB)"),
        ("STRIDE-NRPT", "PrO-SA (NRPT)"),
        ("STRIDE-ULA", "PrO-SA (ULA)"),
        ("STRIDE", "PrO-SA"),
        ("PS-MCMC-Bipartite-PiG", "PP-MCMC-Bip"),
        ("PS-MCMC-Bipartite", "PP-MCMC-Bip"),
        ("PS-MCMC-Joint", "PP-MCMC-Joint"),
        ("PS-MCMC", "PP-MCMC"),
        ("PS-Bip", "PP-Bip"),
        ("PS-Joint", "PP-Joint"),
    ]
    out = text
    for old, new in replacements:
        out = out.replace(old, new)
    return out


def apply_pub_style(font_size: float = 9.5) -> None:
    """Apply clean, publication-ready matplotlib defaults across all figures."""
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
            "font.size": font_size,
            "axes.titlesize": font_size + 1.0,
            "axes.titleweight": "bold",
            "axes.labelsize": font_size,
            "xtick.labelsize": font_size - 0.7,
            "ytick.labelsize": font_size - 0.7,
            "legend.fontsize": font_size - 1.3,
            "legend.frameon": True,
            "legend.framealpha": 0.92,
            "legend.edgecolor": "#CCCCCC",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.85,
            "axes.grid": False,
            "grid.alpha": 0.25,
            "grid.linewidth": 0.6,
            "figure.dpi": 200,
            "savefig.dpi": 220,
            "savefig.bbox": "tight",
        }
    )


def palette_dict() -> Dict[str, Any]:
    """Export palette & naming mapping for JSON/metadata logging."""
    return {
        k: {
            "label": v.label,
            "short_label": v.short_label,
            "color": v.color,
            "marker": v.marker,
            "linestyle": v.linestyle,
        }
        for k, v in METHOD_STYLES.items()
    }
