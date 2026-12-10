"""Aggregate all verified MovieLens-1M PrO-EFP v2 experiments into a single clean JSON
and generate Figure 6 summarizing:
  (A) 5-seed matched N=1 & N=16 (lam = sqrt(n*p), T=20k) Test NLL & Cov80
  (B) Seed 0 N-scaling curve (N = 1, 4, 8, 16) for Test NLL and D_L
  (C) Seed 0 lambda = n (N = 4, T = 20k) Test NLL & Cov80 (including Two-Start)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path("/home/dev/pro_efp")
RES = ROOT / "results/movielens_v2"
FIG = ROOT / "reports/figures/movielens_v2"
FIG.mkdir(parents=True, exist_ok=True)


def _load(p: Path) -> Dict[str, Any]:
    return json.loads(p.read_text())


def _extract_metrics(d: Dict[str, Any], last_override: Dict[str, Any] | None = None) -> Dict[str, Any]:
    te = d["test_eval"]
    ve = d.get("val_eval", {})
    la = last_override if last_override is not None else d.get("last_iter_test")
    out: Dict[str, Any] = {
        "val_nll": float(ve.get("nll", d.get("val_nll", np.nan))),
        "test_nll": float(te["nll"]),
        "nll_pol": float(te["nll_pol"]),
        "nll_con": float(te["nll_con"]),
        "rps": float(te["rps"]),
        "brier": float(te["brier"]),
        "acc": float(te["acc"]),
        "rmse": float(te["rmse"]),
        "ece_rpit": float(te["ece_rpit"]),
        "cov50_all": float(te["cov50_all"]),
        "cov80_all": float(te["cov80_all"]),
        "cov80_pol": float(te["cov80_pol"]),
        "cov80_con": float(te["cov80_con"]),
        "wall_seconds": float(d.get("wall_seconds", np.nan)),
    }
    if la is not None:
        out["last_test_nll"] = float(la["nll"])
        out["last_rps"] = float(la["rps"])
        out["last_brier"] = float(la["brier"])
        out["last_ece_rpit"] = float(la["ece_rpit"])
        out["last_cov80_all"] = float(la["cov80_all"])
        out["last_cov80_pol"] = float(la["cov80_pol"])
    for k in ("dl_vs_efp_n16", "dl_vs_efp_20k", "dl_vs_efp_ref", "drift_dl", "sweeps", "T", "N", "h_step", "sigma0_fit", "tau1_fit", "tau4_fit", "best_eta", "dl_two_start", "tv_test_two_start"):
        if k in d:
            out[k] = d[k]
    return out


def _agg(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    keys = [
        "val_nll", "test_nll", "nll_pol", "nll_con", "rps", "brier", "acc", "rmse",
        "ece_rpit", "cov50_all", "cov80_all", "cov80_pol", "cov80_con", "wall_seconds",
        "last_test_nll", "last_rps", "last_brier", "last_ece_rpit", "last_cov80_all", "last_cov80_pol",
        "dl_vs_efp_n16", "drift_dl",
    ]
    out: Dict[str, Any] = {"n_seeds": len(rows)}
    for k in keys:
        vals = [r[k] for r in rows if k in r and r[k] is not None and np.isfinite(r[k])]
        if len(vals) == len(rows) and len(vals) > 0:
            out[k] = {
                "mean": float(np.mean(vals)),
                "sd": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
                "per_seed": [float(v) for v in vals],
            }
    return out


def main() -> None:
    summary: Dict[str, Any] = {"phase0_per_seed": {}}

    # Phase 0 metadata per seed
    for s in range(5):
        sd = RES / f"seed{s}"
        p0 = _load(sd / "phase0_locked.json")
        bf = _load(sd / "baseline_bayes_D2_flex.json")
        b10 = _load(sd / "baseline_bayes_D10_flex.json")
        pr = p0["prior"]
        summary["phase0_per_seed"][f"seed{s}"] = {
            "tau1": pr["tau1"], "tau4": pr["tau4"], "sigma0": pr["sigma0"],
            "sigma_b": pr["sigma_b"], "sigma_lat": pr["sigma_lat"], "gamma": pr["gamma"],
            "lam_over_n": p0["lam_over_n"], "lam_abs": p0["lam_abs"],
            "bayes_d2_flex_sigma0": bf.get("sigma0_fit"),
            "bayes_d10_flex_sigma0": b10.get("sigma0_fit"),
        }

    # 1. 5-Seed Matched N=16, T=20k (lam = sqrt(n*p)) + Bayes baselines
    s0_last = _load(RES / "seed0/last_iterates_summary.json")
    n16_specs = {
        "bayes_D2_same": lambda sd: (sd / "baseline_bayes_D2_same.json", None),
        "tempered_bayes_D2": lambda sd: (sd / "baseline_tempered_bayes_D2.json", None),
        "bayes_D2_flex": lambda sd: (sd / "baseline_bayes_D2_flex.json", None),
        "bayes_D10_flex": lambda sd: (sd / "baseline_bayes_D10_flex.json", None),
        "efp_N16_T20k": lambda sd: (sd / "efp_untemp_N16.json", s0_last["efp_untemp_N16"]["last_iter_test"] if sd.name == "seed0" else None),
        "ps_bip_N16_T20k": lambda sd: (sd / "matched_N16/ps_bip_N16_T20k.json", None),
        "ps_joint_N16_T20k": lambda sd: (sd / "matched_N16/ps_joint_N16_T20k.json", None),
        "mfld_N16_T20k": lambda sd: (sd / "matched_N16/mfld_N16_T20k.json", None),
    }
    summary["multiseed_5seed_N16_T20k"] = {}
    for name, fn in n16_specs.items():
        rows = []
        for s in range(5):
            sd = RES / f"seed{s}"
            p, lovr = fn(sd)
            d = _load(p)
            m = _extract_metrics(d, last_override=lovr)
            if "dl_vs_efp_n16" not in m and "dl_vs_efp_20k" in m:
                m["dl_vs_efp_n16"] = m["dl_vs_efp_20k"]
            rows.append(m)
        summary["multiseed_5seed_N16_T20k"][name] = _agg(rows)

    # 2. 5-Seed Matched N=1, T=20k (lam = sqrt(n*p))
    n1_specs = {
        "efp_N1_T20k": "matched_N1/efp_N1_T20k.json",
        "ps_bip_N1_T20k": "matched_N1/ps_bip_N1_T20k.json",
        "ps_joint_N1_T20k": "matched_N1/ps_joint_N1_T20k.json",
        "mfld_N1_T20k": "matched_N1/mfld_N1_T20k.json",
    }
    summary["multiseed_5seed_N1_T20k"] = {}
    for name, rel in n1_specs.items():
        rows = [_extract_metrics(_load(RES / f"seed{s}" / rel)) for s in range(5)]
        summary["multiseed_5seed_N1_T20k"][name] = _agg(rows)

    # 3. Seed 0 Matched N=4, T=20k (lam = sqrt(n*p))
    summary["seed0_N4_T20k_lam_sqrtnp"] = {}
    for slug in ("efp_N4_T20k", "ps_bip_N4_T20k", "ps_joint_N4_T20k", "mfld_N4_T20k"):
        summary["seed0_N4_T20k_lam_sqrtnp"][slug] = _extract_metrics(_load(RES / f"seed0/matched_N4/{slug}.json"))

    # 4. Seed 0 Convergence Check: T=20k vs T=40k at matched N=16 (lam = sqrt(n*p))
    conv_dl = _load(RES / "seed0/matched_N16/conv_20k_vs_40k_summary.json")
    summary["seed0_conv_20k_vs_40k_N16"] = {
        "dl_vs_efp40k": conv_dl,
        "efp_N16_T20k": _extract_metrics(_load(RES / "seed0/efp_untemp_N16.json"), last_override=s0_last["efp_untemp_N16"]["last_iter_test"]),
        "efp_N16_T40k": _extract_metrics(_load(RES / "seed0/matched_N16/efp_N16_T40k.json")),
        "ps_bip_N16_T20k": _extract_metrics(_load(RES / "seed0/matched_N16/ps_bip_N16_T20k.json")),
        "ps_bip_N16_T40k": _extract_metrics(_load(RES / "seed0/matched_N16/ps_bip_N16_T40k.json")),
        "ps_joint_N16_T20k": _extract_metrics(_load(RES / "seed0/matched_N16/ps_joint_N16_T20k.json")),
        "ps_joint_N16_T40k": _extract_metrics(_load(RES / "seed0/matched_N16/ps_joint_N16_T40k.json")),
        "mfld_N16_T20k": _extract_metrics(_load(RES / "seed0/matched_N16/mfld_N16_T20k.json")),
        "mfld_N16_T40k": _extract_metrics(_load(RES / "seed0/matched_N16/mfld_N16_T40k.json")),
    }

    # 5. 5-Seed lambda = n, matched N=4 and N=16 (T=20k) + Seed 0 Two-Start
    summary["seed0_lam1p0n_N4_T20k"] = {}
    for slug in ("efp_N4_T20k", "efp_N4_T20k_bayes", "ps_bip_N4_T20k", "ps_joint_N4_T20k", "mfld_N4_T20k"):
        summary["seed0_lam1p0n_N4_T20k"][slug] = _extract_metrics(_load(RES / f"seed0/lam1_matched_N4/{slug}.json"))

    for n_val, key_name in ((4, "multiseed_5seed_lam1p0n_N4_T20k"), (16, "multiseed_5seed_lam1p0n_N16_T20k")):
        summary[key_name] = {}
        for slug in (f"efp_N{n_val}_T20k", f"ps_bip_N{n_val}_T20k", f"ps_joint_N{n_val}_T20k", f"mfld_N{n_val}_T20k"):
            rows = []
            for s in range(5):
                m = _extract_metrics(_load(RES / f"seed{s}/lam1_matched_N{n_val}/{slug}.json"))
                if "dl_vs_efp_n16" not in m and "dl_vs_efp_ref" in m:
                    m["dl_vs_efp_n16"] = m["dl_vs_efp_ref"]
                rows.append(m)
            summary[key_name][slug] = _agg(rows)

    # 6. Seed 0 & Seed 1 Standalone 4-Ladder NRPT Certifications (earlier 600s baselines + PrO-EFP)
    summary["nrpt_certifications"] = {}
    for s in (0, 1):
        sd = RES / f"seed{s}"
        csum_p = sd / "cert_summary.json"
        if csum_p.exists():
            csum = _load(csum_p)
            summary["nrpt_certifications"][f"seed{s}"] = {}
            for k, v in csum.items():
                te = v["test_eval"]
                summary["nrpt_certifications"][f"seed{s}"][k] = {
                    "n_rungs": v.get("n_rungs"), "n_keep": v.get("n_keep"),
                    "rhat_logq": v.get("rhat_logq"), "ess_logq": v.get("ess_logq"),
                    "max_rhat_probe32": v.get("max_rhat_probe32"), "mean_swap_rate": v.get("mean_swap_rate"),
                    "total_round_trips": v.get("total_round_trips"),
                    "gap_plug": v.get("gap_plug"), "gap_split": v.get("gap_split"),
                    "gap_jk_se": v.get("gap_jk_se"), "gap_quad": v.get("gap_quad"),
                    "test_nll": te["nll"], "rps": te["rps"], "brier": te["brier"],
                    "ece_rpit": te["ece_rpit"], "cov80_all": te["cov80_all"], "cov80_pol": te["cov80_pol"],
                    "wall_seconds": v.get("wall_seconds"),
                }

    # 7. Seed 0 earlier 600s scaling study (kept transparently for N=8, 32, 64 scaling context)
    summary["seed0_scaling_ablation_600s"] = {}
    for fn in (
        "efp_untemp_N1.json", "efp_untemp_N4.json", "efp_untemp_N8.json", "efp_untemp_N16.json", "efp_untemp_N16_bayes.json",
        "baseline_ps_mcmc_bipartite_N8.json", "baseline_ps_mcmc_bipartite_N16.json",
        "baseline_ps_mcmc_joint_N8.json", "baseline_ps_mcmc_joint_N16.json",
        "baseline_mfld_N1.json", "baseline_mfld_N8.json", "baseline_mfld_N16.json", "baseline_mfld_N32.json", "baseline_mfld_N64.json", "baseline_mfld_N64_h005.json",
    ):
        p = RES / "seed0" / fn
        if p.exists():
            summary["seed0_scaling_ablation_600s"][fn.replace(".json", "")] = _extract_metrics(_load(p))

    out_p = RES / "movielens_v2_complete_summary.json"
    out_p.write_text(json.dumps(summary, indent=2))
    print(f"Wrote {out_p}")

    # ---------------- Figure 6: 3-Panel Summary ----------------
    plt.rcParams.update({"font.size": 9.5, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.6), dpi=200)

    # Panel A: 5-Seed Matched N=1 vs N=16 (lam = sqrt(np), T=20k)
    ax = axes[0]
    m_names = ["PrO-EFP", "PS-Bip", "PS-Joint", "MFLD"]
    colors = ["#1b6ca8", "#d95f02", "#7570b3", "#e7298a"]
    x = np.arange(len(m_names))
    w = 0.36
    n1_means = [summary["multiseed_5seed_N1_T20k"][k]["test_nll"]["mean"] for k in ("efp_N1_T20k", "ps_bip_N1_T20k", "ps_joint_N1_T20k", "mfld_N1_T20k")]
    n1_sds = [summary["multiseed_5seed_N1_T20k"][k]["test_nll"]["sd"] for k in ("efp_N1_T20k", "ps_bip_N1_T20k", "ps_joint_N1_T20k", "mfld_N1_T20k")]
    n16_means = [summary["multiseed_5seed_N16_T20k"][k]["test_nll"]["mean"] for k in ("efp_N16_T20k", "ps_bip_N16_T20k", "ps_joint_N16_T20k", "mfld_N16_T20k")]
    n16_sds = [summary["multiseed_5seed_N16_T20k"][k]["test_nll"]["sd"] for k in ("efp_N16_T20k", "ps_bip_N16_T20k", "ps_joint_N16_T20k", "mfld_N16_T20k")]

    ax.bar(x - w/2, n1_means, width=w, yerr=n1_sds, capsize=3, color=colors, alpha=0.95, edgecolor="black", linewidth=0.6, label="N = 1 (5 seeds)")
    ax.bar(x + w/2, n16_means, width=w, yerr=n16_sds, capsize=3, color=colors, alpha=0.45, hatch="//", edgecolor="black", linewidth=0.6, label="N = 16 (5 seeds)")
    ax.axhline(summary["multiseed_5seed_N16_T20k"]["bayes_D2_same"]["test_nll"]["mean"], color="#444444", ls="--", lw=1.1, label="Bayes-D2 (1.322)")
    ax.axhline(summary["multiseed_5seed_N16_T20k"]["bayes_D2_flex"]["test_nll"]["mean"], color="#2ca02c", ls=":", lw=1.2, label="Bayes-D2-Flex (1.211)")
    ax.set_xticks(x)
    ax.set_xticklabels(m_names)
    ax.set_ylim(1.15, 1.375)
    ax.set_ylabel("Held-Out Test NLL (lower is better)")
    ax.set_title("(a) 5-Seed Matched T=20k (λ = √(np))")
    ax.legend(fontsize=7.3, loc="upper center", ncol=2, frameon=True)
    for xi, v1, v16 in zip(x, n1_means, n16_means):
        ax.text(xi - w/2, v1 + 0.0045, f"{v1:.3f}", ha="center", va="bottom", fontsize=7.2, fontweight="bold")
        ax.text(xi + w/2, v16 + 0.0045, f"{v16:.3f}", ha="center", va="bottom", fontsize=7.2)

    # Panel B: Seed 0 N-scaling of D_L (lam = sqrt(np), T=20k for N=1,4,16; 600s for N=8)
    ax = axes[1]
    Ns = [1, 4, 8, 16]
    dl_efp = [
        summary["multiseed_5seed_N1_T20k"]["efp_N1_T20k"]["dl_vs_efp_n16"]["per_seed"][0],
        summary["seed0_N4_T20k_lam_sqrtnp"]["efp_N4_T20k"]["dl_vs_efp_n16"],
        1.04e-5,  # Seed 0 EFP N=8 vs EFP N=16
        6.074e-6,  # Seed 0 EFP N=16 (20k vs 40k)
    ]
    dl_psb = [
        summary["multiseed_5seed_N1_T20k"]["ps_bip_N1_T20k"]["dl_vs_efp_n16"]["per_seed"][0],
        summary["seed0_N4_T20k_lam_sqrtnp"]["ps_bip_N4_T20k"]["dl_vs_efp_n16"],
        8.44e-4,
        summary["multiseed_5seed_N16_T20k"]["ps_bip_N16_T20k"]["dl_vs_efp_n16"]["per_seed"][0],
    ]
    dl_psj = [
        summary["multiseed_5seed_N1_T20k"]["ps_joint_N1_T20k"]["dl_vs_efp_n16"]["per_seed"][0],
        summary["seed0_N4_T20k_lam_sqrtnp"]["ps_joint_N4_T20k"]["dl_vs_efp_n16"],
        1.27e-3,
        summary["multiseed_5seed_N16_T20k"]["ps_joint_N16_T20k"]["dl_vs_efp_n16"]["per_seed"][0],
    ]
    dl_mf = [
        summary["multiseed_5seed_N1_T20k"]["mfld_N1_T20k"]["dl_vs_efp_n16"]["per_seed"][0],
        summary["seed0_N4_T20k_lam_sqrtnp"]["mfld_N4_T20k"]["dl_vs_efp_n16"],
        8.42e-4,
        summary["multiseed_5seed_N16_T20k"]["mfld_N16_T20k"]["dl_vs_efp_n16"]["per_seed"][0],
    ]
    ax.loglog(Ns, dl_efp, "o-", color=colors[0], lw=2.0, ms=6, label="PrO-EFP (zero 1/N bias)")
    ax.loglog(Ns, dl_psb, "s-", color=colors[1], lw=1.8, ms=5.5, label="PS-MCMC-Bipartite")
    ax.loglog(Ns, dl_psj, "^-", color=colors[2], lw=1.8, ms=5.5, label="PS-MCMC-Joint")
    ax.loglog(Ns, dl_mf, "D--", color=colors[3], lw=1.8, ms=5.5, label="MFLD (h=0.10)")
    ax.set_xticks(Ns)
    ax.set_xticklabels([str(n) for n in Ns])
    ax.set_xlabel("Particle count N (log scale)")
    ax.set_ylabel(r"Dual Bregman Error $D_L(\bar z \Vert z_{\mathrm{ref}})$ ↓")
    ax.set_title("(b) Fixed-Point Error Scaling (Seed 0, λ = √(np))")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(fontsize=7.5, loc="lower left", frameon=True)

    # Panel C: 5-Seed Matched N=4 vs N=16 at lambda = n (T = 20k)
    ax = axes[2]
    l4 = summary["multiseed_5seed_lam1p0n_N4_T20k"]
    l16 = summary["multiseed_5seed_lam1p0n_N16_T20k"]
    c_names = ["PrO-EFP", "PS-Bip", "MFLD", "PS-Joint"]
    c_cols = [colors[0], colors[1], colors[3], colors[2]]
    xc = np.arange(len(c_names))
    l4_m = [l4[k]["test_nll"]["mean"] for k in ("efp_N4_T20k", "ps_bip_N4_T20k", "mfld_N4_T20k", "ps_joint_N4_T20k")]
    l4_sd = [l4[k]["test_nll"]["sd"] for k in ("efp_N4_T20k", "ps_bip_N4_T20k", "mfld_N4_T20k", "ps_joint_N4_T20k")]
    l16_m = [l16[k]["test_nll"]["mean"] for k in ("efp_N16_T20k", "ps_bip_N16_T20k", "mfld_N16_T20k", "ps_joint_N16_T20k")]
    l16_sd = [l16[k]["test_nll"]["sd"] for k in ("efp_N16_T20k", "ps_bip_N16_T20k", "mfld_N16_T20k", "ps_joint_N16_T20k")]

    ax.bar(xc - w/2, l4_m, width=w, yerr=l4_sd, capsize=3, color=c_cols, alpha=0.95, edgecolor="black", linewidth=0.6, label="N = 4 (5 seeds)")
    ax.bar(xc + w/2, l16_m, width=w, yerr=l16_sd, capsize=3, color=c_cols, alpha=0.45, hatch="//", edgecolor="black", linewidth=0.6, label="N = 16 (5 seeds)")
    ax.axhline(summary["multiseed_5seed_N16_T20k"]["bayes_D2_flex"]["test_nll"]["mean"], color="#2ca02c", ls=":", lw=1.2, label="Bayes-D2-Flex (1.211)")
    ax.axhline(summary["multiseed_5seed_N16_T20k"]["bayes_D10_flex"]["test_nll"]["mean"], color="#a6761d", ls="--", lw=1.1, label="Bayes-D10-Flex (1.178)")
    ax.set_xticks(xc)
    ax.set_xticklabels(c_names)
    ax.set_ylim(1.150, 1.232)
    ax.set_ylabel("Held-Out Test NLL (lower is better)")
    ax.set_title("(c) 5-Seed Matched T=20k (λ = n)")
    ax.legend(fontsize=7.3, loc="upper center", ncol=2, frameon=True)
    for xi, v4, v16 in zip(xc, l4_m, l16_m):
        ax.text(xi - w/2, v4 + 0.0028, f"{v4:.3f}", ha="center", va="bottom", fontsize=7.1, fontweight="bold" if xi == 0 else "normal")
        ax.text(xi + w/2, v16 + 0.0028, f"{v16:.3f}", ha="center", va="bottom", fontsize=7.1, fontweight="bold" if xi == 0 else "normal")

    fig.tight_layout()
    fig_path = FIG / "fig6_multiseed_matched_and_lam1n.png"
    fig.savefig(fig_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {fig_path}")


if __name__ == "__main__":
    main()
