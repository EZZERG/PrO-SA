"""Generate Markdown summary tables and diagnostic figures for the NN PrO-EFP experiments."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import matplotlib.pyplot as plt
import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = REPO_ROOT / "results" / "nn"
FIGURES_DIR = REPO_ROOT / "figures" / "nn"


def plot_tier_diagnostics(run: Dict[str, Any], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    diags = run["efp_summary"]["pass_diagnostics"]
    if not diags:
        return
    passes = [d["pass"] for d in diags]
    val_nll = [d["val_mixture_nll_eps"] for d in diags]
    residual = [d["online_residual_D_L"] for d in diags]
    jsd = [d["pairwise_jsd"] for d in diags]
    d_pred = [d["d_pred"] for d in diags]

    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    axes[0, 0].plot(passes, val_nll, marker="o", markersize=3)
    axes[0, 0].set_title("Validation Mixture NLL (eps model)")
    axes[0, 0].set_xlabel("Pass")
    axes[0, 0].grid(True, alpha=0.3)

    axes[0, 1].plot(passes, residual, marker="o", markersize=3, color="tab:orange")
    axes[0, 1].set_title("Online Residual $D_L(\\hat{\\mu}, z_t)$")
    axes[0, 1].set_xlabel("Pass")
    axes[0, 1].set_yscale("log")
    axes[0, 1].grid(True, alpha=0.3)

    axes[1, 0].plot(passes, jsd, marker="o", markersize=3, color="tab:green")
    axes[1, 0].set_title("Probe Pairwise JSD")
    axes[1, 0].set_xlabel("Pass")
    axes[1, 0].grid(True, alpha=0.3)

    axes[1, 1].plot(passes, d_pred, marker="o", markersize=3, color="tab:red")
    axes[1, 1].set_title("Predictive Movement $D_{\\mathrm{pred}}$")
    axes[1, 1].set_xlabel("Pass")
    axes[1, 1].grid(True, alpha=0.3)

    fig.suptitle(f"PrO-EFP Diagnostics: {run['run_id']}")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_reliability_diagram(run: Dict[str, Any], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tm = run.get("test_metrics", {})
    if not tm:
        return
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot([0, 1], [0, 1], "k--", alpha=0.5, label="Perfect Calibration")
    for pred_name, pdata in tm.items():
        rel = pdata["raw_model"].get("reliability", {})
        confs = np.asarray(rel.get("bin_confs", []), dtype=np.float64)
        accs = np.asarray(rel.get("bin_accs", []), dtype=np.float64)
        counts = np.asarray(rel.get("bin_counts", []), dtype=np.int64)
        mask = counts > 0
        if np.any(mask):
            ece = pdata["raw_model"]["ece"]
            ax.plot(confs[mask], accs[mask], marker="o", markersize=4, label=f"{pred_name} (ECE={ece:.4f})")
    ax.set_xlabel("Confidence")
    ax.set_ylabel("Accuracy")
    ax.set_title(f"Reliability Diagram (Raw Model): {run['run_id']}")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def generate_markdown_report(runs: List[Dict[str, Any]], out_md: Path) -> None:
    lines: List[str] = []
    lines.append("# Neural-Network PrO-EFP Experiment Summary (`seed = 11`, $N = 8$)\n")

    step1_path = RESULTS_DIR / "step1_memory_profile.json"
    if step1_path.exists():
        with open(step1_path, "r", encoding="utf-8") as f:
            s1 = json.load(f)
        lines.append("## 1. Step 1 — GPU Smoke & Memory Profile ($N=8$)\n")
        lines.append(f"- **Device**: `{s1.get('device', 'GPU')}`")
        lines.append(f"- **Particle Count**: $N = {s1.get('n_particles', 8)}$\n")
        lines.append("| Tier / Architecture | Parameter Count $k$ | Control Variates | Outer Step Time (s) | Status |")
        lines.append("|---|---:|:---:|---:|:---:|")
        for tname, tinfo in s1.get("tiers", {}).items():
            lines.append(
                f"| `{tname}` | {tinfo['dim']:,} | {tinfo['use_control_variates']} | "
                f"{tinfo['outer_step_sec']:.2f}s | {tinfo['status']} |"
            )
        lines.append("")

    lines.append("## 2. Self-Consistency Certificates at Frozen $z_T$ (§6.3)\n")
    lines.append(
        "| Run ID | Architecture | $\\epsilon$ | $\\tau$ | Plug-in Gap $\\hat{G}$ (SE) | "
        "Split-Half Product Gap $\\hat{G}_{\\mathrm{prod}}$ (SE) | Late-Window $\\hat{G}$ | Panel A/B Probe JSD |"
    )
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|")
    for r in runs:
        c = r["certificate_B"]
        tau_val = r.get("tau", 1.0)
        lines.append(
            f"| `{r['run_id']}` | `{r['architecture']}` | {r['eps']:.3f} | {tau_val:.2g} | "
            f"{c['plugin_gap']:.6f} ({c['plugin_gap_se']:.6f}) | "
            f"{c['split_half_product_gap']:.6f} ({c['split_half_product_gap_se']:.6f}) | "
            f"{c['late_window_plugin_gap']:.6f} | {c['panel_probe_jsd']:.6f} |"
        )
    lines.append("")

    lines.append("## 3. Test-Split Predictive Performance (§6.1)\n")
    for r in runs:
        tau_val = r.get("tau", 1.0)
        lines.append(
            f"### `{r['run_id']}` (`{r['architecture']}`, $k={r['num_parameters']:,}$, "
            f"$\\epsilon={r['eps']:.3f}$, $\\tau={tau_val:.2g}$)\n"
        )
        lines.append(
            "| Predictor | Members | NLL ($\\epsilon$) | NLL (raw) | Accuracy (%) | Brier ($\\epsilon$) | Brier (raw) | ECE ($\\epsilon$) | ECE (raw) |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for pname, pmetrics in r["test_metrics"].items():
            eps_m = pmetrics["eps_model"]
            raw_m = pmetrics["raw_model"]
            n_mem = "40 (5x8)" if "5N" in pname else "8"
            lines.append(
                f"| `{pname}` | {n_mem} | {eps_m['mixture_nll']:.4f} | {raw_m['mixture_nll']:.4f} | "
                f"{eps_m['accuracy']*100:.2f}% | {eps_m['brier']:.4f} | {raw_m['brier']:.4f} | "
                f"{eps_m['ece']:.4f} | {raw_m['ece']:.4f} |"
            )
        lines.append("")

    cifar_runs = [r for r in runs if r.get("ood_metrics") and r.get("cifar10c_metrics")]
    if cifar_runs:
        lines.append("## 4. CIFAR-10 OOD Detection & Corruption Robustness (§6.1)\n")
        for r in cifar_runs:
            lines.append(f"### `{r['run_id']}` — OOD AUROC & CIFAR-10-C Summary\n")
            lines.append(
                "| Predictor | SVHN AUROC ($H[\\bar{p}]$) | SVHN AUROC ($\\mathrm{MI}$) | "
                "CIFAR-100 AUROC ($H[\\bar{p}]$) | CIFAR-100 AUROC ($\\mathrm{MI}$) | "
                "CIFAR-10-C Mean NLL (raw) | CIFAR-10-C Mean Acc (%) | CIFAR-10-C Mean ECE (raw) |"
            )
            lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
            for pname in r["test_metrics"].keys():
                ood_p = r["ood_metrics"].get(pname, {}).get("raw_model", {})
                c10c_raw = r["cifar10c_metrics"].get(pname, {}).get("raw_model", {})
                svhn_h = ood_p.get("svhn_entropy_auroc", float("nan"))
                svhn_mi = ood_p.get("svhn_mi_auroc")
                c100_h = ood_p.get("cifar100_entropy_auroc", float("nan"))
                c100_mi = ood_p.get("cifar100_mi_auroc")
                svhn_mi_str = f"{svhn_mi:.4f}" if svhn_mi is not None else "—"
                c100_mi_str = f"{c100_mi:.4f}" if c100_mi is not None else "—"
                sev_nlls = [c10c_raw[f"severity_{s}"]["mean_nll"] for s in range(1, 6) if f"severity_{s}" in c10c_raw]
                sev_accs = [c10c_raw[f"severity_{s}"]["mean_accuracy"] for s in range(1, 6) if f"severity_{s}" in c10c_raw]
                sev_eces = [c10c_raw[f"severity_{s}"]["mean_ece"] for s in range(1, 6) if f"severity_{s}" in c10c_raw]
                mean_c10c_nll = float(np.mean(sev_nlls)) if sev_nlls else float("nan")
                mean_c10c_acc = float(np.mean(sev_accs)) if sev_accs else float("nan")
                mean_c10c_ece = float(np.mean(sev_eces)) if sev_eces else float("nan")
                lines.append(
                    f"| `{pname}` | {svhn_h:.4f} | {svhn_mi_str} | {c100_h:.4f} | {c100_mi_str} | "
                    f"{mean_c10c_nll:.4f} | "
                    f"{mean_c10c_acc*100:.2f}% | "
                    f"{mean_c10c_ece:.4f} |"
                )
            lines.append("")

    lines.append("## 5. Kernel Calibration, Compute Accounting & Diagnostics (§4.5, §6.2, §6.4)\n")
    lines.append(
        "| Run ID | $\\hat{\\nu}_{\\max}$ | $\\beta_0$ | Selected $\\eta$ | Precond $D$ | "
        "End-Pass $\\hat{\\rho}_{\\mathrm{med}}$ | End-Pass $\\hat{\\rho}_{\\max}$ | "
        "Grad Passes/Particle | Final-5 Val NLL Drift | Alarms |"
    )
    lines.append("|---|---:|---:|---:|:---:|---:|---:|---:|---:|---:|")
    for r in runs:
        es = r["efp_summary"]
        diags = es.get("pass_diagnostics", [])
        last_d = diags[-1] if diags else {}
        comp = es.get("compute_accounting", {})
        drift = es.get("final_phase_drift", {})
        lines.append(
            f"| `{r['run_id']}` | {es['nu_max_hat']:.3f} | {es['beta0']:.4f} | "
            f"{es['selected_eta']:.4g} | `{es['selected_precond_type']}` | "
            f"{last_d.get('rho_median', 0.0):.2e} | {last_d.get('rho_max_layer', 0.0):.3f} | "
            f"{comp.get('total_gradient_pass_equivalents_per_particle', 0.0):.1f} | "
            f"{drift.get('retained_val_nll_drift', 0.0):+.4f} | {len(es.get('alarm_events', []))} |"
        )
    lines.append("")

    out_md.parent.mkdir(parents=True, exist_ok=True)
    cold_path = RESULTS_DIR / "tier0_seed11_cold_start_tau0.1.json"
    if cold_path.exists():
        with open(cold_path, "r", encoding="utf-8") as f:
            cs = json.load(f)
        de_sp = cs["cold_de_test_specialization"]
        efp_sp = cs["cold_efp_test_specialization"]
        cert_cs = cs["cold_efp_certificate"]
        lines.append("## 6. Cold-Start PrO-EFP vs. Cold-Start Deep Ensemble (`tier0`, `seed = 11`, $\\tau = 0.1$)\n")
        lines.append(
            f"- **Cold-Start Certificate at $z_T$**: Plug-in Gap $\\hat{{G}} = {cert_cs['plugin_gap']:.6f}$ "
            f"(SE ${cert_cs['plugin_gap_se']:.6f}$), Panel A/B Probe JSD $= {cert_cs['panel_probe_jsd']:.4f}$\n"
        )
        lines.append(
            "| Metric | Cold-Start Deep Ensemble (`40 ep`) | Cold-Start PrO-EFP (`30+10 passes`) |"
        )
        lines.append("|---|---:|---:|")
        lines.append(f"| Mixture Test Accuracy (%) | {de_sp['mixture_acc']*100:.2f}% | {efp_sp['mixture_acc']*100:.2f}% (`5N`: {cs['cold_efp_5n_test_metrics']['raw_model']['accuracy']*100:.2f}%) |")
        lines.append(f"| Mean Individual Member Accuracy (%) | {de_sp['mean_member_acc']*100:.2f}% | {efp_sp['mean_member_acc']*100:.2f}% |")
        lines.append(f"| **Ensemble Accuracy Gain (Mix - Member)** | **+{de_sp['ensemble_acc_gain']*100:.2f}%** | **+{efp_sp['ensemble_acc_gain']*100:.2f}%** |")
        lines.append(f"| Mixture Test NLL (raw) | {de_sp['mixture_nll_raw']:.4f} | {efp_sp['mixture_nll_raw']:.4f} |")
        lines.append(f"| Mean Individual Member NLL (raw) | {de_sp['mean_member_nll_raw']:.4f} | {efp_sp['mean_member_nll_raw']:.4f} |")
        lines.append(f"| **Ensemble NLL Gain (Member - Mix, raw)** | **+{de_sp['ensemble_nll_gain_raw']:.4f}** | **+{efp_sp['ensemble_nll_gain_raw']:.4f}** |")
        lines.append(f"| Pairwise JSD (Functional Diversity) | {de_sp['pairwise_jsd']:.4f} | **{efp_sp['pairwise_jsd']:.4f}** |")
        lines.append(f"| Effective Covering Particles $N_{{\\mathrm{{eff}}}}$ (All / Hard 15%) | {de_sp['mean_effective_particles']:.2f} / {de_sp['hard15_effective_particles']:.2f} | **{efp_sp['mean_effective_particles']:.2f} / {efp_sp['hard15_effective_particles']:.2f}** |")
        lines.append(f"| Hard-15% Max Particle Responsibility | {de_sp['hard15_max_responsibility']:.3f} | **{efp_sp['hard15_max_responsibility']:.3f}** |")
        lines.append(f"| Best-Member True-Label Prob $\\mathbb{{E}}[\\max_j \\varphi_i(\\theta^{{(j)}})]$ | {de_sp['max_member_coverage_prob']:.4f} | **{efp_sp['max_member_coverage_prob']:.4f}** |")
        lines.append(f"| **Oracle Top-1 Coverage (% test examples covered by $\\ge 1$ particle)** | {de_sp['oracle_top1_coverage']*100:.2f}% | **{efp_sp['oracle_top1_coverage']*100:.2f}%** |")
        lines.append("")

    out_md.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    all_runs = []
    for p in sorted(RESULTS_DIR.glob("tier*_seed*_eps*.json")):
        with open(p, "r", encoding="utf-8") as f:
            r = json.load(f)
        all_runs.append(r)
        plot_tier_diagnostics(r, FIGURES_DIR / f"{r['run_id']}_diagnostics.png")
        plot_reliability_diagram(r, FIGURES_DIR / f"{r['run_id']}_reliability.png")
    if all_runs:
        generate_markdown_report(all_runs, RESULTS_DIR / "experiment_summary.md")
        print(f"Generated report at {RESULTS_DIR / 'experiment_summary.md'} and {len(all_runs)*2} plots in {FIGURES_DIR}")
