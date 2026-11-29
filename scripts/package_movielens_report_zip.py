#!/usr/bin/env python3
"""Build unified CSV summary and self-contained ZIP package of the MovieLens-1M Seed-0 study."""

from __future__ import annotations

import csv
import json
import re
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Tuple


REPO = Path("/home/dev/pro_efp")
RESULTS_ROOT = REPO / "results" / "movielens"
SEED0_ROOT = RESULTS_ROOT / "seed0"
CERT_ROOT = SEED0_ROOT / "cert"
FOLLOWUP_ROOT = SEED0_ROOT / "followup"
FIG_ROOT = REPO / "figures" / "movielens"
REPORT_SRC = REPO / "reports" / "movielens_1m_pro_efp_report.md"
FOLLOWUP_REPORT_SRC = REPO / "reports" / "movielens_1m_followup_report.md"
PSMCMC_NOTE_SRC = REPO / "reports" / "movielens_ps_mcmc_note.md"
OUT_ZIP = REPO / "reports" / "pro_efp_movielens_seed0_package.zip"
UNIFIED_CSV = RESULTS_ROOT / "movielens_seed0_summary.csv"
FOLLOWUP_CSV = RESULTS_ROOT / "movielens_followup_summary.csv"

METHOD_SPECS: List[Tuple[str, str, Path]] = [
    ("MAP", "baseline", SEED0_ROOT / "phase0_map.json"),
    ("Bayes-10", "baseline", SEED0_ROOT / "bayes10.json"),
    ("Bayes-20", "baseline", SEED0_ROOT / "bayes20.json"),
    ("Bayes-10-Flex", "baseline", SEED0_ROOT / "bayes10_flex.json"),
    ("Tempered-Bayes-10 (a=0.5)", "baseline", SEED0_ROOT / "tempered_bayes10_a0.5.json"),
    ("Block-EFP N=32 cloud (lam/n=1)", "pro_cloud", SEED0_ROOT / "block_efp_N32_T20k_lam1.json"),
    ("Block-EFP N=32 Q_zbar NRPT (lam/n=1)", "cert_nrpt", CERT_ROOT / "block_nrpt_block_efp_N32_T20k_lam1_z_bar.json"),
    ("Block-EFP N=32 Q_zbar PriorBG (lam/n=1)", "cert_prior_bg", CERT_ROOT / "prior_bg_block_efp_N32_T20k_lam1_z_bar.json"),
    ("MFLD N=32 cloud (lam/n=1)", "pro_cloud", SEED0_ROOT / "mfld_N32_T20k_lam1.json"),
    ("PS-MCMC-Block N=32 (lam/n=1)", "pro_cloud", SEED0_ROOT / "ps_mcmc_block_N32_T8k_lam1.json"),
    ("Block-EFP N=1 cloud (lam/n=1)", "pro_cloud", SEED0_ROOT / "block_efp_N1_T20k_lam1.json"),
    ("Block-EFP N=8 cloud (lam/n=1)", "pro_cloud", SEED0_ROOT / "block_efp_N8_T20k_lam1.json"),
    ("Block-EFP N=32 Bayes-init cloud (lam/n=1)", "pro_cloud", SEED0_ROOT / "block_efp_N32_T20k_lam1_bayesinit.json"),
    ("EFP-HMC-Only N=32 cloud (lam/n=1)", "pro_cloud", SEED0_ROOT / "efp_hmc_only_N32_T20k_lam1.json"),
    ("MFLD N=8 cloud (lam/n=1)", "pro_cloud", SEED0_ROOT / "mfld_N8_T20k_lam1.json"),
    ("MFLD N=64 cloud (lam/n=1)", "pro_cloud", SEED0_ROOT / "mfld_N64_T20k_lam1.json"),
    ("PS-MCMC-Joint N=8 (lam/n=1)", "pro_cloud", SEED0_ROOT / "ps_mcmc_joint_N8_T10k_lam1.json"),
    ("PS-MCMC-Joint N=32 (lam/n=1)", "pro_cloud", SEED0_ROOT / "ps_mcmc_joint_N32_T10k_lam1.json"),
    ("PS-MCMC-Block N=8 (lam/n=1)", "pro_cloud", SEED0_ROOT / "ps_mcmc_block_N8_T8k_lam1.json"),
    ("Block-EFP N=32 Q_zbar PriorBG K=128 (lam/n=1)", "cert_prior_bg", CERT_ROOT / "prior_bg_K128_block_efp_N32_T20k_lam1_z_bar.json"),
    ("Block-EFP N=32 Q_zbar BankBG K=32 (lam/n=1)", "cert_bank_bg", CERT_ROOT / "bank_bg_block_efp_N32_T20k_lam1_z_bar.json"),
    ("Block-EFP N=32 Q_zT PriorBG (lam/n=1)", "cert_prior_bg", CERT_ROOT / "prior_bg_block_efp_N32_T20k_lam1_z_final.json"),
    ("Block-EFP N=1 Q_zbar PriorBG (lam/n=1)", "cert_prior_bg", CERT_ROOT / "prior_bg_block_efp_N1_T20k_lam1_z_bar.json"),
    ("Block-EFP N=8 Q_zbar PriorBG (lam/n=1)", "cert_prior_bg", CERT_ROOT / "prior_bg_block_efp_N8_T20k_lam1_z_bar.json"),
    ("Block-EFP N=32 Bayes-init Q_zbar PriorBG (lam/n=1)", "cert_prior_bg", CERT_ROOT / "prior_bg_block_efp_N32_T20k_lam1_bayesinit_z_bar.json"),
    ("EFP-HMC-Only N=32 Q_zbar PriorBG (lam/n=1)", "cert_prior_bg", CERT_ROOT / "prior_bg_efp_hmc_only_N32_T20k_lam1_z_bar.json"),
    ("MFLD N=32 Q_zbar PriorBG (lam/n=1)", "cert_prior_bg", CERT_ROOT / "prior_bg_mfld_N32_T20k_lam1_z_bar.json"),
    ("MFLD N=64 Q_zbar PriorBG (lam/n=1)", "cert_prior_bg", CERT_ROOT / "prior_bg_mfld_N64_T20k_lam1_z_bar.json"),
    ("PS-MCMC-Block N=32 Q_zbar PriorBG (lam/n=1)", "cert_prior_bg", CERT_ROOT / "prior_bg_ps_mcmc_block_N32_T8k_lam1_z_bar.json"),
    ("NegCtrl Bayes-init K=8 Q_zbar (lam/n=1)", "cert_negctrl", CERT_ROOT / "negctrl_bayesinit_K8_block_efp_N32_T20k_lam1_z_bar.json"),
]

FIG_STEMS = [
    "fig1_reliability_and_calibration",
    "fig2_gap_vs_nll_scaling",
    "fig3_cf_anatomy_users_movies",
    "fig4_particle_splitting_case_studies",
    "fig5_frozen_qz_trace",
    "fig6_equal_budget_pareto_and_calibration",
    "fig7_n1_separation_and_microbench",
    "fig8_frozen_qz_certification_across_lambda",
]


def build_unified_csv() -> None:
    boot = json.loads((SEED0_ROOT / "all_pairs_bootstrap.json").read_text(encoding="utf-8"))

    rows: List[Dict[str, Any]] = []
    for name, group, jp in METHOD_SPECS:
        if not jp.exists():
            continue
        meta = json.loads(jp.read_text(encoding="utf-8"))
        ev = meta.get("test_eval") or meta.get("map_test_eval")
        if ev is None:
            raise KeyError(f"Missing test_eval/map_test_eval in {jp}")

        b_row = boot.get(name, {})
        b10 = b_row.get("Bayes-10", {})
        b20 = b_row.get("Bayes-20", {})

        rows.append(
            {
                "method": name,
                "group": group,
                "N": meta.get("N", meta.get("n_chains", "")),
                "T": meta.get("T", ""),
                "lam_over_n": meta.get("lam_over_n", ""),
                "wall_seconds": meta.get("wall_seconds", ""),
                "test_nll": ev["nll"],
                "delta_nll_vs_bayes10": b10.get("diff", ""),
                "se_vs_bayes10": b10.get("se", ""),
                "z_vs_bayes10": b10.get("z_score", ""),
                "delta_nll_vs_bayes20": b20.get("diff", ""),
                "se_vs_bayes20": b20.get("se", ""),
                "z_vs_bayes20": b20.get("z_score", ""),
                "rps": ev["rps"],
                "brier": ev["brier"],
                "acc": ev["acc"],
                "rmse": ev["rmse"],
                "ece_rpit": ev["pit_all"]["ece_rpit"],
                "cov50_all": ev["pit_all"]["cov50"],
                "cov80_all": ev["pit_all"]["cov80"],
                "nll_polarizing": ev["nll_polarizing"],
                "nll_consensus": ev["nll_consensus"],
                "cov80_polarizing": ev["pit_polarizing"]["cov80"],
                "cov80_consensus": ev["pit_consensus"]["cov80"],
                "top20_sr_pmax": ev["tail_pmax"]["top20"]["surprise_ratio"],
                "top20_sr_ge4": ev["tail_ge4"]["top20"]["surprise_ratio"],
                "n_gt_5_nats": ev["n_gt_5_nats"],
                "n_gt_8_nats": ev["n_gt_8_nats"],
                "n_gt_10_nats": ev["n_gt_10_nats"],
                "max_nll": ev["max_nll"],
                "snap_nll": meta.get("snap_nll", ""),
                "gap_plug": meta.get("gap_plug", ""),
                "gap_jk_se": meta.get("gap_jk_se", ""),
                "gap_split": meta.get("gap_split", ""),
                "gap_quad": meta.get("gap_quad", ""),
                "rhat_logq": meta.get("rhat_logq", ""),
                "max_rhat_probe32": meta.get("max_rhat_probe32", ""),
                "med_ess_probe32": meta.get("med_ess_probe32", ""),
            }
        )

    fieldnames = list(rows[0].keys())
    with open(UNIFIED_CSV, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)
    print(f"Wrote {len(rows)} rows to {UNIFIED_CSV}")


def build_zip() -> None:
    prefix = "pro_efp_movielens_seed0_package"
    report_txt = REPORT_SRC.read_text(encoding="utf-8")
    # Make markdown image links portable inside the extracted zip directory
    portable_report = report_txt.replace("../figures/movielens/", "figures/")
    portable_reports = [("movielens_1m_pro_efp_report.md", portable_report)]
    if FOLLOWUP_REPORT_SRC.exists():
        fu_txt = FOLLOWUP_REPORT_SRC.read_text(encoding="utf-8").replace("../figures/movielens/", "figures/")
        portable_reports.append(("movielens_1m_followup_report.md", fu_txt))
    if PSMCMC_NOTE_SRC.exists():
        portable_reports.append(("movielens_ps_mcmc_note.md", PSMCMC_NOTE_SRC.read_text(encoding="utf-8")))

    # Collect lightweight JSON/CSV artifacts (no large .npz arrays)
    result_files: List[Tuple[Path, str]] = [
        (UNIFIED_CSV, "results/movielens_seed0_summary.csv"),
        (RESULTS_ROOT / "multiseed_summary.json", "results/multiseed_summary.json"),
    ]
    if FOLLOWUP_CSV.exists():
        result_files.append((FOLLOWUP_CSV, "results/movielens_followup_summary.csv"))
    for p in sorted(SEED0_ROOT.glob("*.json")):
        result_files.append((p, f"results/seed0/{p.name}"))
    for p in sorted(CERT_ROOT.glob("*.json")):
        result_files.append((p, f"results/seed0/cert/{p.name}"))
    if FOLLOWUP_ROOT.exists():
        for p in sorted(FOLLOWUP_ROOT.glob("*.json")):
            result_files.append((p, f"results/seed0/followup/{p.name}"))

    OUT_ZIP.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(OUT_ZIP, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for fname, txt in portable_reports:
            zf.writestr(f"{prefix}/{fname}", txt)
        for stem in FIG_STEMS:
            for ext in ("png", "pdf"):
                src = FIG_ROOT / f"{stem}.{ext}"
                if src.exists():
                    zf.write(src, f"{prefix}/figures/{src.name}")
        for src, rel in result_files:
            assert src.exists(), f"Missing result file: {src}"
            zf.write(src, f"{prefix}/{rel}")

    # Verify zip integrity and portable markdown image links
    with zipfile.ZipFile(OUT_ZIP, "r") as zf:
        bad = zf.testzip()
        assert bad is None, f"Corrupt entry in zip: {bad}"
        names = set(zf.namelist())
        total_imgs = 0
        for _, txt in portable_reports:
            for rel_img in re.findall(r"!\[[^\]]*\]\(([^)]+)\)", txt):
                expected = f"{prefix}/{rel_img}"
                assert expected in names, f"Broken image link inside zip: {expected}"
                total_imgs += 1
        infos = zf.infolist()
        total_comp = OUT_ZIP.stat().st_size
        total_uncomp = sum(i.file_size for i in infos)
        print(
            f"Created & verified {OUT_ZIP} "
            f"({total_comp / 1e6:.2f} MB compressed, {total_uncomp / 1e6:.2f} MB uncompressed, "
            f"{len(infos)} files, {total_imgs} markdown image links verified)."
        )


if __name__ == "__main__":
    build_unified_csv()
    build_zip()
