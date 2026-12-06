#!/usr/bin/env python3
"""Build unified CSV summary and self-contained ZIP package of the roll-call study."""

from __future__ import annotations

import csv
import json
import zipfile
from pathlib import Path
from typing import Any, Dict, List


REPO = Path("/home/dev/pro_efp")
RESULTS_ROOT = REPO / "results" / "rollcall"
FIG_ROOT = REPO / "figures" / "rollcall"
REPORT_SRC = REPO / "reports" / "rollcall_complete_report.md"
OUT_ZIP = REPO / "reports" / "pro_efp_rollcall_full_package.zip"
UNIFIED_CSV = RESULTS_ROOT / "rollcall_unified_summary.csv"


def build_unified_csv() -> None:
    rows: List[Dict[str, Any]] = []

    def add_row(**kw):
        rows.append(kw)

    for chamber, efp_sub, p3a_sub in [
        ("senate", "phase2_efp_shootout", None),
        ("house", "phase3_house_efp", "phase3_house_nrpt_cert"),
    ]:
        root = RESULTS_ROOT / f"{chamber}_bpv1p0"
        s = json.loads((root / "summary.json").read_text(encoding="utf-8"))
        trows = {r["method"]: r for r in s["table_rows"]}

        # Baselines
        for m_name in ["IDEAL-1D", "IDEAL-2D", "DW-NOMINATE*"]:
            r = trows[m_name]
            add_row(
                chamber=chamber, bpv=1.0, group="baseline", method=m_name, N="", T="",
                pred_type="bayes_or_ref", wall_s=r.get("wall_seconds", ""),
                nll=r["nll"], brier=r["brier"], ece=r["ece"], acc=r["test_acc"],
                snap_nll="", nrpt_gap="", nrpt_split_gap="", nrpt_qz_nll="", nrpt_qz_ece="",
                nrpt_rhat_lq="", nrpt_max_rhat="", nrpt_ess="",
            )

        # MFLD N=8 & N=64 and Old Alg 1
        p1b_sen = (
            json.loads((root / "phase1b_stabilized_qz" / "phase1b_summary.json").read_text(encoding="utf-8"))["targets"]
            if chamber == "senate"
            else None
        )
        p3a_h = (
            json.loads((root / p3a_sub / "house_nrpt_summary.json").read_text(encoding="utf-8"))["targets"]
            if p3a_sub
            else None
        )

        for slug, m_name, n_val in [("mfld_N8", "MFLD (N=8)", 8), ("mfld_N64", "MFLD (N=64)", 64)]:
            r = trows[m_name]
            nr = p1b_sen[slug]["nrpt_v2_warm"] if (p1b_sen and slug in p1b_sen) else (p3a_h[slug] if (p3a_h and slug in p3a_h) else None)
            add_row(
                chamber=chamber, bpv=1.0, group="mfld", method=m_name, N=n_val, T=20000,
                pred_type="cloud_2nd_half", wall_s=r.get("wall_seconds", ""),
                nll=r["nll"], brier=r["brier"], ece=r["ece"], acc=r["test_acc"],
                snap_nll="",
                nrpt_gap=nr["gap_plugin"] if nr else "",
                nrpt_split_gap=nr["gap_split_prod"] if nr else "",
                nrpt_qz_nll=nr["nll"] if nr else "",
                nrpt_qz_ece=nr["ece"] if nr else "",
                nrpt_rhat_lq=nr["rhat_logq"] if nr else "",
                nrpt_max_rhat=nr["max_rhat_inv"] if nr else "",
                nrpt_ess=nr["med_ess_inv"] if nr else "",
            )

        bt = s["alg1_diag"]["bank_tail_diag"]
        nr_a1 = p1b_sen["alg1_N8"]["nrpt_v2_warm"] if p1b_sen else p3a_h["alg1_N8"]
        add_row(
            chamber=chamber, bpv=1.0, group="efp_old", method="Old Alg 1 (N=8, narrow M)", N=8, T=20000,
            pred_type="cloud_last_third", wall_s=s["alg1_diag"]["wall_seconds"],
            nll=bt["nll"], brier=bt["brier"], ece=bt["ece"], acc=bt["test_acc"],
            snap_nll="",
            nrpt_gap=nr_a1["gap_plugin"], nrpt_split_gap=nr_a1["gap_split_prod"],
            nrpt_qz_nll=nr_a1["nll"], nrpt_qz_ece=nr_a1["ece"],
            nrpt_rhat_lq=nr_a1["rhat_logq"], nrpt_max_rhat=nr_a1["max_rhat_inv"], nrpt_ess=nr_a1["med_ess_inv"],
        )

        # Phase 2 / 3B EFP runs
        p2 = json.loads((root / efp_sub / "phase2_summary.json").read_text(encoding="utf-8"))["runs"]
        for slug, ent in p2.items():
            em = ent["efp_meta"]
            cl = ent["cloud_last_third"]
            sn = ent["cloud_final_snapshot"]
            nr = ent.get("cert_nrpt")
            add_row(
                chamber=chamber, bpv=1.0, group="efp_new", method=slug, N=em["N"], T=em["T"],
                pred_type="cloud_last_third", wall_s=em["wall_seconds"],
                nll=cl["nll"], brier=cl["brier"], ece=cl["ece"], acc=cl["test_acc"],
                snap_nll=sn["nll"],
                nrpt_gap=nr["gap_plugin"] if nr else "",
                nrpt_split_gap=nr["gap_split_prod"] if nr else "",
                nrpt_qz_nll=nr["nll"] if nr else "",
                nrpt_qz_ece=nr["ece"] if nr else "",
                nrpt_rhat_lq=nr["rhat_logq"] if nr else "",
                nrpt_max_rhat=nr["max_rhat_inv"] if nr else "",
                nrpt_ess=nr["med_ess_inv"] if nr else "",
            )

        # N=1 Ablation
        n1_p = root / "n1_ablation" / "n1_summary.json"
        if n1_p.exists():
            n1 = json.loads(n1_p.read_text(encoding="utf-8"))["methods"]
            for slug, ent in n1.items():
                nr = ent.get("nrpt_Qz")
                if "cloud_last_third" in ent:
                    cl = ent["cloud_last_third"]
                    sn_nll = ent["cloud_final_snapshot"]["nll"]
                    wall_s = ent["efp_meta"]["wall_seconds"]
                    t_val = ent["efp_meta"]["T"]
                    ptype = "cloud_last_third"
                elif "cloud_second_half" in ent:
                    cl = ent["cloud_second_half"]
                    sn_nll = ""
                    wall_s = ent["mfld_meta"]["wall_seconds"]
                    t_val = ent["mfld_meta"]["T"]
                    ptype = "cloud_2nd_half"
                else:
                    # z_T frozen entry
                    add_row(
                        chamber=chamber, bpv=1.0, group="n1_ablation_zT", method=slug, N=1, T=100000,
                        pred_type="frozen_Qz_last_iter", wall_s="",
                        nll="", brier="", ece="", acc="", snap_nll="",
                        nrpt_gap=nr["gap_plugin"] if nr else "",
                        nrpt_split_gap=nr["gap_split_prod"] if nr else "",
                        nrpt_qz_nll=nr["nll"] if nr else "",
                        nrpt_qz_ece=nr["ece"] if nr else "",
                        nrpt_rhat_lq=nr["rhat_logq"] if nr else "",
                        nrpt_max_rhat=nr["max_rhat_inv"] if nr else "",
                        nrpt_ess=nr["med_ess_inv"] if nr else "",
                    )
                    continue
                add_row(
                    chamber=chamber, bpv=1.0, group="n1_ablation", method=slug, N=1, T=t_val,
                    pred_type=ptype, wall_s=wall_s,
                    nll=cl["nll"], brier=cl["brier"], ece=cl["ece"], acc=cl["test_acc"],
                    snap_nll=sn_nll,
                    nrpt_gap=nr["gap_plugin"] if nr else "",
                    nrpt_split_gap=nr["gap_split_prod"] if nr else "",
                    nrpt_qz_nll=nr["nll"] if nr else "",
                    nrpt_qz_ece=nr["ece"] if nr else "",
                    nrpt_rhat_lq=nr["rhat_logq"] if nr else "",
                    nrpt_max_rhat=nr["max_rhat_inv"] if nr else "",
                    nrpt_ess=nr["med_ess_inv"] if nr else "",
                )

        # Block-EFP Push (Exact Block-Gibbs + HMC)
        bp_dir = root / "block_efp_push"
        if bp_dir.exists():
            for sp in sorted(bp_dir.glob("*_full_summary.json")):
                bs = json.loads(sp.read_text(encoding="utf-8"))
                em = bs["efp_meta"]
                cl = bs["cloud_last_third"]
                sn = bs["cloud_final_snapshot"]
                fz = bs.get("frozen_Qz", {})
                # Pick primary certified frozen entry if available
                nr = None
                if "z_bar" in fz:
                    for ck in ("block_nrpt", "block_gibbs_priorK32", "block_nrpt_tau0p02_R120", "block_gibbs"):
                        if ck in fz["z_bar"]:
                            nr = fz["z_bar"][ck]
                            break
                add_row(
                    chamber=chamber, bpv=1.0, group="block_efp", method=bs["slug"], N=em["N"], T=em["T"],
                    pred_type="cloud_last_third", wall_s=em["wall_seconds"],
                    nll=cl["nll"], brier=cl["brier"], ece=cl["ece"], acc=cl["test_acc"],
                    snap_nll=sn["nll"],
                    nrpt_gap=nr["gap_plugin"] if nr else "",
                    nrpt_split_gap=nr["gap_split_prod"] if nr else "",
                    nrpt_qz_nll=nr["nll"] if nr else "",
                    nrpt_qz_ece=nr["ece"] if nr else "",
                    nrpt_rhat_lq=nr["rhat_logq"] if nr else "",
                    nrpt_max_rhat=nr["max_rhat_inv"] if nr else "",
                    nrpt_ess=nr["med_ess_inv"] if nr else "",
                )

        # PS-MCMC Comparison (Joint & Block variants)
        ps_dir = root / "ps_mcmc_comparison"
        if ps_dir.exists():
            for sp in sorted(ps_dir.glob("*_full_summary.json")):
                ps = json.loads(sp.read_text(encoding="utf-8"))
                pm = ps["ps_meta"]
                cl = ps["cloud_last_third"]
                sn = ps["cloud_final_snapshot"]
                fz = ps.get("frozen_Qz", {})
                nr = fz.get("z_bar", {}).get("block_nrpt")
                grp = "ps_mcmc_joint" if "joint" in ps["slug"] else "ps_mcmc_block"
                add_row(
                    chamber=chamber, bpv=1.0, group=grp, method=ps["slug"], N=pm["N"], T=pm["T"],
                    pred_type="cloud_last_third", wall_s=pm["wall_seconds"],
                    nll=cl["nll"], brier=cl["brier"], ece=cl["ece"], acc=cl["test_acc"],
                    snap_nll=sn["nll"],
                    nrpt_gap=nr["gap_plugin"] if nr else "",
                    nrpt_split_gap=nr["gap_split_prod"] if nr else "",
                    nrpt_qz_nll=nr["nll"] if nr else "",
                    nrpt_qz_ece=nr["ece"] if nr else "",
                    nrpt_rhat_lq=nr["rhat_logq"] if nr else "",
                    nrpt_max_rhat=nr["max_rhat_inv"] if nr else "",
                    nrpt_ess=nr["med_ess_inv"] if nr else "",
                )

        # Universal NRPT-GHMC (PT-EFP-GHMC) and plain EFP-GHMC runs
        pt_dir = root / "pt_efp_ghmc"
        if pt_dir.exists():
            for sp in sorted(pt_dir.glob("*_full_summary.json")):
                pt = json.loads(sp.read_text(encoding="utf-8"))
                pm = pt["pt_meta"]
                cl = pt["cloud_last_third"]
                sn = pt["cloud_final_snapshot"]
                fz = pt.get("frozen_Qz", {})
                nr = fz.get("z_bar", {}).get("block_nrpt")
                grp = pm.get("variant", "pt_efp_ghmc")
                add_row(
                    chamber=chamber, bpv=1.0, group=grp, method=pt["slug"], N=pm["N"], T=pm["T"],
                    pred_type="cloud_last_third", wall_s=pm["wall_seconds"],
                    nll=cl["nll"], brier=cl["brier"], ece=cl["ece"], acc=cl["test_acc"],
                    snap_nll=sn["nll"],
                    nrpt_gap=nr["gap_plugin"] if nr else "",
                    nrpt_split_gap=nr["gap_split_prod"] if nr else "",
                    nrpt_qz_nll=nr["nll"] if nr else "",
                    nrpt_qz_ece=nr["ece"] if nr else "",
                    nrpt_rhat_lq=nr["rhat_logq"] if nr else "",
                    nrpt_max_rhat=nr["max_rhat_inv"] if nr else "",
                    nrpt_ess=nr["med_ess_inv"] if nr else "",
                )
        if chamber == "house":
            ctrl_p = bp_dir / "house_prior_bg_comparison" / "house_prior_bg_summary.json"
            if ctrl_p.exists():
                ctrl = json.loads(ctrl_p.read_text(encoding="utf-8"))
                for cname, cent in ctrl.items():
                    add_row(
                        chamber="house", bpv=1.0, group="house_prior_bg_control", method=cname,
                        N=cent.get("n_chains", ""), T="", pred_type="frozen_Qz_prior_bg",
                        wall_s=cent.get("wall_seconds", ""),
                        nll="", brier="", ece="", acc="", snap_nll="",
                        nrpt_gap=cent["gap_plugin"], nrpt_split_gap=cent["gap_split_prod"],
                        nrpt_qz_nll=cent["nll"], nrpt_qz_ece=cent["ece"],
                        nrpt_rhat_lq=cent["rhat_logq"], nrpt_max_rhat=cent["max_rhat_inv"],
                        nrpt_ess=cent["med_ess_inv"],
                    )

    fieldnames = list(rows[0].keys())
    with open(UNIFIED_CSV, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)
    print(f"Wrote {len(rows)} rows to {UNIFIED_CSV}")


def build_zip() -> None:
    prefix = "pro_efp_rollcall_package"
    report_txt = REPORT_SRC.read_text(encoding="utf-8")
    # Make image paths portable inside the zip archive (figures/<name>)
    portable_report = report_txt.replace("../figures/rollcall/", "figures/")

    fig_stems = [
        "paper_senate_pt_efp_ghmc_n1_n64",
        "paper_senate_ps_mcmc_vs_efp",
        "paper_block_efp_qz_breakthrough",
        "paper_senate_prediction_anatomy",
        "paper_house_prediction_anatomy",
        "paper_matched_N_comparison",
        "phase1_senate_qz_shootout",
        "phase2_senate_efp_shootout",
        "phase3_house_updated_reliability",
        "senate_prediction_anatomy",
        "house_prediction_anatomy",
        "house_reliability_curves_comparison",
        "senate_lambda_and_nrpt_summary",
    ]

    result_files = [
        (UNIFIED_CSV, "results/rollcall_unified_summary.csv"),
        (RESULTS_ROOT / "last_iterate_qz_comparison.json", "results/last_iterate_qz_comparison.json"),
        # Senate bpv=1.0
        (RESULTS_ROOT / "senate_bpv1p0/summary.json", "results/senate_bpv1p0/summary.json"),
        (RESULTS_ROOT / "senate_bpv1p0/phase1b_stabilized_qz/phase1b_summary.json", "results/senate_bpv1p0/phase1b_summary.json"),
        (RESULTS_ROOT / "senate_bpv1p0/phase2_efp_shootout/phase2_summary.json", "results/senate_bpv1p0/phase2_efp_summary.json"),
        (RESULTS_ROOT / "senate_bpv1p0/n1_ablation/n1_summary.json", "results/senate_bpv1p0/n1_summary.json"),
        (RESULTS_ROOT / "senate_bpv1p0/block_qz_validation/validation_summary.json", "results/senate_bpv1p0/block_qz_validation_summary.json"),
        # House bpv=1.0
        (RESULTS_ROOT / "house_bpv1p0/summary.json", "results/house_bpv1p0/summary.json"),
        (RESULTS_ROOT / "house_bpv1p0/results_table_full.csv", "results/house_bpv1p0/results_table_full.csv"),
        (RESULTS_ROOT / "house_bpv1p0/results_table_full.md", "results/house_bpv1p0/results_table_full.md"),
        (RESULTS_ROOT / "house_bpv1p0/phase3_house_nrpt_cert/house_nrpt_summary.json", "results/house_bpv1p0/phase3a_nrpt_summary.json"),
        (RESULTS_ROOT / "house_bpv1p0/phase3_house_efp/phase2_summary.json", "results/house_bpv1p0/phase3b_efp_summary.json"),
        (RESULTS_ROOT / "house_bpv1p0/n1_ablation/n1_summary.json", "results/house_bpv1p0/n1_summary.json"),
        (RESULTS_ROOT / "house_bpv1p0/block_efp_push/block_efp_N8_T20k_blk4_L4_full_summary.json", "results/house_bpv1p0/block_efp_N8_T20k_summary.json"),
        (RESULTS_ROOT / "house_bpv1p0/block_efp_push/block_efp_N8_T200k_blk4_L4_full_summary.json", "results/house_bpv1p0/block_efp_N8_T200k_summary.json"),
        (RESULTS_ROOT / "house_bpv1p0/block_efp_push/house_prior_bg_comparison/house_prior_bg_summary.json", "results/house_bpv1p0/house_prior_bg_controls_summary.json"),
        # Earlier baselines (bpv=0.04 & lambda ablation)
        (RESULTS_ROOT / "senate_bpv0p04/summary.json", "results/earlier_baselines/senate_bpv0p04_summary.json"),
        (RESULTS_ROOT / "house_bpv0p04/summary.json", "results/earlier_baselines/house_bpv0p04_summary.json"),
        (RESULTS_ROOT / "house_bpv0p04/results_table_full.csv", "results/earlier_baselines/house_bpv0p04_table.csv"),
        (RESULTS_ROOT / "senate_bpv0p04_lam_sqrtn/summary.json", "results/earlier_baselines/senate_lam_sqrtn_summary.json"),
        (RESULTS_ROOT / "senate_bpv0p04_lam_sqrtnd/summary.json", "results/earlier_baselines/senate_lam_sqrtnd_summary.json"),
        (RESULTS_ROOT / "senate_bpv1p0_lam_0p4/summary.json", "results/earlier_baselines/senate_lam_0p4_summary.json"),
    ]
    # Include all Senate Block-EFP Push, PS-MCMC comparison, and PT-EFP-GHMC full summaries
    for p in sorted((RESULTS_ROOT / "senate_bpv1p0/block_efp_push").glob("*_full_summary.json")):
        result_files.append((p, f"results/senate_bpv1p0/block_efp_push/{p.name}"))
    for p in sorted((RESULTS_ROOT / "senate_bpv1p0/ps_mcmc_comparison").glob("*_full_summary.json")):
        result_files.append((p, f"results/senate_bpv1p0/ps_mcmc_comparison/{p.name}"))
    for p in sorted((RESULTS_ROOT / "senate_bpv1p0/pt_efp_ghmc").glob("*_full_summary.json")):
        result_files.append((p, f"results/senate_bpv1p0/pt_efp_ghmc/{p.name}"))
    # Also include all individual Phase 1A Senate Qz shootout JSONs
    p1a_dir = RESULTS_ROOT / "senate_bpv1p0/phase1_qz_shootout/alg1_N8"
    for p in sorted(p1a_dir.glob("*.json")):
        result_files.append((p, f"results/senate_bpv1p0/phase1a_qz_shootout/{p.name}"))

    OUT_ZIP.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(OUT_ZIP, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        zf.writestr(f"{prefix}/rollcall_complete_report.md", portable_report)
        for extra_md in ("rollcall_calibration_methodology.md", "rollcall_tuning_and_weight_schedule.md"):
            extra_p = REPO / "reports" / extra_md
            if extra_p.exists():
                zf.write(extra_p, f"{prefix}/{extra_md}")
        for stem in fig_stems:
            for ext in ("png", "pdf"):
                src = FIG_ROOT / f"{stem}.{ext}"
                assert src.exists(), f"Missing figure: {src}"
                zf.write(src, f"{prefix}/figures/{src.name}")
        for src, rel in result_files:
            if src.exists():
                zf.write(src, f"{prefix}/{rel}")
            else:
                print(f"WARNING: skipping missing {src}")

    # Verify zip integrity
    with zipfile.ZipFile(OUT_ZIP, "r") as zf:
        bad = zf.testzip()
        assert bad is None, f"Corrupt entry in zip: {bad}"
        infos = zf.infolist()
        total_comp = OUT_ZIP.stat().st_size
        print(f"Created & verified {OUT_ZIP} ({total_comp / 1e6:.2f} MB, {len(infos)} files):")
        for info in infos:
            print(f"  {info.filename:76s} {info.file_size:9d} B")


if __name__ == "__main__":
    build_unified_csv()
    build_zip()
