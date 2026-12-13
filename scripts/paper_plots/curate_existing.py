#!/usr/bin/env python3
"""Phase 0: Create `results/paper_plots/` and curate all already-available datasets.

Copies / extracts canonical, clean CSV/JSON/NPZ files from existing results into
`results/paper_plots/{theoph,rollcall,movielens,runtime}/` without altering originals.
"""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import sys

import numpy as np
import pandas as pd

ROOT = Path("/home/dev/pro_efp")
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from paper_plots.style import DATA_ROOT, update_manifest
from pro_efp.movielens.data import load_movielens_1m
from pro_efp.rollcall.baselines import run_or_load_pscl_ideal
from pro_efp.rollcall.data import load_rollcall_dataset


def curate_theoph() -> None:
    out_dir = DATA_ROOT / "theoph"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Fixed-T (T=20,000, 10 seeds) curated CSV merging Log (NRPT + main) and CRPS/MMD
    df_nrpt = pd.read_csv(ROOT / "results/exp_theoph_nrpt_results.csv")
    df_main = pd.read_csv(ROOT / "results/exp_theoph_results.csv")
    df_sc = pd.read_csv(ROOT / "results/exp_theoph_scores_results.csv")
    s0_sc = json.loads((ROOT / "results/theoph_scores_stage0.json").read_text())

    rows = []
    # Log score (Bateman & MM-ODE, ckpt=20000)
    for _, r in df_nrpt[(df_nrpt["method"] == "EFP-NRPT-GHMC") & (df_nrpt["checkpoint"] == 20000)].iterrows():
        rows.append(dict(
            tier=r["tier"], score="log", method="STRIDE", raw_method=r["method"],
            N=int(r["N"]), T=20000, seed=int(r["seed"]),
            V_exact=float(r["V"]), G=float(r["G"]), G_bar=float(r["G_bar"]),
            S=float(r["S"]), kl_fwd=float(r["kl_fwd"]), kl_rev=float(r["kl_rev"]),
            J_gap=float(r["J_gap"]), wall_clock_s=float(r["wall_clock_s"]),
            source="results/exp_theoph_nrpt_results.csv",
        ))
    map_main = {"WGF": "MFLD", "2026-HMC-MEADS": "PP-MCMC", "EFP-ULA": "STRIDE-ULA"}
    for _, r in df_main[(df_main["method"].isin(map_main)) & (df_main["checkpoint"] == 20000)].iterrows():
        rows.append(dict(
            tier=r["tier"], score="log", method=map_main[r["method"]], raw_method=r["method"],
            N=int(r["N"]), T=20000, seed=int(r["seed"]),
            V_exact=float(r["V"]), G=float(r["G"]), G_bar=float(r["G_bar"]),
            S=float(r["S"]), kl_fwd=float(r["kl_fwd"]), kl_rev=float(r["kl_rev"]),
            J_gap=float(r["J_gap"]), wall_clock_s=float(r["wall_clock_s"]),
            source="results/exp_theoph_results.csv",
        ))
    # CRPS & MMD (Bateman & MM-ODE, ckpt=20000)
    map_sc = {"EFP-MEADS": "STRIDE", "WGF": "MFLD", "2026-HMC-MEADS": "PP-MCMC", "EFP-ULA": "STRIDE-ULA"}
    for _, r in df_sc[(df_sc["method"].isin(map_sc)) & (df_sc["checkpoint"] == 20000)].iterrows():
        rows.append(dict(
            tier=r["tier"], score=r["score"], method=map_sc[r["method"]], raw_method=r["method"],
            N=int(r["N"]), T=20000, seed=int(r["seed"]),
            V_exact=float(r["V_exact"]), G=float(r["G"]) if pd.notna(r["G"]) else np.nan,
            G_bar=float(r["G_bar"]) if pd.notna(r["G_bar"]) else np.nan,
            S=float(r["S_exact"]) if pd.notna(r["S_exact"]) else np.nan,
            kl_fwd=float(r["kl_fwd"]) if pd.notna(r["kl_fwd"]) else np.nan,
            kl_rev=float(r["kl_rev"]) if pd.notna(r["kl_rev"]) else np.nan,
            J_gap=float(r["J_gap"]) if pd.notna(r["J_gap"]) else np.nan,
            wall_clock_s=float(r["wall_clock_s"]),
            source="results/exp_theoph_scores_results.csv",
        ))

    df_fixed_t = pd.DataFrame(rows)
    df_fixed_t.to_csv(out_dir / "fixed_T_log_crps_mmd.csv", index=False)

    # Save stage0 score constants (including exact MMD R=64 RFF error)
    (out_dir / "scores_stage0.json").write_text(json.dumps(s0_sc, indent=2))
    # Copy seed10 dense G vs KL (will be augmented with 10-seed N=1,32 in Phase 1)
    shutil.copy2(ROOT / "results/theoph_seed10_dense_G_vs_KL.csv", out_dir / "seed10_dense_G_vs_KL_existing.csv")

    update_manifest("datasets", "theoph_fixed_T", {
        "path": "results/paper_plots/theoph/fixed_T_log_crps_mmd.csv",
        "rows": int(len(df_fixed_t)),
        "note": "Curated 10-seed T=20k Log (N<=32), CRPS & MMD (N in {1,4,8,32}); N=64 Log will be appended in Phase 1.",
    })
    print(f"[theoph] Curated fixed_T_log_crps_mmd.csv ({len(df_fixed_t)} rows)", flush=True)


def curate_rollcall() -> None:
    out_dir = DATA_ROOT / "rollcall"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. 5-seed summary & per-seed CSVs for both Senate and House at lam=n
    df_sum = pd.read_csv(ROOT / "results/rollcall_multiseed/rollcall_5seed_stage1_summary.csv")
    df_per = pd.read_csv(ROOT / "results/rollcall_multiseed/rollcall_5seed_stage1_per_seed.csv")

    for ch in ("senate", "house"):
        df_sum[df_sum["chamber"] == ch].to_csv(out_dir / f"{ch}_5seed_summary.csv", index=False)
        df_per[df_per["chamber"] == ch].to_csv(out_dir / f"{ch}_5seed_per_seed.csv", index=False)

    # 2. Curate existing seed0 Senate Block-NRPT certifications (all 8 existing at N in {1,8,64})
    sen_old = ROOT / "results/rollcall/senate_bpv1p0"
    existing_certs = {}
    cert_files = {
        "stride_block_N1_T20k": sen_old / "block_efp_push/block_efp_N1_T20k_blk2_L8_z_bar_block_nrpt.json",
        "stride_nrpt_N1_T30k": sen_old / "pt_efp_ghmc/pt_efp_ghmc_N1_R96_T30k_ni2_L5_c2_b1_prior_z_bar_block_nrpt.json",
        "stride_nrpt_N1_T60k": sen_old / "pt_efp_ghmc/pt_efp_ghmc_N1_R96_T60k_ni2_L5_c1p5_b1_prior_z_bar_block_nrpt.json",
        "stride_block_N8_T20k": sen_old / "block_efp_push/block_efp_N8_T20k_blk2_L8_z_bar_block_nrpt.json",
        "stride_block_N64_T20k": sen_old / "block_efp_push/block_efp_N64_T20k_blk2_L8_z_bar_block_nrpt.json",
        "pp_block_N8_T20k": sen_old / "ps_mcmc_comparison/ps_mcmc_block_N8_T20k_blk2_L8_z_bar_block_nrpt.json",
        "pp_block_N64_T20k": sen_old / "ps_mcmc_comparison/ps_mcmc_block_N64_T20k_blk2_L8_z_bar_block_nrpt.json",
        "pp_joint_N8_T20k": sen_old / "ps_mcmc_comparison/ps_mcmc_joint_N8_T20k_L8_z_bar_block_nrpt.json",
        "pp_joint_N64_T20k": sen_old / "ps_mcmc_comparison/ps_mcmc_joint_N64_T20k_L8_z_bar_block_nrpt.json",
    }
    for tag, p in cert_files.items():
        if p.exists():
            d = json.loads(p.read_text())
            existing_certs[tag] = {
                "certifier": "Block-NRPT",
                "qz_nll": float(d["nll"]),
                "qz_ece": float(d["ece"]),
                "qz_brier": float(d.get("brier", np.nan)),
                "gap_plugin": float(d["gap_plugin"]),
                "gap_split": float(d.get("gap_split_prod", np.nan)),
                "rhat_logq": float(d.get("rhat_logq", np.nan)),
                "source": str(p.relative_to(ROOT)),
            }
    # Add mfld_N64 Block-NRPT from validation_summary.json
    val_p = sen_old / "block_qz_validation/validation_summary.json"
    if val_p.exists():
        vd = json.loads(val_p.read_text())
        m64 = vd["mfld_N64"]["block_nrpt"]
        existing_certs["mfld_N64_T20k"] = {
            "certifier": "Block-NRPT",
            "qz_nll": float(m64["nll"]),
            "qz_ece": float(m64["ece"]),
            "qz_brier": float(m64.get("brier", np.nan)),
            "gap_plugin": float(m64["gap_plugin"]),
            "gap_split": float(m64.get("gap_split_prod", np.nan)),
            "rhat_logq": float(m64.get("rhat_logq", np.nan)),
            "source": str(val_p.relative_to(ROOT)),
        }
    # Also record seed0 ensemble NLL for N=64 from rollcall_unified_summary.csv
    df_u = pd.read_csv(ROOT / "results/rollcall/rollcall_unified_summary.csv")
    sen_u = df_u[(df_u["chamber"] == "senate") & (df_u["bpv"] == 1.0)]
    ens_map = {
        "stride_block_N64_T20k": "block_efp_N64_T20k_blk2_L8",
        "pp_block_N64_T20k": "ps_mcmc_block_N64_T20k_blk2_L8",
        "pp_joint_N64_T20k": "ps_mcmc_joint_N64_T20k_L8",
        "mfld_N64_T20k": "MFLD (N=64)",
        "stride_block_N1_T20k": "block_efp_N1_T20k_blk2_L8",
        "stride_nrpt_N1_T30k": "pt_efp_ghmc_N1_R96_T30k_ni2_L5_c2_b1_prior",
        "stride_nrpt_N1_T60k": "pt_efp_ghmc_N1_R96_T60k_ni2_L5_c1p5_b1_prior",
        "stride_block_N8_T20k": "block_efp_N8_T20k_blk2_L8",
        "pp_block_N8_T20k": "ps_mcmc_block_N8_T20k_blk2_L8",
        "pp_joint_N8_T20k": "ps_mcmc_joint_N8_T20k_L8",
    }
    for tag, mname in ens_map.items():
        if tag in existing_certs:
            hit = sen_u[sen_u["method"] == mname]
            if len(hit) > 0:
                existing_certs[tag]["ens_nll_seed0"] = float(hit["nll"].iloc[0])
                existing_certs[tag]["ens_ece_seed0"] = float(hit["ece"].iloc[0])
                existing_certs[tag]["wall_s_seed0"] = float(hit["wall_s"].iloc[0])

    (out_dir / "senate_seed0_qz_certs.json").write_text(json.dumps(existing_certs, indent=2))

    # 3. Curate Senate Plot 6b diagnostics bundle (seed0 test probs + ideal-point draws + member info)
    s0_dir = ROOT / "results/rollcall_multiseed/senate_bpv1p0/seed0"
    ds = load_rollcall_dataset(chamber="senate", seed=0)
    ideal1d = run_or_load_pscl_ideal(ds, s0_dir / "pscl_ideal_1d", d=1, bpv=1.0, seed=0)
    ideal2d = run_or_load_pscl_ideal(ds, s0_dir / "pscl_ideal_2d", d=2, bpv=1.0, seed=0)

    p_stride_nrpt_n1 = np.load(s0_dir / "stride_nrpt_N1_T30k.npz")["bank_pi_hat_test"]
    p_stride_n1 = np.load(s0_dir / "stride_N1_T20k.npz")["bank_pi_hat_test"]
    p_stride_n8 = np.load(s0_dir / "stride_N8_T20k.npz")["bank_pi_hat_test"]
    p_stride_n16 = np.load(s0_dir / "stride_N16_T20k.npz")["bank_pi_hat_test"]
    p_stride_n64 = np.load(sen_old / "block_efp_push/block_efp_N64_T20k_blk2_L8.npz")["bank_pi_hat_test"]
    p_pp_block_n16 = np.load(s0_dir / "pp_block_N16_T20k.npz")["bank_pi_hat_test"]
    p_mfld_n16 = np.load(s0_dir / "mfld_N16_T20k.npz")["pi_hat_test"]
    qz_draws = np.load(s0_dir / "fit_viz_draws/stride_N16_qz_draws.npz")

    # Map icpsr_ids -> bioname & party_code from S106_members.csv
    mem_df = pd.read_csv(ROOT / "data/rollcall/S106_members.csv").drop_duplicates("icpsr").set_index("icpsr")
    leg_names = [str(mem_df.loc[int(ic), "bioname"]) if int(ic) in mem_df.index else f"ICPSR {ic}" for ic in ds.icpsr_ids]
    leg_party = [int(mem_df.loc[int(ic), "party_code"]) if int(ic) in mem_df.index else 0 for ic in ds.icpsr_ids]
    leg_dim1 = [float(mem_df.loc[int(ic), "nominate_dim1"]) if int(ic) in mem_df.index else np.nan for ic in ds.icpsr_ids]
    leg_dim2 = [float(mem_df.loc[int(ic), "nominate_dim2"]) if int(ic) in mem_df.index else np.nan for ic in ds.icpsr_ids]

    # Save compact bundle for Plot 6b
    np.savez_compressed(
        out_dir / "senate_seed0_pred_diagnostics.npz",
        y_test=np.asarray(ds.test_y, dtype=np.int8),
        i_test=np.asarray(ds.test_i, dtype=np.int32),
        j_test=np.asarray(ds.test_j, dtype=np.int32),
        leg_names=np.asarray(leg_names, dtype=object),
        leg_party=np.asarray(leg_party, dtype=np.int32),
        leg_icpsr=np.asarray(ds.icpsr_ids, dtype=np.int64),
        leg_dim1=np.asarray(leg_dim1, dtype=np.float64),
        leg_dim2=np.asarray(leg_dim2, dtype=np.float64),
        pi_ideal1d=np.asarray(ideal1d["pi_hat_test"], dtype=np.float64),
        pi_ideal2d=np.asarray(ideal2d["pi_hat_test"], dtype=np.float64),
        pi_stride_nrpt_n1=np.asarray(p_stride_nrpt_n1, dtype=np.float64),
        pi_stride_n1=np.asarray(p_stride_n1, dtype=np.float64),
        pi_stride_n8=np.asarray(p_stride_n8, dtype=np.float64),
        pi_stride_n16=np.asarray(p_stride_n16, dtype=np.float64),
        pi_stride_n64=np.asarray(p_stride_n64, dtype=np.float64),
        pi_pp_block_n16=np.asarray(p_pp_block_n16, dtype=np.float64),
        pi_mfld_n16=np.asarray(p_mfld_n16, dtype=np.float64),
        x_draws_ideal1d=np.asarray(ideal1d["x_draws"], dtype=np.float32),
        x_draws_stride_n16_qz=np.asarray(qz_draws["x_draws"], dtype=np.float32),
        pi_stride_n16_qz=np.asarray(qz_draws["pi_hat_test_qz"], dtype=np.float64),
    )

    # Also record cached House seed0 STRIDE N=16 Q_z cert
    h_qz = np.load(ROOT / "results/rollcall_multiseed/house_bpv1p0/seed0/fit_viz_draws/stride_N16_qz_draws.npz")
    house_certs = {
        "stride_block_N16_T20k": {
            "certifier": "Prior-BG (K=32)",
            "qz_nll": float(h_qz["qz_nll"]),
            "gap_plugin": float(h_qz["gap_est"]),
            "wall_s": float(h_qz["wall_seconds"]),
            "source": "results/rollcall_multiseed/house_bpv1p0/seed0/fit_viz_draws/stride_N16_qz_draws.npz",
        }
    }
    (out_dir / "house_seed0_qz_certs.json").write_text(json.dumps(house_certs, indent=2))

    update_manifest("datasets", "rollcall_curated", {
        "senate_5seed_summary": "results/paper_plots/rollcall/senate_5seed_summary.csv",
        "house_5seed_summary": "results/paper_plots/rollcall/house_5seed_summary.csv",
        "senate_seed0_qz_certs": "results/paper_plots/rollcall/senate_seed0_qz_certs.json",
        "house_seed0_qz_certs": "results/paper_plots/rollcall/house_seed0_qz_certs.json",
        "senate_seed0_pred_diagnostics": "results/paper_plots/rollcall/senate_seed0_pred_diagnostics.npz",
    })
    print("[rollcall] Curated 5-seed Senate/House summaries, existing certs, and Plot 6b diagnostics", flush=True)


def curate_movielens() -> None:
    out_dir = DATA_ROOT / "movielens"
    out_dir.mkdir(parents=True, exist_ok=True)
    ml_root = ROOT / "results/movielens_v2"

    # 1. Extract 5-seed lam=n endpoints (Bayes refs + N=4, N=16 for all 4 PrO solvers)
    per_seed_rows = []
    for s in range(5):
        sdir = ml_root / f"seed{s}"
        # Bayes baselines
        for bslug, bname in [
            ("baseline_bayes_D2_same", "Bayes (D=2)"),
            ("baseline_bayes_D2_flex", "Bayes (D=2, learnt sigma0)"),
            ("baseline_bayes_D10_flex", "Bayes (D=10, learnt sigma0)"),
            ("baseline_tempered_bayes_D2", "Tempered Bayes (D=2)"),
        ]:
            bp = sdir / f"{bslug}.json"
            if bp.exists():
                d = json.loads(bp.read_text())
                te = d["test_eval"]
                per_seed_rows.append(dict(
                    seed=s, method=bname, raw_slug=bslug, N=0, T=0, lam_over_n=1.0,
                    tail_nll=float(te["nll"]), last_nll=np.nan,
                    rps=float(te["rps"]), brier=float(te["brier"]),
                    cov80_all=float(te["cov80_all"]), cov80_pol=float(te["cov80_pol"]),
                    cov80_con=float(te["cov80_con"]), ece_rpit=float(te["ece_rpit"]),
                    dl_vs_stride16=np.nan, drift_dl=np.nan,
                    wall_seconds=float(d.get("wall_seconds", np.nan)),
                    source=str(bp.relative_to(ROOT)),
                ))

        # PrO solvers at lam=n (N=4 and N=16)
        # Load z_ref = STRIDE N=16 z_bar for consistent D_L
        z_ref_p = sdir / "lam1_matched_N16/efp_N16_T20k_outputs.npz"
        z_ref = np.load(z_ref_p)["z_bar"]
        for N in (4, 16):
            ndir = sdir / f"lam1_matched_N{N}"
            for fname, mlabel in [
                (f"efp_N{N}_T20k", "STRIDE"),
                (f"ps_bip_N{N}_T20k", "PP-MCMC (Block)"),
                (f"ps_joint_N{N}_T20k", "PP-MCMC (Joint)"),
                (f"mfld_N{N}_T20k", "MFLD"),
            ]:
                jp = ndir / f"{fname}.json"
                if not jp.exists():
                    continue
                d = json.loads(jp.read_text())
                te = d["test_eval"]
                le = d.get("last_iter_test", {})
                # Compute exact D_L vs STRIDE N=16 on this seed
                npz_p = ndir / (f"{fname}_outputs.npz" if fname.startswith("efp") else f"{fname}_probs.npz")
                z_bar = np.load(npz_p)["z_bar"]
                z_b = np.clip(z_bar, 1e-4, 1.0)
                z_r = np.clip(z_ref, 1e-4, 1.0)
                dl = float(np.mean(z_b / z_r - 1.0 - np.log(z_b / z_r))) if not (fname.startswith("efp") and N == 16) else 0.0
                per_seed_rows.append(dict(
                    seed=s, method=mlabel, raw_slug=fname, N=N, T=20000, lam_over_n=1.0,
                    tail_nll=float(te["nll"]),
                    last_nll=float(le["nll"]) if isinstance(le, dict) and "nll" in le else np.nan,
                    rps=float(te["rps"]), brier=float(te["brier"]),
                    cov80_all=float(te["cov80_all"]), cov80_pol=float(te["cov80_pol"]),
                    cov80_con=float(te["cov80_con"]), ece_rpit=float(te["ece_rpit"]),
                    dl_vs_stride16=dl,
                    drift_dl=float(d["drift_dl"]) if "drift_dl" in d else np.nan,
                    wall_seconds=float(d.get("wall_seconds", np.nan)),
                    source=str(jp.relative_to(ROOT)),
                ))

    df_ml = pd.DataFrame(per_seed_rows)
    df_ml.to_csv(out_dir / "lam1_5seed_per_seed.csv", index=False)

    # Copy existing seed0 lam=n N=4 online trace
    shutil.copy2(
        ml_root / "seed0/lam1_matched_N4/trace_N4_T20k.json",
        out_dir / "lam1_seed0_trace_N4.json",
    )

    # 2. Curate Plot 6c (Selective Uncertainty) data from seed0 saved (99843, 5) P_test arrays
    ds = load_movielens_1m(seed=0)
    s0 = ml_root / "seed0"
    movie_sd = np.sqrt(np.maximum(np.asarray(ds.movie_emp_var, dtype=np.float64), 0.0))
    movie_mean = np.asarray(ds.movie_emp_mean, dtype=np.float64)
    movie_cnt = np.asarray(ds.movie_train_count, dtype=np.int32)
    user_cnt = np.asarray(ds.user_train_count, dtype=np.int32)
    titles_by_j = list(ds.movie_titles)
    genres_by_j = list(ds.movie_genres)

    p_b2 = np.load(s0 / "baseline_bayes_D2_same_probs.npz")["P_test"]
    p_b2f = np.load(s0 / "baseline_bayes_D2_flex_probs.npz")["P_test"]
    p_b10f = np.load(s0 / "baseline_bayes_D10_flex_probs.npz")["P_test"]
    p_str16 = np.load(s0 / "lam1_matched_N16/efp_N16_T20k_outputs.npz")["P_test"]
    p_str4 = np.load(s0 / "lam1_matched_N4/efp_N4_T20k_outputs.npz")["P_test"]
    p_ppb16 = np.load(s0 / "lam1_matched_N16/ps_bip_N16_T20k_probs.npz")["P_test"]
    p_mfld16 = np.load(s0 / "lam1_matched_N16/mfld_N16_T20k_probs.npz")["P_test"]

    np.savez_compressed(
        out_dir / "lam1_seed0_selective_uncert.npz",
        test_i=np.asarray(ds.test_i, dtype=np.int32),
        test_j=np.asarray(ds.test_j, dtype=np.int32),
        test_y=np.asarray(ds.test_y, dtype=np.int8),
        movie_sd=movie_sd,
        movie_mean=movie_mean,
        movie_cnt=movie_cnt,
        user_cnt=user_cnt,
        movie_titles=np.asarray(titles_by_j, dtype=object),
        movie_genres=np.asarray(genres_by_j, dtype=object),
        P_bayes_d2=p_b2.astype(np.float32),
        P_bayes_d2_flex=p_b2f.astype(np.float32),
        P_bayes_d10_flex=p_b10f.astype(np.float32),
        P_stride_N16=p_str16.astype(np.float32),
        P_stride_N4=p_str4.astype(np.float32),
        P_pp_block_N16=p_ppb16.astype(np.float32),
        P_mfld_N16=p_mfld16.astype(np.float32),
    )

    update_manifest("datasets", "movielens_curated", {
        "lam1_5seed_per_seed": "results/paper_plots/movielens/lam1_5seed_per_seed.csv",
        "lam1_seed0_trace_N4": "results/paper_plots/movielens/lam1_seed0_trace_N4.json",
        "lam1_seed0_selective_uncert": "results/paper_plots/movielens/lam1_seed0_selective_uncert.npz",
        "rows_per_seed": int(len(df_ml)),
    })
    print(f"[movielens] Curated lam1_5seed_per_seed.csv ({len(df_ml)} rows), trace_N4, and Plot 6c NPZ", flush=True)


def main() -> None:
    (DATA_ROOT / "runtime").mkdir(parents=True, exist_ok=True)
    curate_theoph()
    curate_rollcall()
    curate_movielens()
    print("\n[DONE] Phase 0 curation complete -> results/paper_plots/", flush=True)


if __name__ == "__main__":
    main()
