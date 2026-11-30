"""Systematic Convergence Exploration for Real-Data STEMPO (M = 64, Seed 0).

Explores:
  1. lambda = sqrt(n) and lambda ladder on BOTH Sparse-Angle (n = 3,360 -> sqrt(n) = 58.0)
     and Full Dynamic STEMPO (n = 17,360 -> sqrt(n) = 131.8).
  2. Algorithmic levers to fix PrO-EFP & DEO-NRPT convergence on stiff STEMPO:
     - Preconditioner mode: 'map' vs 'prior' (uniform Radon W^T W) vs 'blended'
     - Post-ramp windowed dual averaging + trajectory step jitter + full HMC refresh (gamma_mom=0)
     - Inner MCMC steps per outer dual update (n_inner = 1, 4, 8) & longer trajectories (l_lf = 6)
     - Adaptive-ladder PT-EFP (Syed et al. communication-barrier adaptation + n_inner > 1)
     - Ballistic DEO-NRPT certification (n_inner = 4, gamma_mom = 0.0, step_jitter = 0.15)
       checked against strict convergence gates (Two-Start D_L < 2e-3, RTs >= 10, max_rhat_16 < 1.10).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import time

import pro_efp.config  # noqa: F401
import numpy as np

from pro_efp.tomography.certify import bregman_d_l, certify_deo_nrpt
from pro_efp.tomography.eval import evaluate_mixture_predictions
from pro_efp.tomography.kernels import (
    run_bayes_inf_ghmc,
    run_efp_ghmc,
    run_pt_efp_ghmc,
)
from pro_efp.tomography.model import build_subspace_precond
from pro_efp.tomography.stempo import (
    STEMPO_TRAIN_DIR_IDXS,
    build_stempo_dataset,
    build_stempo_model,
    load_stempo_raw,
)


def main():
    t0 = time.perf_counter()
    out_dir = Path("results/stempo_m64")
    out_dir.mkdir(parents=True, exist_ok=True)
    cal = json.loads((out_dir / "stempo_calibration.json").read_text())
    sign = float(cal["best_sign"])
    mu0 = float(cal["mu0"])
    sig = float(cal["sigma_frozen"])
    raw = load_stempo_raw("data/stempo")

    report = {"sigma": sig, "mu0": mu0, "angle_sign": sign, "part1_sparse_lambda": [], "part2_sparse_levers": [], "part3_full_lambda": []}

    # =========================================================================
    # PART 1: Sparse-Angle STEMPO (n = 3,360, sqrt(n) = 57.97) — Precond & Lambda Sweep
    # =========================================================================
    sparse_dirs = (0, 8, 16, 23, 31, 39)
    spec_sp = build_stempo_dataset(raw, mode="dynamic", sigma=sig, mu0=mu0, angle_sign=sign, train_dir_idxs=sparse_dirs)
    ds_sp = spec_sp.dataset
    m_sp = build_stempo_model(spec_sp, M=64, sigma_prior=0.65, forward_mode="linear")

    pc_map = build_subspace_precond(m_sp, K_max=28, max_rank=256, eig_thresh=0.25, precond_mode="map")
    pc_pri = build_subspace_precond(m_sp, K_max=28, max_rank=256, eig_thresh=0.25, precond_mode="prior")
    pc_bld = build_subspace_precond(m_sp, K_max=28, max_rank=256, eig_thresh=0.25, precond_mode="blended")
    print(
        f"=== SPARSE STEMPO (n={ds_sp.n_train}, sqrt(n)={math.sqrt(ds_sp.n_train):.2f}) ===\n"
        f"Precond max_eig: map={float(pc_map.eigvals.max()):.1f} (r={pc_map.Q.shape[1]}), "
        f"prior={float(pc_pri.eigvals.max()):.1f} (r={pc_pri.Q.shape[1]}), "
        f"blended={float(pc_bld.eigvals.max()):.1f} (r={pc_bld.Q.shape[1]})",
        flush=True,
    )

    r_b_sp = run_bayes_inf_ghmc(m_sp, pc_bld, lam_scale=1.0, n_chains=8, n_warmup=1200, n_keep=1500, seed=0)
    ev_b_sp = evaluate_mixture_predictions(ds_sp.y_test, r_b_sp.f_test_draws, r_b_sp.sigma_draws, method="Bayes")
    print(f"[Sparse Bayes] NLL={ev_b_sp.nll:.4f} (bnd={ev_b_sp.nll_boundary:.4f}) ECE={ev_b_sp.ece_pit:.4f} rhat={r_b_sp.rhat_logp:.3f}", flush=True)

    # Part 1A: Lambda sweep on Sparse STEMPO including lambda = sqrt(n) = 57.97!
    print("\n--- Part 1: Sparse STEMPO Lambda Sweep (incl. lambda = sqrt(n)) with Blended Precond + Upgraded Kernel ---", flush=True)
    lam_sp_list = [
        ("sqrt(n)", math.sqrt(ds_sp.n_train)),
        ("4*sqrt(n)", 4.0 * math.sqrt(ds_sp.n_train)),
        ("n/4", ds_sp.n_train / 4.0),
        ("n", float(ds_sp.n_train)),
    ]
    for lbl, lam_v in lam_sp_list:
        lam_ratio = lam_v / float(ds_sp.n_train)
        r_tb = run_bayes_inf_ghmc(m_sp, pc_bld, lam_scale=lam_ratio, n_chains=8, n_warmup=1000, n_keep=1200, seed=2)
        ev_tb = evaluate_mixture_predictions(ds_sp.y_test, r_tb.f_test_draws, r_tb.sigma_draws)

        r_pr = run_efp_ghmc(
            m_sp, pc_bld, N=8, T=4000, lam=lam_v, gain_c=0.5, gain_beta=0.75,
            l_lf=5, gamma_mom=0.0, n_inner=4, step_jitter=0.15, post_ramp_adapt=True,
            init_mode="prior", seed=10,
        )
        r_by = run_efp_ghmc(
            m_sp, pc_bld, N=8, T=4000, lam=lam_v, gain_c=0.5, gain_beta=0.75,
            l_lf=5, gamma_mom=0.0, n_inner=4, step_jitter=0.15, post_ramp_adapt=True,
            init_mode="bayes", bayes_init_zetas=r_tb.zeta_draws, seed=11,
        )
        ev_pr = evaluate_mixture_predictions(ds_sp.y_test, r_pr.f_test_draws, r_pr.sigma_draws)
        ev_by = evaluate_mixture_predictions(ds_sp.y_test, r_by.f_test_draws, r_by.sigma_draws)
        dl = bregman_d_l(r_pr.z_bar, r_by.z_bar)
        corr = float(np.corrcoef(r_pr.z_bar.ravel(), r_by.z_bar.ravel())[0, 1])

        n_r = 16 if lam_v <= 300 else (24 if lam_v <= 1000 else 48)
        cert = certify_deo_nrpt(
            m_sp, pc_bld, r_pr.z_bar, lam=lam_v, n_ladders=4, n_rungs=n_r,
            n_adapt=500, n_keep=1000, l_lf=5, gamma_mom=0.0, n_inner=4, step_jitter=0.15,
            seed=200, target_name=f"EFP({lbl})",
        )
        ev_c = evaluate_mixture_predictions(ds_sp.y_test, cert.f_test_draws, cert.sigma_draws)
        rec = {
            "label": lbl, "lam": lam_v, "temp_bayes_nll": ev_tb.nll,
            "efp_prior_nll": ev_pr.nll, "efp_prior_bnd": ev_pr.nll_boundary, "efp_prior_ece": ev_pr.ece_pit,
            "efp_bayes_nll": ev_by.nll, "two_start_DL": dl, "two_start_corr": corr,
            "delta": r_pr.delta_frozen, "acc": r_pr.accept_tail, "wall_s": r_pr.wall_time,
            "nrpt_rungs": n_r, "gap_split": cert.gap_split, "gap_plug": cert.gap_plug, "jk_se": cert.jk_se,
            "rhat_logq": cert.rhat_logq, "max_rhat_16": cert.max_rhat_16, "ess16": cert.median_ess_16,
            "rts": cert.total_round_trips, "min_swap": cert.min_swap, "mean_swap": cert.mean_swap,
            "frozen_nll": ev_c.nll, "frozen_ece": ev_c.ece_pit, "frozen_hpd90": ev_c.cov90_hpd_all,
        }
        report["part1_sparse_lambda"].append(rec)
        print(
            f"  [lam={lbl:9s} ({lam_v:6.1f})] TempBayes={ev_tb.nll:+.4f} | EFP pr={ev_pr.nll:+.4f} by={ev_by.nll:+.4f} "
            f"(bnd={ev_pr.nll_boundary:+.4f}, ECE={ev_pr.ece_pit:.4f}) d={r_pr.delta_frozen:.3f} acc={r_pr.accept_tail:.2f} "
            f"2S_DL={dl:.2e} ({corr:.5f})\n"
            f"     NRPT({n_r:2d}r,in=4): G_spl={cert.gap_split:+.2e} (plg={cert.gap_plug:.2e}±{cert.jk_se:.1e}) "
            f"Rhat={cert.rhat_logq:.3f} R16={cert.max_rhat_16:.3f} ESS={cert.median_ess_16:5.1f} RTs={cert.total_round_trips:3d} "
            f"sw=[{cert.min_swap:.2f},{cert.mean_swap:.2f}] fNLL={ev_c.nll:+.4f} ({r_pr.wall_time:.0f}s/{cert.wall_time:.0f}s)",
            flush=True,
        )

    (out_dir / "stempo_convergence_exploration.json").write_text(json.dumps(report, indent=2))

    # =========================================================================
    # PART 2: Algorithmic Lever Ablation on Hard Sparse STEMPO (lam = 3,360 = n)
    # =========================================================================
    print("\n--- Part 2: Algorithmic Lever Ablation on Sparse STEMPO (lam = 3,360 = n) ---", flush=True)
    lam_hard = float(ds_sp.n_train)
    levers = [
        ("map_in1_g0.8_old", pc_map, "efp", dict(N=8, T=12000, l_lf=3, gamma_mom=0.8, n_inner=1, step_jitter=0.0, post_ramp_adapt=False)),
        ("pri_in4_g0.0_lf5", pc_pri, "efp", dict(N=8, T=4000, l_lf=5, gamma_mom=0.0, n_inner=4, step_jitter=0.15, post_ramp_adapt=True)),
        ("bld_in4_g0.0_lf5", pc_bld, "efp", dict(N=8, T=4000, l_lf=5, gamma_mom=0.0, n_inner=4, step_jitter=0.15, post_ramp_adapt=True)),
        ("bld_in8_g0.0_lf5", pc_bld, "efp", dict(N=8, T=3000, l_lf=5, gamma_mom=0.0, n_inner=8, step_jitter=0.15, post_ramp_adapt=True)),
        ("PT_bld_R32_in4_ad", pc_bld, "pt", dict(n_cold=2, n_rungs=32, T=2500, l_lf=5, gamma_mom=0.0, n_inner=4, step_jitter=0.15, adapt_ladder=True)),
        ("PT_pri_R32_in4_ad", pc_pri, "pt", dict(n_cold=2, n_rungs=32, T=2500, l_lf=5, gamma_mom=0.0, n_inner=4, step_jitter=0.15, adapt_ladder=True)),
    ]
    for name, pc_use, kind, kw in levers:
        if kind == "efp":
            r1 = run_efp_ghmc(m_sp, pc_use, lam=lam_hard, gain_c=0.5, gain_beta=0.75, init_mode="prior", seed=30, **kw)
            r2 = run_efp_ghmc(m_sp, pc_use, lam=lam_hard, gain_c=0.5, gain_beta=0.75, init_mode="bayes", bayes_init_zetas=r_b_sp.zeta_draws, seed=31, **kw)
        else:
            r1 = run_pt_efp_ghmc(m_sp, pc_use, lam=lam_hard, gain_c=0.5, gain_beta=0.75, init_mode="prior", seed=30, **kw)
            r2 = run_pt_efp_ghmc(m_sp, pc_use, lam=lam_hard, gain_c=0.5, gain_beta=0.75, init_mode="bayes", bayes_init_zetas=r_b_sp.zeta_draws, seed=31, **kw)
        e1 = evaluate_mixture_predictions(ds_sp.y_test, r1.f_test_draws, r1.sigma_draws)
        e2 = evaluate_mixture_predictions(ds_sp.y_test, r2.f_test_draws, r2.sigma_draws)
        dl = bregman_d_l(r1.z_bar, r2.z_bar)
        corr = float(np.corrcoef(r1.z_bar.ravel(), r2.z_bar.ravel())[0, 1])
        c_chk = certify_deo_nrpt(
            m_sp, pc_use, r1.z_bar, lam=lam_hard, n_ladders=4, n_rungs=48,
            n_adapt=500, n_keep=1000, l_lf=5, gamma_mom=0.0, n_inner=4, step_jitter=0.15,
            seed=250, target_name=name,
        )
        ec = evaluate_mixture_predictions(ds_sp.y_test, c_chk.f_test_draws, c_chk.sigma_draws)
        rec = {
            "name": name, "nll_pr": e1.nll, "nll_by": e2.nll, "bnd_pr": e1.nll_boundary, "ece_pr": e1.ece_pit,
            "two_start_DL": dl, "two_start_corr": corr, "delta": r1.delta_frozen, "acc": r1.accept_tail,
            "pt_swap": r1.hop_imh_acc, "wall_s": r1.wall_time,
            "gap_split": c_chk.gap_split, "gap_plug": c_chk.gap_plug, "jk_se": c_chk.jk_se,
            "rhat_logq": c_chk.rhat_logq, "max_rhat_16": c_chk.max_rhat_16, "ess16": c_chk.median_ess_16,
            "rts": c_chk.total_round_trips, "min_swap": c_chk.min_swap, "mean_swap": c_chk.mean_swap,
            "frozen_nll": ec.nll,
        }
        report["part2_sparse_levers"].append(rec)
        print(
            f"  [{name:18s}] pr={e1.nll:+.4f} by={e2.nll:+.4f} d={r1.delta_frozen:.3f} acc={r1.accept_tail:.2f} "
            f"pt_sw={r1.hop_imh_acc:.2f} 2S_DL={dl:.2e} ({corr:.5f}) ({r1.wall_time:.0f}s)\n"
            f"     NRPT(48r,in=4): G_spl={c_chk.gap_split:+.2e} (plg={c_chk.gap_plug:.2e}±{c_chk.jk_se:.1e}) "
            f"Rhat={c_chk.rhat_logq:.3f} R16={c_chk.max_rhat_16:.3f} ESS={c_chk.median_ess_16:5.1f} RTs={c_chk.total_round_trips:3d} "
            f"sw=[{c_chk.min_swap:.2f},{c_chk.mean_swap:.2f}] fNLL={ec.nll:+.4f}",
            flush=True,
        )

    (out_dir / "stempo_convergence_exploration.json").write_text(json.dumps(report, indent=2))

    # =========================================================================
    # PART 3: Full Dynamic STEMPO (n = 17,360, sqrt(n) = 131.76) — Lambda Sweep incl. sqrt(n)
    # =========================================================================
    spec_fl = build_stempo_dataset(raw, mode="dynamic", sigma=sig, mu0=mu0, angle_sign=sign, train_dir_idxs=STEMPO_TRAIN_DIR_IDXS)
    ds_fl = spec_fl.dataset
    # Exact IEEE f32 ray matmuls cast to f64 (Spec §0.1) for fast J=2,170 exploration
    m_fl = build_stempo_model(spec_fl, M=64, sigma_prior=0.65, forward_mode="linear", fast_f32_ops=True)
    pc_fl_bld = build_subspace_precond(m_fl, K_max=28, max_rank=256, eig_thresh=0.25, precond_mode="blended")
    print(
        f"\n=== PART 3: FULL DYNAMIC STEMPO (n={ds_fl.n_train:,}, sqrt(n)={math.sqrt(ds_fl.n_train):.2f}, fast_f32_ops=True) ===\n"
        f"Blended Precond rank={pc_fl_bld.Q.shape[1]}, max_eig={float(pc_fl_bld.eigvals.max()):.1f}",
        flush=True,
    )
    r_b_fl = run_bayes_inf_ghmc(m_fl, pc_fl_bld, lam_scale=1.0, n_chains=8, n_warmup=1200, n_keep=1500, seed=0)
    ev_b_fl = evaluate_mixture_predictions(ds_fl.y_test, r_b_fl.f_test_draws, r_b_fl.sigma_draws)
    print(f"[Full Bayes] NLL={ev_b_fl.nll:.4f} (bnd={ev_b_fl.nll_boundary:.4f}) ECE={ev_b_fl.ece_pit:.4f} rhat={r_b_fl.rhat_logp:.3f}", flush=True)

    lam_fl_list = [
        ("sqrt(n)", math.sqrt(ds_fl.n_train)),
        ("4*sqrt(n)", 4.0 * math.sqrt(ds_fl.n_train)),
        ("n/16", ds_fl.n_train / 16.0),
        ("n/8", ds_fl.n_train / 8.0),
    ]
    for lbl, lam_v in lam_fl_list:
        lam_ratio = lam_v / float(ds_fl.n_train)
        r_tb = run_bayes_inf_ghmc(m_fl, pc_fl_bld, lam_scale=lam_ratio, n_chains=8, n_warmup=1000, n_keep=1200, seed=2)
        ev_tb = evaluate_mixture_predictions(ds_fl.y_test, r_tb.f_test_draws, r_tb.sigma_draws)

        r_pr = run_efp_ghmc(
            m_fl, pc_fl_bld, N=8, T=4000, lam=lam_v, gain_c=0.5, gain_beta=0.75,
            l_lf=5, gamma_mom=0.0, n_inner=4, step_jitter=0.15, post_ramp_adapt=True,
            init_mode="prior", seed=10,
        )
        r_by = run_efp_ghmc(
            m_fl, pc_fl_bld, N=8, T=4000, lam=lam_v, gain_c=0.5, gain_beta=0.75,
            l_lf=5, gamma_mom=0.0, n_inner=4, step_jitter=0.15, post_ramp_adapt=True,
            init_mode="bayes", bayes_init_zetas=r_tb.zeta_draws, seed=11,
        )
        ev_pr = evaluate_mixture_predictions(ds_fl.y_test, r_pr.f_test_draws, r_pr.sigma_draws)
        ev_by = evaluate_mixture_predictions(ds_fl.y_test, r_by.f_test_draws, r_by.sigma_draws)
        dl = bregman_d_l(r_pr.z_bar, r_by.z_bar)
        corr = float(np.corrcoef(r_pr.z_bar.ravel(), r_by.z_bar.ravel())[0, 1])

        n_r = 16 if lam_v <= 200 else (24 if lam_v <= 600 else 32)
        cert = certify_deo_nrpt(
            m_fl, pc_fl_bld, r_pr.z_bar, lam=lam_v, n_ladders=4, n_rungs=n_r,
            n_adapt=500, n_keep=1000, l_lf=5, gamma_mom=0.0, n_inner=4, step_jitter=0.15,
            seed=200, target_name=f"Full-EFP({lbl})",
        )
        ev_c = evaluate_mixture_predictions(ds_fl.y_test, cert.f_test_draws, cert.sigma_draws)
        rec = {
            "label": lbl, "lam": lam_v, "temp_bayes_nll": ev_tb.nll,
            "efp_prior_nll": ev_pr.nll, "efp_prior_bnd": ev_pr.nll_boundary, "efp_prior_ece": ev_pr.ece_pit,
            "efp_bayes_nll": ev_by.nll, "two_start_DL": dl, "two_start_corr": corr,
            "delta": r_pr.delta_frozen, "acc": r_pr.accept_tail, "wall_s": r_pr.wall_time,
            "nrpt_rungs": n_r, "gap_split": cert.gap_split, "gap_plug": cert.gap_plug, "jk_se": cert.jk_se,
            "rhat_logq": cert.rhat_logq, "max_rhat_16": cert.max_rhat_16, "ess16": cert.median_ess_16,
            "rts": cert.total_round_trips, "min_swap": cert.min_swap, "mean_swap": cert.mean_swap,
            "frozen_nll": ev_c.nll, "frozen_ece": ev_c.ece_pit, "frozen_hpd90": ev_c.cov90_hpd_all,
        }
        report["part3_full_lambda"].append(rec)
        print(
            f"  [lam={lbl:9s} ({lam_v:6.1f})] TempBayes={ev_tb.nll:+.4f} | EFP pr={ev_pr.nll:+.4f} by={ev_by.nll:+.4f} "
            f"(bnd={ev_pr.nll_boundary:+.4f}, ECE={ev_pr.ece_pit:.4f}) d={r_pr.delta_frozen:.3f} acc={r_pr.accept_tail:.2f} "
            f"2S_DL={dl:.2e} ({corr:.5f})\n"
            f"     NRPT({n_r:2d}r,in=4): G_spl={cert.gap_split:+.2e} (plg={cert.gap_plug:.2e}±{cert.jk_se:.1e}) "
            f"Rhat={cert.rhat_logq:.3f} R16={cert.max_rhat_16:.3f} ESS={cert.median_ess_16:5.1f} RTs={cert.total_round_trips:3d} "
            f"sw=[{cert.min_swap:.2f},{cert.mean_swap:.2f}] fNLL={ev_c.nll:+.4f} ({r_pr.wall_time:.0f}s/{cert.wall_time:.0f}s)",
            flush=True,
        )

    report["total_wall_s"] = time.perf_counter() - t0
    (out_dir / "stempo_convergence_exploration.json").write_text(json.dumps(report, indent=2))
    print(f"\nExploration complete in {report['total_wall_s']:.1f}s -> {out_dir / 'stempo_convergence_exploration.json'}", flush=True)


if __name__ == "__main__":
    main()
