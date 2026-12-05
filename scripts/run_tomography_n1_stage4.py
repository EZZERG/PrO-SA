"""Stage 4 Follow-Up for the Extensive N = 1 PrO-EFP Study (M = 64 -> M = 512).

Addresses the two exact theoretical findings from Stages 1-3 (n1_study_summary.json):
  1. Variance-matched slower gain decay (c = 0.15, beta = 0.75 < 1):
     At T = 100k with full-refresh HMC (gamma_mom = 0), regular (2.0, 1.0) achieved
     G_split = +4.26e-3 at M = 512 (298x reduction from +1.27!), while (0.5, 0.75) had
     4.2x larger tail gain gamma_t (~1.05e-4 vs 2.48e-5), causing higher stationary variance
     (G_split = +6.16e-2). Matching the tail gain via (c = 0.15, beta = 0.75) keeps
     slower asymptotic decay beta = 0.75 < 1 while cutting tail variance 3.3x!
     Also includes a full 262,144-dim Two-Start (Prior vs. Bayes) check for N = 1 at M = 512.
  2. Small-n single-cold-particle PT-EFP(n_cold=1, R=32):
     At R = 16 on Small-n (lam/n = 1.0), adjacent swap rate was only 0.31-0.32.
     Upgrading to R = 32 rungs (still strictly N = 1 cold particle!) raises swaps to ~0.60,
     and certifying with ballistic DEO-NRPT(4x32, n_inner=2) lifts certifier RTs from 2-4 to 20+.
"""

from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Any, Dict

import pro_efp.config  # noqa: F401
import numpy as np

from pro_efp.tomography.certify import bregman_d_l, certify_deo_nrpt
from pro_efp.tomography.eval import evaluate_mixture_predictions
from pro_efp.tomography.kernels import (
    run_bayes_inf_ghmc,
    run_efp_ghmc,
    run_pt_efp_ghmc,
)
from pro_efp.tomography.model import build_dataset, build_model, build_subspace_precond


def _pack(label: str, kind: str, M: int, regime: str, res, ev_c, cert, ev_f, extra: Dict[str, Any] | None = None) -> Dict[str, Any]:
    rec: Dict[str, Any] = {
        "label": label,
        "kind": kind,
        "M": M,
        "regime": regime,
        "N_cold": res.N,
        "T": res.T,
        "lam": res.lam,
        "gain_c": res.gain_c,
        "gain_beta": res.gain_beta,
        "delta": res.delta_frozen,
        "acc": res.accept_tail,
        "pt_swap": res.hop_imh_acc,
        "drift_DL": bregman_d_l(res.z_final, res.z_bar),
        "grad_evals": res.grad_evals,
        "solver_wall_s": res.wall_time,
        "cloud_nll": ev_c.nll,
        "cloud_nll_boundary": ev_c.nll_boundary,
        "cloud_ece_pit": ev_c.ece_pit,
        "cloud_cov90_hpd_all": ev_c.cov90_hpd_all,
        "cloud_cov90_hpd_boundary": ev_c.cov90_hpd_boundary,
        "gap_split": cert.gap_split,
        "gap_plug": cert.gap_plug,
        "gap_quad": cert.gap_quad,
        "jk_se": cert.jk_se,
        "rhat_logq": cert.rhat_logq,
        "max_rhat_16": cert.max_rhat_16,
        "median_ess_16": cert.median_ess_16,
        "rts": cert.total_round_trips,
        "min_swap": cert.min_swap,
        "mean_swap": cert.mean_swap,
        "cert_wall_s": cert.wall_time,
        "frozen_nll": ev_f.nll,
        "frozen_nll_boundary": ev_f.nll_boundary,
        "frozen_ece_pit": ev_f.ece_pit,
        "frozen_cov90_hpd_all": ev_f.cov90_hpd_all,
        "frozen_cov90_hpd_boundary": ev_f.cov90_hpd_boundary,
    }
    if extra:
        rec.update(extra)
    return rec


def _show(rec: Dict[str, Any]) -> None:
    ts = f" | 2S_DL={rec['two_start_DL']:.2e} ({rec['two_start_corr']:.5f})" if "two_start_DL" in rec else ""
    print(
        f"  [{rec['label']:36s}] cloud={rec['cloud_nll']:+.4f} (ECE={rec['cloud_ece_pit']:.4f}) "
        f"d={rec['delta']:.3f} acc={rec['acc']:.2f} sw={rec['pt_swap']:.2f} drift={rec['drift_DL']:.2e} ({rec['solver_wall_s']:.0f}s){ts}\n"
        f"     NRPT(4x32): G_spl={rec['gap_split']:+.3e} (plg={rec['gap_plug']:.3e}±{rec['jk_se']:.1e}) "
        f"Rhat={rec['rhat_logq']:.3f} R16={rec['max_rhat_16']:.3f} ESS={rec['median_ess_16']:5.1f} RTs={rec['rts']:3d} "
        f"sw=[{rec['min_swap']:.2f},{rec['mean_swap']:.2f}] | fNLL={rec['frozen_nll']:+.4f} (ECE={rec['frozen_ece_pit']:.4f}, HPD90={rec['frozen_cov90_hpd_all']:.3f}) ({rec['cert_wall_s']:.0f}s)",
        flush=True,
    )


def main():
    t0 = time.perf_counter()
    out_dir = Path("results/tomography_n1")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / "n1_stage4_followup.json"
    summary: Dict[str, Any] = {
        "m64_large_n": [],
        "m64_small_n": [],
        "m512_large_n": [],
        "m512_small_n": [],
    }

    def _save():
        summary["elapsed_wall_s"] = time.perf_counter() - t0
        out_json.write_text(json.dumps(summary, indent=2))

    # =========================================================================
    # PART 4A: M = 64 Verification (Variance-Matched Slow Decay & R=32 Small-n)
    # =========================================================================
    print("================================================================================", flush=True)
    print("STAGE 4A: M = 64 VERIFICATION (c=0.15, beta=0.75 & R=32 Small-n PT-EFP)", flush=True)
    print("================================================================================", flush=True)

    ds64_lg = build_dataset(scenario="2A", s_train=64, sigma=0.020)
    m64_lg = build_model(ds64_lg, M=64)
    pc64_lg = build_subspace_precond(m64_lg, K_max=28, max_rank=256, eig_thresh=0.25, precond_mode="blended")

    res = run_efp_ghmc(
        m64_lg, pc64_lg, N=1, T=100000, lam=1792.0, gain_c=0.15, gain_beta=0.75,
        l_lf=5, gamma_mom=0.0, n_inner=1, step_jitter=0.15, post_ramp_adapt=True, init_mode="prior", seed=401,
    )
    ev_c = evaluate_mixture_predictions(ds64_lg.y_test, res.f_test_draws, res.sigma_draws)
    cert = certify_deo_nrpt(
        m64_lg, pc64_lg, res.z_bar, lam=1792.0, n_ladders=4, n_rungs=32,
        n_adapt=600, n_keep=1500, l_lf=5, gamma_mom=0.0, n_inner=2, step_jitter=0.15, seed=501, target_name="M64-EFP1-c0.15-b0.75",
    )
    ev_f = evaluate_mixture_predictions(ds64_lg.y_test, cert.f_test_draws, cert.sigma_draws)
    rec = _pack("EFP(N=1) T=100k slow (0.15,0.75)", "efp", 64, "large_n28672_lam1792", res, ev_c, cert, ev_f)
    summary["m64_large_n"].append(rec)
    _show(rec)
    _save()

    ds64_sm = build_dataset(scenario="2A", s_train=4, sigma=0.020)
    m64_sm = build_model(ds64_sm, M=64)
    pc64_sm = build_subspace_precond(m64_sm, K_max=28, max_rank=256, eig_thresh=0.25, precond_mode="blended")
    for idx, (lbl, gc, gb) in enumerate([
        ("PT-EFP(1x32) T=25k reg (2.0,1.00)", 2.0, 1.00),
        ("PT-EFP(1x32) T=25k slow (0.15,0.75)", 0.15, 0.75),
    ]):
        res = run_pt_efp_ghmc(
            m64_sm, pc64_sm, n_cold=1, n_rungs=32, T=25000, lam=1792.0, gain_c=gc, gain_beta=gb,
            l_lf=4, gamma_mom=0.0, n_inner=2, step_jitter=0.15, adapt_ladder=True, init_mode="prior", seed=410 + idx,
        )
        ev_c = evaluate_mixture_predictions(ds64_sm.y_test, res.f_test_draws, res.sigma_draws)
        cert = certify_deo_nrpt(
            m64_sm, pc64_sm, res.z_bar, lam=1792.0, n_ladders=4, n_rungs=32,
            n_adapt=600, n_keep=1500, l_lf=5, gamma_mom=0.0, n_inner=2, step_jitter=0.15, seed=510 + idx, target_name=lbl,
        )
        ev_f = evaluate_mixture_predictions(ds64_sm.y_test, cert.f_test_draws, cert.sigma_draws)
        rec = _pack(lbl, "pt", 64, "small_n1792_lam1792", res, ev_c, cert, ev_f)
        summary["m64_small_n"].append(rec)
        _show(rec)
        _save()

    # =========================================================================
    # PART 4B: M = 512 (p_theta = 262,144) Large-n Variance-Matched Slow + Two-Start
    # =========================================================================
    print("\n================================================================================", flush=True)
    print("STAGE 4B: M = 512 LARGE-n EFP(N=1) (0.15, 0.75) + 262k-DIM TWO-START", flush=True)
    print("================================================================================", flush=True)

    ds512_lg = build_dataset(scenario="2A", s_train=64, sigma=0.020)
    m512_lg = build_model(ds512_lg, M=512, fast_f32_ops=True)
    pc512_lg = build_subspace_precond(m512_lg, K_max=28, max_rank=256, eig_thresh=0.25, precond_mode="blended")
    r_tb512 = run_bayes_inf_ghmc(m512_lg, pc512_lg, lam_scale=1792.0 / ds512_lg.n_train, n_chains=8, n_warmup=1000, n_keep=1200, seed=420)

    kw_s = dict(N=1, T=100000, lam=1792.0, gain_c=0.15, gain_beta=0.75, l_lf=5, gamma_mom=0.0, n_inner=1, step_jitter=0.15, post_ramp_adapt=True)
    res_pr = run_efp_ghmc(m512_lg, pc512_lg, init_mode="prior", seed=421, **kw_s)
    res_by = run_efp_ghmc(m512_lg, pc512_lg, init_mode="bayes", bayes_init_zetas=r_tb512.zeta_draws, seed=422, **kw_s)
    ev_pr = evaluate_mixture_predictions(ds512_lg.y_test, res_pr.f_test_draws, res_pr.sigma_draws)
    ev_by = evaluate_mixture_predictions(ds512_lg.y_test, res_by.f_test_draws, res_by.sigma_draws)
    extra_2s = {
        "two_start_DL": bregman_d_l(res_pr.z_bar, res_by.z_bar),
        "two_start_corr": float(np.corrcoef(res_pr.z_bar.ravel(), res_by.z_bar.ravel())[0, 1]),
        "bayes_init_nll": ev_by.nll,
    }
    cert = certify_deo_nrpt(
        m512_lg, pc512_lg, res_pr.z_bar, lam=1792.0, n_ladders=4, n_rungs=32,
        n_adapt=600, n_keep=1500, l_lf=4, gamma_mom=0.0, n_inner=1, step_jitter=0.15, seed=521, target_name="M512-EFP1-c0.15-b0.75",
    )
    ev_f = evaluate_mixture_predictions(ds512_lg.y_test, cert.f_test_draws, cert.sigma_draws)
    rec = _pack("EFP(N=1) T=100k slow (0.15,0.75)", "efp", 512, "large_n28672_lam1792", res_pr, ev_pr, cert, ev_f, extra_2s)
    summary["m512_large_n"].append(rec)
    np.savez_compressed(
        out_dir / "per_obs_n1_stage4_m512_large_n.npz",
        cloud__efp1_slow_0p15=ev_pr.per_obs_logp,
        frozen__efp1_slow_0p15=ev_f.per_obs_logp,
    )
    _show(rec)
    _save()

    # =========================================================================
    # PART 4C: M = 512 (p_theta = 262,144) Small-n PT-EFP(1x32) + Ballistic NRPT
    # =========================================================================
    print("\n================================================================================", flush=True)
    print("STAGE 4C: M = 512 SMALL-n PT-EFP(1x32, T=25k) + BALLISTIC NRPT(n_inner=2)", flush=True)
    print("================================================================================", flush=True)

    ds512_sm = build_dataset(scenario="2A", s_train=4, sigma=0.020)
    m512_sm = build_model(ds512_sm, M=512, fast_f32_ops=True)
    pc512_sm = build_subspace_precond(m512_sm, K_max=28, max_rank=256, eig_thresh=0.25, precond_mode="blended")
    npz_sm4: Dict[str, np.ndarray] = {}

    for idx, (lbl, gc, gb) in enumerate([
        ("PT-EFP(1x32) T=25k reg (2.0,1.00)", 2.0, 1.00),
        ("PT-EFP(1x32) T=25k slow (0.15,0.75)", 0.15, 0.75),
    ]):
        res = run_pt_efp_ghmc(
            m512_sm, pc512_sm, n_cold=1, n_rungs=32, T=25000, lam=1792.0, gain_c=gc, gain_beta=gb,
            l_lf=3, gamma_mom=0.0, n_inner=1, step_jitter=0.15, adapt_ladder=True, init_mode="prior", seed=430 + idx,
        )
        ev_c = evaluate_mixture_predictions(ds512_sm.y_test, res.f_test_draws, res.sigma_draws)
        cert = certify_deo_nrpt(
            m512_sm, pc512_sm, res.z_bar, lam=1792.0, n_ladders=4, n_rungs=32,
            n_adapt=500, n_keep=1000, l_lf=4, gamma_mom=0.0, n_inner=2, step_jitter=0.15, seed=530 + idx, target_name=lbl,
        )
        ev_f = evaluate_mixture_predictions(ds512_sm.y_test, cert.f_test_draws, cert.sigma_draws)
        rec = _pack(lbl, "pt", 512, "small_n1792_lam1792", res, ev_c, cert, ev_f)
        summary["m512_small_n"].append(rec)
        tag = "reg" if gb == 1.0 else "slow_0p15"
        npz_sm4[f"cloud__pt1x32_{tag}"] = ev_c.per_obs_logp
        npz_sm4[f"frozen__pt1x32_{tag}"] = ev_f.per_obs_logp
        _show(rec)
        _save()

    np.savez_compressed(out_dir / "per_obs_n1_stage4_m512_small_n.npz", **npz_sm4)
    print(f"\nSTAGE 4 N=1 FOLLOW-UP COMPLETE in {time.perf_counter() - t0:.1f}s -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
