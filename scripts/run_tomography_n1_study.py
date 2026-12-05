"""Extensive Single-Particle (N = 1) PrO-EFP Study Across M = 64 -> M = 512 (p_theta = 4,096 -> 262,144).

Compares regular Robbins-Monro gain decay (c=2.0, beta=1.0) vs. slower Polyak-Ruppert decay
(c=0.5, beta=0.75; plus ultra-slow c=0.25, beta=0.65 at M=64) across BOTH:
  1. Plain single-chain EFP-GHMC(N=1) with long chains (T = 100,000 = 10x N=8's steps),
     upgraded blended preconditioner, l_lf=5, gamma_mom=0.0, step_jitter=0.15, post_ramp_adapt=True,
     and the N=1 XLA optimization_barrier fix in model.py.
  2. Single-cold-particle adaptive-ladder PT-EFP(n_cold=1, R=16) (strictly N=1 cold particle
     updating z_t, with exact i.i.d. prior regenerations at tau_0=0 breaking serial autocorrelation).

Every single run is independently certified via DEO-NRPT(4x32, n_keep=1500) to measure exact
fixed-point duality gap G_split, frozen-Qz predictive NLL, ECE_PIT, HPD90, Rhat, max_Rhat_16,
ESS_16, and DEO round trips.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import time
from typing import Any, Dict, List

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


def _pack_record(label: str, kind: str, M: int, regime: str, res, ev_cloud, cert, ev_frozen, extra: Dict[str, Any] | None = None) -> Dict[str, Any]:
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
        "min_z_bar": res.min_z_bar,
        "n_floored_z_bar": res.n_floored_z_bar,
        "grad_evals": res.grad_evals,
        "solver_wall_s": res.wall_time,
        "cloud_nll": ev_cloud.nll,
        "cloud_nll_boundary": ev_cloud.nll_boundary,
        "cloud_nll_static": ev_cloud.nll_static,
        "cloud_ece_pit": ev_cloud.ece_pit,
        "cloud_cov90_hpd_all": ev_cloud.cov90_hpd_all,
        "cloud_cov90_hpd_boundary": ev_cloud.cov90_hpd_boundary,
        "cloud_tail1_sr": ev_cloud.tail1_surprise_ratio,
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
        "frozen_nll": ev_frozen.nll,
        "frozen_nll_boundary": ev_frozen.nll_boundary,
        "frozen_nll_static": ev_frozen.nll_static,
        "frozen_ece_pit": ev_frozen.ece_pit,
        "frozen_cov90_hpd_all": ev_frozen.cov90_hpd_all,
        "frozen_cov90_hpd_boundary": ev_frozen.cov90_hpd_boundary,
        "frozen_tail1_sr": ev_frozen.tail1_surprise_ratio,
    }
    if extra:
        rec.update(extra)
    return rec


def _print_rec(rec: Dict[str, Any]) -> None:
    ts_str = ""
    if "two_start_DL" in rec:
        ts_str = f" | 2S_DL={rec['two_start_DL']:.2e} ({rec['two_start_corr']:.5f})"
    print(
        f"  [{rec['label']:34s}] cloud={rec['cloud_nll']:+.4f} (ECE={rec['cloud_ece_pit']:.4f}) "
        f"d={rec['delta']:.3f} acc={rec['acc']:.2f} sw={rec['pt_swap']:.2f} drift={rec['drift_DL']:.2e} ({rec['solver_wall_s']:.0f}s){ts_str}\n"
        f"     NRPT(4x32): G_spl={rec['gap_split']:+.3e} (plg={rec['gap_plug']:.3e}±{rec['jk_se']:.1e}) "
        f"Rhat={rec['rhat_logq']:.3f} R16={rec['max_rhat_16']:.3f} ESS={rec['median_ess_16']:5.1f} RTs={rec['rts']:3d} "
        f"sw=[{rec['min_swap']:.2f},{rec['mean_swap']:.2f}] | fNLL={rec['frozen_nll']:+.4f} (ECE={rec['frozen_ece_pit']:.4f}, HPD90={rec['frozen_cov90_hpd_all']:.3f}) ({rec['cert_wall_s']:.0f}s)",
        flush=True,
    )


def main():
    t_all = time.perf_counter()
    out_dir = Path("results/tomography_n1")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / "n1_study_summary.json"

    summary: Dict[str, Any] = {
        "description": "Extensive N=1 PrO-EFP study (regular beta=1.0 vs slower beta<1 decay; long-chain EFP(N=1) vs adaptive PT-EFP(1x16)) across M=64 and M=512",
        "m64_large_n": [],
        "m64_small_n": [],
        "m512_large_n": [],
        "m512_small_n": [],
    }

    def _save():
        summary["elapsed_wall_s"] = time.perf_counter() - t_all
        out_json.write_text(json.dumps(summary, indent=2))

    # =========================================================================
    # STAGE 1: Synthetic M = 64 (p_theta = 4,096) — Fast Extensive Ablation
    # =========================================================================
    print("================================================================================", flush=True)
    print("STAGE 1: SYNTHETIC M = 64 (p_theta = 4,096) EXTENSIVE N = 1 STUDY", flush=True)
    print("================================================================================", flush=True)

    # 1A. M=64 Large-n (S=64, n=28,672, lam=1,792)
    ds64_lg = build_dataset(scenario="2A", s_train=64, sigma=0.020)
    m64_lg = build_model(ds64_lg, M=64)
    pc64_lg = build_subspace_precond(m64_lg, K_max=28, max_rank=256, eig_thresh=0.25, precond_mode="blended")
    r_tb64_lg = run_bayes_inf_ghmc(m64_lg, pc64_lg, lam_scale=1792.0 / ds64_lg.n_train, n_chains=8, n_warmup=1000, n_keep=1200, seed=1)
    print(f"[M64 Large-n] n={ds64_lg.n_train}, lam=1792, blended precond rank={pc64_lg.Q.shape[1]}", flush=True)

    m64_lg_specs = [
        ("EFP(N=1) T=100k reg (2.0,1.00)", "efp", dict(N=1, T=100000, gain_c=2.0, gain_beta=1.00, l_lf=5, gamma_mom=0.0, n_inner=1, step_jitter=0.15, post_ramp_adapt=True), False),
        ("EFP(N=1) T=100k slow (0.5,0.75)", "efp", dict(N=1, T=100000, gain_c=0.5, gain_beta=0.75, l_lf=5, gamma_mom=0.0, n_inner=1, step_jitter=0.15, post_ramp_adapt=True), True),
        ("EFP(N=1) T=100k uslow (0.25,0.65)", "efp", dict(N=1, T=100000, gain_c=0.25, gain_beta=0.65, l_lf=5, gamma_mom=0.0, n_inner=1, step_jitter=0.15, post_ramp_adapt=True), False),
        ("PT-EFP(1x16) T=20k reg (2.0,1.00)", "pt", dict(n_cold=1, n_rungs=16, T=20000, gain_c=2.0, gain_beta=1.00, l_lf=4, gamma_mom=0.0, n_inner=2, step_jitter=0.15, adapt_ladder=True), False),
        ("PT-EFP(1x16) T=20k slow (0.5,0.75)", "pt", dict(n_cold=1, n_rungs=16, T=20000, gain_c=0.5, gain_beta=0.75, l_lf=4, gamma_mom=0.0, n_inner=2, step_jitter=0.15, adapt_ladder=True), True),
    ]
    for idx, (lbl, kind, kw, do_2s) in enumerate(m64_lg_specs):
        if kind == "efp":
            res = run_efp_ghmc(m64_lg, pc64_lg, lam=1792.0, init_mode="prior", seed=10 + idx, **kw)
        else:
            res = run_pt_efp_ghmc(m64_lg, pc64_lg, lam=1792.0, init_mode="prior", seed=10 + idx, **kw)
        ev_c = evaluate_mixture_predictions(ds64_lg.y_test, res.f_test_draws, res.sigma_draws, method=lbl)
        extra: Dict[str, Any] = {}
        if do_2s:
            if kind == "efp":
                res_b = run_efp_ghmc(m64_lg, pc64_lg, lam=1792.0, init_mode="bayes", bayes_init_zetas=r_tb64_lg.zeta_draws, seed=50 + idx, **kw)
            else:
                res_b = run_pt_efp_ghmc(m64_lg, pc64_lg, lam=1792.0, init_mode="bayes", bayes_init_zetas=r_tb64_lg.zeta_draws, seed=50 + idx, **kw)
            ev_b = evaluate_mixture_predictions(ds64_lg.y_test, res_b.f_test_draws, res_b.sigma_draws)
            extra["two_start_DL"] = bregman_d_l(res.z_bar, res_b.z_bar)
            extra["two_start_corr"] = float(np.corrcoef(res.z_bar.ravel(), res_b.z_bar.ravel())[0, 1])
            extra["bayes_init_nll"] = ev_b.nll
        cert = certify_deo_nrpt(
            m64_lg, pc64_lg, res.z_bar, lam=1792.0, n_ladders=4, n_rungs=32,
            n_adapt=600, n_keep=1500, l_lf=5, gamma_mom=0.0, n_inner=2, step_jitter=0.15,
            seed=200 + idx, target_name=lbl,
        )
        ev_f = evaluate_mixture_predictions(ds64_lg.y_test, cert.f_test_draws, cert.sigma_draws)
        rec = _pack_record(lbl, kind, 64, "large_n28672_lam1792", res, ev_c, cert, ev_f, extra)
        summary["m64_large_n"].append(rec)
        _print_rec(rec)
        _save()

    # 1B. M=64 Small-n (S=4, n=1,792, lam=1,792)
    ds64_sm = build_dataset(scenario="2A", s_train=4, sigma=0.020)
    m64_sm = build_model(ds64_sm, M=64)
    pc64_sm = build_subspace_precond(m64_sm, K_max=28, max_rank=256, eig_thresh=0.25, precond_mode="blended")
    r_b64_sm = run_bayes_inf_ghmc(m64_sm, pc64_sm, lam_scale=1.0, n_chains=8, n_warmup=1000, n_keep=1200, seed=2)
    print(f"\n[M64 Small-n] n={ds64_sm.n_train}, lam=1792, blended precond rank={pc64_sm.Q.shape[1]}", flush=True)

    m64_sm_specs = [
        ("PT-EFP(1x16) T=20k reg (2.0,1.00)", "pt", dict(n_cold=1, n_rungs=16, T=20000, gain_c=2.0, gain_beta=1.00, l_lf=4, gamma_mom=0.0, n_inner=2, step_jitter=0.15, adapt_ladder=True), False),
        ("PT-EFP(1x16) T=20k slow (0.5,0.75)", "pt", dict(n_cold=1, n_rungs=16, T=20000, gain_c=0.5, gain_beta=0.75, l_lf=4, gamma_mom=0.0, n_inner=2, step_jitter=0.15, adapt_ladder=True), True),
    ]
    for idx, (lbl, kind, kw, do_2s) in enumerate(m64_sm_specs):
        res = run_pt_efp_ghmc(m64_sm, pc64_sm, lam=1792.0, init_mode="prior", seed=30 + idx, **kw)
        ev_c = evaluate_mixture_predictions(ds64_sm.y_test, res.f_test_draws, res.sigma_draws, method=lbl)
        extra = {}
        if do_2s:
            res_b = run_pt_efp_ghmc(m64_sm, pc64_sm, lam=1792.0, init_mode="bayes", bayes_init_zetas=r_b64_sm.zeta_draws, seed=70 + idx, **kw)
            ev_b = evaluate_mixture_predictions(ds64_sm.y_test, res_b.f_test_draws, res_b.sigma_draws)
            extra["two_start_DL"] = bregman_d_l(res.z_bar, res_b.z_bar)
            extra["two_start_corr"] = float(np.corrcoef(res.z_bar.ravel(), res_b.z_bar.ravel())[0, 1])
            extra["bayes_init_nll"] = ev_b.nll
        cert = certify_deo_nrpt(
            m64_sm, pc64_sm, res.z_bar, lam=1792.0, n_ladders=4, n_rungs=32,
            n_adapt=600, n_keep=1500, l_lf=5, gamma_mom=0.0, n_inner=2, step_jitter=0.15,
            seed=250 + idx, target_name=lbl,
        )
        ev_f = evaluate_mixture_predictions(ds64_sm.y_test, cert.f_test_draws, cert.sigma_draws)
        rec = _pack_record(lbl, kind, 64, "small_n1792_lam1792", res, ev_c, cert, ev_f, extra)
        summary["m64_small_n"].append(rec)
        _print_rec(rec)
        _save()

    # =========================================================================
    # STAGE 2: Synthetic M = 512 (p_theta = 262,144) — Large-n (n=28,672, lam=1,792)
    # =========================================================================
    print("\n================================================================================", flush=True)
    print("STAGE 2: SYNTHETIC M = 512 (p_theta = 262,144) LARGE-n N = 1 STUDY", flush=True)
    print("================================================================================", flush=True)

    ds512_lg = build_dataset(scenario="2A", s_train=64, sigma=0.020)
    m512_lg = build_model(ds512_lg, M=512, fast_f32_ops=True)
    pc512_lg = build_subspace_precond(m512_lg, K_max=28, max_rank=256, eig_thresh=0.25, precond_mode="blended")
    print(f"[M512 Large-n] n={ds512_lg.n_train}, lam=1792, blended precond rank={pc512_lg.Q.shape[1]}", flush=True)

    m512_lg_specs = [
        ("EFP(N=1) T=100k reg (2.0,1.00)", "efp", dict(N=1, T=100000, gain_c=2.0, gain_beta=1.00, l_lf=5, gamma_mom=0.0, n_inner=1, step_jitter=0.15, post_ramp_adapt=True)),
        ("EFP(N=1) T=100k slow (0.5,0.75)", "efp", dict(N=1, T=100000, gain_c=0.5, gain_beta=0.75, l_lf=5, gamma_mom=0.0, n_inner=1, step_jitter=0.15, post_ramp_adapt=True)),
        ("PT-EFP(1x16) T=20k reg (2.0,1.00)", "pt", dict(n_cold=1, n_rungs=16, T=20000, gain_c=2.0, gain_beta=1.00, l_lf=3, gamma_mom=0.0, n_inner=1, step_jitter=0.15, adapt_ladder=True)),
        ("PT-EFP(1x16) T=20k slow (0.5,0.75)", "pt", dict(n_cold=1, n_rungs=16, T=20000, gain_c=0.5, gain_beta=0.75, l_lf=3, gamma_mom=0.0, n_inner=1, step_jitter=0.15, adapt_ladder=True)),
    ]
    npz_lg: Dict[str, np.ndarray] = {}
    for idx, (lbl, kind, kw) in enumerate(m512_lg_specs):
        if kind == "efp":
            res = run_efp_ghmc(m512_lg, pc512_lg, lam=1792.0, init_mode="prior", seed=100 + idx, **kw)
        else:
            res = run_pt_efp_ghmc(m512_lg, pc512_lg, lam=1792.0, init_mode="prior", seed=100 + idx, **kw)
        ev_c = evaluate_mixture_predictions(ds512_lg.y_test, res.f_test_draws, res.sigma_draws, method=lbl)
        cert = certify_deo_nrpt(
            m512_lg, pc512_lg, res.z_bar, lam=1792.0, n_ladders=4, n_rungs=32,
            n_adapt=600, n_keep=1500, l_lf=4, gamma_mom=0.0, n_inner=1, step_jitter=0.15,
            seed=300 + idx, target_name=lbl,
        )
        ev_f = evaluate_mixture_predictions(ds512_lg.y_test, cert.f_test_draws, cert.sigma_draws)
        rec = _pack_record(lbl, kind, 512, "large_n28672_lam1792", res, ev_c, cert, ev_f)
        summary["m512_large_n"].append(rec)
        safe_k = lbl.replace(" ", "_").replace("(", "").replace(")", "").replace("=", "").replace(",", "_").replace(".", "p")
        npz_lg[f"cloud__{safe_k}"] = ev_c.per_obs_logp
        npz_lg[f"frozen__{safe_k}"] = ev_f.per_obs_logp
        _print_rec(rec)
        _save()
    np.savez_compressed(out_dir / "per_obs_n1_m512_large_n.npz", **npz_lg)

    # =========================================================================
    # STAGE 3: Synthetic M = 512 (p_theta = 262,144) — Small-n (n=1,792, lam=1,792)
    # =========================================================================
    print("\n================================================================================", flush=True)
    print("STAGE 3: SYNTHETIC M = 512 (p_theta = 262,144) SMALL-n N = 1 STUDY", flush=True)
    print("================================================================================", flush=True)

    ds512_sm = build_dataset(scenario="2A", s_train=4, sigma=0.020)
    m512_sm = build_model(ds512_sm, M=512, fast_f32_ops=True)
    pc512_sm = build_subspace_precond(m512_sm, K_max=28, max_rank=256, eig_thresh=0.25, precond_mode="blended")
    print(f"[M512 Small-n] n={ds512_sm.n_train}, lam=1792, blended precond rank={pc512_sm.Q.shape[1]}", flush=True)

    m512_sm_specs = [
        ("PT-EFP(1x16) T=20k reg (2.0,1.00)", "pt", dict(n_cold=1, n_rungs=16, T=20000, gain_c=2.0, gain_beta=1.00, l_lf=3, gamma_mom=0.0, n_inner=1, step_jitter=0.15, adapt_ladder=True)),
        ("PT-EFP(1x16) T=20k slow (0.5,0.75)", "pt", dict(n_cold=1, n_rungs=16, T=20000, gain_c=0.5, gain_beta=0.75, l_lf=3, gamma_mom=0.0, n_inner=1, step_jitter=0.15, adapt_ladder=True)),
    ]
    npz_sm: Dict[str, np.ndarray] = {}
    for idx, (lbl, kind, kw) in enumerate(m512_sm_specs):
        res = run_pt_efp_ghmc(m512_sm, pc512_sm, lam=1792.0, init_mode="prior", seed=120 + idx, **kw)
        ev_c = evaluate_mixture_predictions(ds512_sm.y_test, res.f_test_draws, res.sigma_draws, method=lbl)
        cert = certify_deo_nrpt(
            m512_sm, pc512_sm, res.z_bar, lam=1792.0, n_ladders=4, n_rungs=32,
            n_adapt=600, n_keep=1500, l_lf=4, gamma_mom=0.0, n_inner=1, step_jitter=0.15,
            seed=350 + idx, target_name=lbl,
        )
        ev_f = evaluate_mixture_predictions(ds512_sm.y_test, cert.f_test_draws, cert.sigma_draws)
        rec = _pack_record(lbl, kind, 512, "small_n1792_lam1792", res, ev_c, cert, ev_f)
        summary["m512_small_n"].append(rec)
        safe_k = lbl.replace(" ", "_").replace("(", "").replace(")", "").replace("=", "").replace(",", "_").replace(".", "p")
        npz_sm[f"cloud__{safe_k}"] = ev_c.per_obs_logp
        npz_sm[f"frozen__{safe_k}"] = ev_f.per_obs_logp
        _print_rec(rec)
        _save()
    np.savez_compressed(out_dir / "per_obs_n1_m512_small_n.npz", **npz_sm)

    print(f"\nALL EXTENSIVE N=1 RUNS COMPLETE in {time.perf_counter() - t_all:.1f}s -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
