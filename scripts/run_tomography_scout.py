"""Stage-1 Situational Scout (M = 64, p_theta = 4,096, Seed 0) across BOTH
low-n (n = 1,792, p_theta > n) and large-n (n = 28,672) regimes on:
  - Scenario 2A (Misspecified Sinusoidal Bimodal Motion, sigma = 0.020)
  - Scenario 2B (Well-Specified Static Control, sigma = 0.020)

Tests:
  - Oracle, Bayes, Bayes-LearnSigma
  - GP-Sinogram & PrO-GP (Replica-Gibbs, validated sigma) + EFP-GP-Poisson cross-check
  - EFP-GHMC (N=1, N=8, N=32 prior-start + Bayes-start two-start check) + EFP-Gaussian-Match
  - PS-MCMC (N=8: Joint-HMC-Zeta vanilla, Joint inf-GHMC, Gibbs inf-GHMC; N=1 = Bayes)
  - Full Frozen-Qz Certificates (DEO-NRPT, Prior-Chains, Cloud-Chains) on EFP & PS-MCMC!
"""

from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Any, Dict

import pro_efp.config  # noqa: F401
import numpy as np

from pro_efp.tomography.certify import (
    bregman_d_l,
    certify_deo_nrpt,
    certify_frozen_qz_chains,
)
from pro_efp.tomography.eval import (
    build_gaussian_match_params,
    evaluate_mixture_predictions,
    paired_bootstrap_nll_diff,
    simulate_pit_noise_floor,
)
from pro_efp.tomography.kernels import (
    run_bayes_inf_ghmc,
    run_bayes_learn_sigma,
    run_efp_ghmc,
    run_ps_mcmc_gibbs,
    run_ps_mcmc_joint,
)
from pro_efp.tomography.model import build_dataset, build_model, build_subspace_precond
from pro_efp.tomography.pro_gp import (
    fit_gp_sinogram,
    run_efp_gp_poisson,
    select_and_run_pro_gp,
)


def _ev_dict(ev, extra: Dict[str, Any] | None = None) -> Dict[str, Any]:
    d = {
        "method": ev.method,
        "nll": ev.nll,
        "nll_boundary": ev.nll_boundary,
        "nll_static": ev.nll_static,
        "ece_pit": ev.ece_pit,
        "cov90_central_all": ev.cov90_central_all,
        "cov90_central_boundary": ev.cov90_central_boundary,
        "cov90_central_static": ev.cov90_central_static,
        "cov90_hpd_all": ev.cov90_hpd_all,
        "cov90_hpd_boundary": ev.cov90_hpd_boundary,
        "cov90_hpd_static": ev.cov90_hpd_static,
        "tail1_sr": ev.tail1_surprise_ratio,
    }
    if extra:
        d.update(extra)
    return d


def _cert_dict(cert, ev) -> Dict[str, Any]:
    return {
        "target": cert.target_name,
        "certifier": cert.certifier,
        "lam": cert.lam,
        "gap_plug": cert.gap_plug,
        "gap_split": cert.gap_split,
        "gap_quad": cert.gap_quad,
        "jk_se": cert.jk_se,
        "rhat_logq": cert.rhat_logq,
        "max_rhat_16": cert.max_rhat_16,
        "median_ess_16": cert.median_ess_16,
        "mean_logq": cert.mean_logq,
        "sd_logq": cert.sd_logq,
        "delta_cold": cert.delta_cold,
        "accept_cold": cert.accept_cold,
        "min_swap": cert.min_swap,
        "mean_swap": cert.mean_swap,
        "total_round_trips": cert.total_round_trips,
        "frozen_nll": ev.nll,
        "frozen_nll_boundary": ev.nll_boundary,
        "frozen_ece_pit": ev.ece_pit,
        "frozen_cov90_hpd_all": ev.cov90_hpd_all,
        "frozen_tail1_sr": ev.tail1_surprise_ratio,
        "wall_s": cert.wall_time,
    }


def run_regime_2a(s_train: int, M: int = 64, sigma: float = 0.020, seed: int = 0) -> Dict[str, Any]:
    t_reg = time.perf_counter()
    ds = build_dataset(scenario="2A", s_train=s_train, motion_mode="sinusoidal", sigma=sigma)
    model = build_model(ds, M=M)
    pc = build_subspace_precond(model, K_max=28, max_rank=256, eig_thresh=0.25)
    lam = float(ds.n_train)
    nf_mean, nf_p95 = simulate_pit_noise_floor(ds.n_test)

    print(
        f"\n========================================================================\n"
        f"SCENARIO 2A (Sinusoidal Bimodal, sigma={sigma}) | M={M} (p={model.p_theta}) | "
        f"S_train={s_train} (n={ds.n_train}, p/n={model.p_theta/ds.n_train:.2f})\n"
        f"Precond rank={pc.Q.shape[1]}, max_GN_eig={float(pc.eigvals.max()):.1f}, "
        f"PIT noise floor={nf_mean:.4f} (p95={nf_p95:.4f})\n"
        f"========================================================================",
        flush=True,
    )

    out: Dict[str, Any] = {
        "scenario": "2A",
        "motion_mode": "sinusoidal",
        "sigma": sigma,
        "M": M,
        "p_theta": model.p_theta,
        "s_train": s_train,
        "n_train": ds.n_train,
        "p_over_n": model.p_theta / ds.n_train,
        "precond_rank": int(pc.Q.shape[1]),
        "precond_max_eig": float(pc.eigvals.max()),
        "pit_noise_floor_mean": nf_mean,
        "pit_noise_floor_p95": nf_p95,
        "methods": {},
        "certs": {},
        "two_start": {},
        "paired_vs_bayes": {},
    }
    logp_store: Dict[str, np.ndarray] = {}

    # 1. Oracle
    ev_or = evaluate_mixture_predictions(ds.y_test, ds.oracle_f_test, np.full(len(ds.oracle_f_test), sigma), method="Oracle")
    out["methods"]["Oracle"] = _ev_dict(ev_or)
    logp_store["Oracle"] = ev_or.per_obs_logp
    print(f"[Oracle]          NLL={ev_or.nll:.4f} (bnd={ev_or.nll_boundary:.4f}) ECE={ev_or.ece_pit:.4f} HPD90={ev_or.cov90_hpd_all:.3f}", flush=True)

    # 2. Bayes & Bayes-LearnSigma
    r_bayes = run_bayes_inf_ghmc(model, pc, lam_scale=1.0, n_chains=8, n_warmup=2000, n_keep=3000, seed=seed)
    ev_bayes = evaluate_mixture_predictions(ds.y_test, r_bayes.f_test_draws, r_bayes.sigma_draws, method="Bayes")
    out["methods"]["Bayes"] = _ev_dict(ev_bayes, {"delta": r_bayes.delta_frozen, "acc": r_bayes.accept_tail, "rhat_logp": r_bayes.rhat_logp, "wall_s": r_bayes.wall_time, "grads": r_bayes.grad_evals})
    logp_store["Bayes"] = ev_bayes.per_obs_logp
    print(f"[Bayes]           NLL={ev_bayes.nll:.4f} (bnd={ev_bayes.nll_boundary:.4f}) ECE={ev_bayes.ece_pit:.4f} HPD90={ev_bayes.cov90_hpd_all:.3f} tailSR={ev_bayes.tail1_surprise_ratio:.2f} | d={r_bayes.delta_frozen:.3f} rhat={r_bayes.rhat_logp:.3f} {r_bayes.wall_time:.1f}s", flush=True)

    r_bls = run_bayes_learn_sigma(model, pc, n_chains=8, n_warmup=1500, n_keep=2500, seed=seed + 1)
    ev_bls = evaluate_mixture_predictions(ds.y_test, r_bls.f_test_draws, r_bls.sigma_draws, method="Bayes-LearnSigma")
    out["methods"]["Bayes-LearnSigma"] = _ev_dict(ev_bls, {"sigma_post_mean": float(np.mean(r_bls.sigma_draws)), "delta": r_bls.delta_frozen, "rhat_logp": r_bls.rhat_logp, "wall_s": r_bls.wall_time})
    logp_store["Bayes-LearnSigma"] = ev_bls.per_obs_logp
    print(f"[Bayes-LearnSig]  NLL={ev_bls.nll:.4f} (bnd={ev_bls.nll_boundary:.4f}) ECE={ev_bls.ece_pit:.4f} HPD90={ev_bls.cov90_hpd_all:.3f} | sig={np.mean(r_bls.sigma_draws):.4f} {r_bls.wall_time:.1f}s", flush=True)

    # 3. GP-Sinogram & PrO-GP (+ EFP-GP-Poisson cross-check)
    gp_fit = fit_gp_sinogram(ds)
    ev_gp = evaluate_mixture_predictions(ds.y_test, gp_fit.mu_test[None, :], gp_fit.std_test[None, :], method="GP-Sinogram")
    out["methods"]["GP-Sinogram"] = _ev_dict(ev_gp, {"sigma_gp": gp_fit.sigma_gp, "amp": gp_fit.amp, "ell_a": gp_fit.ell_a, "ell_r": gp_fit.ell_r, "wall_s": gp_fit.wall_time})
    logp_store["GP-Sinogram"] = ev_gp.per_obs_logp
    print(f"[GP-Sinogram]     NLL={ev_gp.nll:.4f} (bnd={ev_gp.nll_boundary:.4f}) ECE={ev_gp.ece_pit:.4f} HPD90={ev_gp.cov90_hpd_all:.3f} | sig_GP={gp_fit.sigma_gp:.4f} {gp_fit.wall_time:.1f}s", flush=True)

    pro_gp_best, pro_gp_grid = select_and_run_pro_gp(ds, gp_fit, K_p=64, n_burn=200, n_keep=200, seed=seed)
    ev_pgp = evaluate_mixture_predictions(ds.y_test, pro_gp_best.mu_test_draws, pro_gp_best.std_test_draws, method="PrO-GP")
    out["methods"]["PrO-GP"] = _ev_dict(ev_pgp, {"sigma_selected": pro_gp_best.sigma, "val_grid": pro_gp_grid, "wall_s": pro_gp_best.wall_time})
    logp_store["PrO-GP"] = ev_pgp.per_obs_logp
    print(f"[PrO-GP K=64]     NLL={ev_pgp.nll:.4f} (bnd={ev_pgp.nll_boundary:.4f}) ECE={ev_pgp.ece_pit:.4f} HPD90={ev_pgp.cov90_hpd_all:.3f} | sig={pro_gp_best.sigma:.4f} {pro_gp_best.wall_time:.1f}s", flush=True)

    # EFP-GP-Poisson cross-check (Section 2.2 Step 8)
    efp_gp = run_efp_gp_poisson(ds, gp_fit, sigma=pro_gp_best.sigma, N=16, T=1200, seed=seed)
    ev_egp = evaluate_mixture_predictions(ds.y_test, efp_gp.mu_test_draws, efp_gp.std_test_draws, method="EFP-GP-Poisson")
    dl_gp_check = bregman_d_l(pro_gp_best.z_bar, efp_gp.z_bar)
    out["methods"]["EFP-GP-Poisson"] = _ev_dict(ev_egp, {"D_L_vs_PrOGP": dl_gp_check, "wall_s": efp_gp.wall_time})
    print(f"[EFP-GP-Poisson]  NLL={ev_egp.nll:.4f} (bnd={ev_egp.nll_boundary:.4f}) | D_L(PrO-GP, EFP-GP)={dl_gp_check:.3e} {efp_gp.wall_time:.1f}s", flush=True)

    # 4. EFP-GHMC (N=1, N=8, N=32 prior & bayes starts) + Gaussian-Match
    r_efp1 = run_efp_ghmc(model, pc, N=1, T=20000, lam=lam, init_mode="prior", seed=seed + 10)
    ev_efp1 = evaluate_mixture_predictions(ds.y_test, r_efp1.f_test_draws, r_efp1.sigma_draws, method="EFP-GHMC(N=1)")
    out["methods"]["EFP-GHMC(N=1)"] = _ev_dict(ev_efp1, {"N": 1, "T": r_efp1.T, "delta": r_efp1.delta_frozen, "acc": r_efp1.accept_tail, "min_z": r_efp1.min_z_bar, "floored": r_efp1.n_floored_z_bar, "wall_s": r_efp1.wall_time, "grads": r_efp1.grad_evals})
    logp_store["EFP-GHMC(N=1)"] = ev_efp1.per_obs_logp
    print(f"[EFP-GHMC N=1]    NLL={ev_efp1.nll:.4f} (bnd={ev_efp1.nll_boundary:.4f}) ECE={ev_efp1.ece_pit:.4f} HPD90={ev_efp1.cov90_hpd_all:.3f} | d={r_efp1.delta_frozen:.3f} min_z={r_efp1.min_z_bar:.2e} {r_efp1.wall_time:.1f}s", flush=True)

    r_efp8 = run_efp_ghmc(model, pc, N=8, T=15000, lam=lam, init_mode="prior", seed=seed + 20)
    ev_efp8 = evaluate_mixture_predictions(ds.y_test, r_efp8.f_test_draws, r_efp8.sigma_draws, method="EFP-GHMC(N=8)")
    out["methods"]["EFP-GHMC(N=8)"] = _ev_dict(ev_efp8, {"N": 8, "T": r_efp8.T, "delta": r_efp8.delta_frozen, "acc": r_efp8.accept_tail, "min_z": r_efp8.min_z_bar, "floored": r_efp8.n_floored_z_bar, "wall_s": r_efp8.wall_time, "grads": r_efp8.grad_evals})
    logp_store["EFP-GHMC(N=8)"] = ev_efp8.per_obs_logp
    print(f"[EFP-GHMC N=8]    NLL={ev_efp8.nll:.4f} (bnd={ev_efp8.nll_boundary:.4f}) ECE={ev_efp8.ece_pit:.4f} HPD90={ev_efp8.cov90_hpd_all:.3f} | d={r_efp8.delta_frozen:.3f} min_z={r_efp8.min_z_bar:.2e} {r_efp8.wall_time:.1f}s", flush=True)

    r_efp32_pr = run_efp_ghmc(model, pc, N=32, T=15000, lam=lam, init_mode="prior", seed=seed + 30)
    ev_efp32 = evaluate_mixture_predictions(ds.y_test, r_efp32_pr.f_test_draws, r_efp32_pr.sigma_draws, method="EFP-GHMC(N=32)")
    out["methods"]["EFP-GHMC(N=32)"] = _ev_dict(ev_efp32, {"N": 32, "T": r_efp32_pr.T, "delta": r_efp32_pr.delta_frozen, "acc": r_efp32_pr.accept_tail, "min_z": r_efp32_pr.min_z_bar, "floored": r_efp32_pr.n_floored_z_bar, "wall_s": r_efp32_pr.wall_time, "grads": r_efp32_pr.grad_evals})
    logp_store["EFP-GHMC(N=32)"] = ev_efp32.per_obs_logp
    print(f"[EFP-GHMC N=32]   NLL={ev_efp32.nll:.4f} (bnd={ev_efp32.nll_boundary:.4f}) ECE={ev_efp32.ece_pit:.4f} HPD90={ev_efp32.cov90_hpd_all:.3f} | d={r_efp32_pr.delta_frozen:.3f} min_z={r_efp32_pr.min_z_bar:.2e} {r_efp32_pr.wall_time:.1f}s", flush=True)

    # EFP-Gaussian-Match diagnostic
    gm_mu, gm_sig = build_gaussian_match_params(r_efp32_pr.f_test_draws, r_efp32_pr.sigma_draws)
    ev_gm = evaluate_mixture_predictions(ds.y_test, gm_mu, gm_sig, method="EFP-Gaussian-Match")
    out["methods"]["EFP-Gaussian-Match"] = _ev_dict(ev_gm)
    logp_store["EFP-Gaussian-Match"] = ev_gm.per_obs_logp
    print(f"[EFP-GaussMatch]  NLL={ev_gm.nll:.4f} (bnd={ev_gm.nll_boundary:.4f}) ECE={ev_gm.ece_pit:.4f} HPD90={ev_gm.cov90_hpd_all:.3f} | vs EFP={ev_gm.nll - ev_efp32.nll:+.4f}", flush=True)

    # Two-start check (Bayes init)
    r_efp32_by = run_efp_ghmc(model, pc, N=32, T=15000, lam=lam, init_mode="bayes", bayes_init_zetas=r_bayes.zeta_draws, seed=seed + 31)
    ev_efp32_by = evaluate_mixture_predictions(ds.y_test, r_efp32_by.f_test_draws, r_efp32_by.sigma_draws, method="EFP-GHMC(N=32,BayesInit)")
    dl_pb = bregman_d_l(r_efp32_pr.z_bar, r_efp32_by.z_bar)
    dl_bp = bregman_d_l(r_efp32_by.z_bar, r_efp32_pr.z_bar)
    corr_pb = float(np.corrcoef(r_efp32_pr.z_bar.ravel(), r_efp32_by.z_bar.ravel())[0, 1])
    out["two_start"] = {
        "D_L_prior_vs_bayes": dl_pb,
        "D_L_bayes_vs_prior": dl_bp,
        "corr": corr_pb,
        "bayes_init_nll": ev_efp32_by.nll,
        "pass_2e-3": bool(max(dl_pb, dl_bp) < 2e-3),
    }
    print(f"[Two-Start N=32]  D_L(pr,by)={dl_pb:.3e}, D_L(by,pr)={dl_bp:.3e}, corr={corr_pb:.6f}, BayesInit NLL={ev_efp32_by.nll:.4f}", flush=True)

    # 5. PS-MCMC (N=8: Vanilla Joint-HMC-Zeta, Upgraded Joint inf-GHMC, Upgraded Gibbs inf-GHMC)
    r_ps_van = run_ps_mcmc_joint(model, pc, N=8, T=15000, lam=lam, use_exact_prior_split=False, seed=seed + 40)
    ev_ps_van = evaluate_mixture_predictions(ds.y_test, r_ps_van.f_test_draws, r_ps_van.sigma_draws, method="PS-MCMC-Joint-HMC-Zeta(N=8)")
    out["methods"]["PS-MCMC-Joint-HMC-Zeta(N=8)"] = _ev_dict(ev_ps_van, {"N": 8, "T": r_ps_van.T, "delta": r_ps_van.delta_frozen, "acc": r_ps_van.accept_tail, "min_z": r_ps_van.min_z_bar, "wall_s": r_ps_van.wall_time, "grads": r_ps_van.grad_evals})
    logp_store["PS-MCMC-Joint-HMC-Zeta(N=8)"] = ev_ps_van.per_obs_logp
    print(f"[PS-Joint-HMC N8] NLL={ev_ps_van.nll:.4f} (bnd={ev_ps_van.nll_boundary:.4f}) ECE={ev_ps_van.ece_pit:.4f} HPD90={ev_ps_van.cov90_hpd_all:.3f} | d={r_ps_van.delta_frozen:.4f} {r_ps_van.wall_time:.1f}s", flush=True)

    r_ps_jnt = run_ps_mcmc_joint(model, pc, N=8, T=15000, lam=lam, use_exact_prior_split=True, seed=seed + 41)
    ev_ps_jnt = evaluate_mixture_predictions(ds.y_test, r_ps_jnt.f_test_draws, r_ps_jnt.sigma_draws, method="PS-MCMC-Joint(N=8)")
    out["methods"]["PS-MCMC-Joint(N=8)"] = _ev_dict(ev_ps_jnt, {"N": 8, "T": r_ps_jnt.T, "delta": r_ps_jnt.delta_frozen, "acc": r_ps_jnt.accept_tail, "min_z": r_ps_jnt.min_z_bar, "wall_s": r_ps_jnt.wall_time, "grads": r_ps_jnt.grad_evals})
    logp_store["PS-MCMC-Joint(N=8)"] = ev_ps_jnt.per_obs_logp
    print(f"[PS-Joint N=8]    NLL={ev_ps_jnt.nll:.4f} (bnd={ev_ps_jnt.nll_boundary:.4f}) ECE={ev_ps_jnt.ece_pit:.4f} HPD90={ev_ps_jnt.cov90_hpd_all:.3f} | d={r_ps_jnt.delta_frozen:.4f} {r_ps_jnt.wall_time:.1f}s", flush=True)

    r_ps_gbs = run_ps_mcmc_gibbs(model, pc, N=8, T=8000, lam=lam, seed=seed + 42)
    ev_ps_gbs = evaluate_mixture_predictions(ds.y_test, r_ps_gbs.f_test_draws, r_ps_gbs.sigma_draws, method="PS-MCMC-Gibbs(N=8)")
    out["methods"]["PS-MCMC-Gibbs(N=8)"] = _ev_dict(ev_ps_gbs, {"N": 8, "T": r_ps_gbs.T, "delta": r_ps_gbs.delta_frozen, "acc": r_ps_gbs.accept_tail, "min_z": r_ps_gbs.min_z_bar, "wall_s": r_ps_gbs.wall_time, "grads": r_ps_gbs.grad_evals})
    logp_store["PS-MCMC-Gibbs(N=8)"] = ev_ps_gbs.per_obs_logp
    print(f"[PS-Gibbs N=8]    NLL={ev_ps_gbs.nll:.4f} (bnd={ev_ps_gbs.nll_boundary:.4f}) ECE={ev_ps_gbs.ece_pit:.4f} HPD90={ev_ps_gbs.cov90_hpd_all:.3f} | d={r_ps_gbs.delta_frozen:.4f} {r_ps_gbs.wall_time:.1f}s", flush=True)

    # 6. Frozen-Qz Certificates (Prior-Chains, Cloud-Chains, DEO-NRPT) on EFP & PS-MCMC!
    n_rungs = 32 if s_train <= 16 else 48
    cert_targets = [
        ("EFP-GHMC(N=32)", r_efp32_pr.z_bar, r_efp32_pr.bank_final),
        ("EFP-GHMC(N=8)", r_efp8.z_bar, r_efp8.bank_final),
        ("PS-MCMC-Joint(N=8)", r_ps_jnt.z_bar, r_ps_jnt.bank_final),
        ("PS-MCMC-Gibbs(N=8)", r_ps_gbs.z_bar, r_ps_gbs.bank_final),
    ]
    print(f"\n--- Frozen-Q_z Certification (n={ds.n_train}, lam={lam:.0f}, DEO-NRPT R={n_rungs}) ---", flush=True)
    for idx_t, (tname, z_t, bank_t) in enumerate(cert_targets):
        out["certs"][tname] = {}
        c_pr = certify_frozen_qz_chains(
            model, pc, z_t, lam=lam, init_mode="prior", n_chains=32, n_warmup=1000, n_keep=800,
            seed=seed + 100 + idx_t * 10, target_name=tname
        )
        ev_pr = evaluate_mixture_predictions(ds.y_test, c_pr.f_test_draws, c_pr.sigma_draws, method=f"{tname}|Prior")
        out["certs"][tname]["Prior-Chains"] = _cert_dict(c_pr, ev_pr)

        c_cl = certify_frozen_qz_chains(
            model, pc, z_t, lam=lam, init_mode="cloud", cloud_bank=bank_t, n_chains=32, n_warmup=1000, n_keep=800,
            seed=seed + 101 + idx_t * 10, target_name=tname
        )
        ev_cl = evaluate_mixture_predictions(ds.y_test, c_cl.f_test_draws, c_cl.sigma_draws, method=f"{tname}|Cloud")
        out["certs"][tname]["Cloud-Chains"] = _cert_dict(c_cl, ev_cl)

        c_nr = certify_deo_nrpt(
            model, pc, z_t, lam=lam, n_ladders=4, n_rungs=n_rungs, n_adapt=600, n_keep=1500,
            seed=seed + 102 + idx_t * 10, target_name=tname
        )
        ev_nr = evaluate_mixture_predictions(ds.y_test, c_nr.f_test_draws, c_nr.sigma_draws, method=f"{tname}|NRPT")
        out["certs"][tname]["DEO-NRPT"] = _cert_dict(c_nr, ev_nr)
        logp_store[f"{tname}|NRPT"] = ev_nr.per_obs_logp

        print(
            f"  [{tname:20s}]\n"
            f"    Prior-Chains : G_split={c_pr.gap_split:.3e} (plug={c_pr.gap_plug:.3e}±{c_pr.jk_se:.1e}, quad={c_pr.gap_quad:.3e}) "
            f"Rhat_lq={c_pr.rhat_logq:.3f} maxR16={c_pr.max_rhat_16:.3f} NLL={ev_pr.nll:.4f} lq={c_pr.mean_logq:.1f}±{c_pr.sd_logq:.1f} ({c_pr.wall_time:.1f}s)\n"
            f"    Cloud-Chains : G_split={c_cl.gap_split:.3e} (plug={c_cl.gap_plug:.3e}±{c_cl.jk_se:.1e}, quad={c_cl.gap_quad:.3e}) "
            f"Rhat_lq={c_cl.rhat_logq:.3f} maxR16={c_cl.max_rhat_16:.3f} NLL={ev_cl.nll:.4f} lq={c_cl.mean_logq:.1f}±{c_cl.sd_logq:.1f} ({c_cl.wall_time:.1f}s)\n"
            f"    DEO-NRPT     : G_split={c_nr.gap_split:.3e} (plug={c_nr.gap_plug:.3e}±{c_nr.jk_se:.1e}, quad={c_nr.gap_quad:.3e}) "
            f"Rhat_lq={c_nr.rhat_logq:.3f} maxR16={c_nr.max_rhat_16:.3f} RTs={c_nr.total_round_trips} swap=[{c_nr.min_swap:.2f},{c_nr.mean_swap:.2f}] NLL={ev_nr.nll:.4f} ({c_nr.wall_time:.1f}s)",
            flush=True,
        )

    # Paired bootstrap diffs vs Bayes and vs EFP-Gaussian-Match
    for mname, lp in logp_store.items():
        if mname != "Bayes":
            out["paired_vs_bayes"][mname] = paired_bootstrap_nll_diff(lp, logp_store["Bayes"])
    out["paired_efp32_vs_gm"] = paired_bootstrap_nll_diff(
        logp_store["EFP-GHMC(N=32)"], logp_store["EFP-Gaussian-Match"]
    )
    out["paired_efp32_vs_progp"] = paired_bootstrap_nll_diff(
        logp_store["EFP-GHMC(N=32)"], logp_store["PrO-GP"]
    )
    out["total_regime_wall_s"] = time.perf_counter() - t_reg
    return out


def run_regime_2b(s_train: int, M: int = 64, sigma: float = 0.020, seed: int = 0) -> Dict[str, Any]:
    ds = build_dataset(scenario="2B", s_train=s_train, motion_mode="static", sigma=sigma)
    model = build_model(ds, M=M)
    pc = build_subspace_precond(model, K_max=28, max_rank=256, eig_thresh=0.25)
    lam = float(ds.n_train)
    print(f"\n=== SCENARIO 2B (Static Control, sigma={sigma}) | M={M} | S_train={s_train} (n={ds.n_train}) ===", flush=True)

    ev_or = evaluate_mixture_predictions(ds.y_test, ds.oracle_f_test, np.full(len(ds.oracle_f_test), sigma), method="Oracle")
    r_b = run_bayes_inf_ghmc(model, pc, lam_scale=1.0, n_chains=8, n_warmup=1500, n_keep=2000, seed=seed)
    ev_b = evaluate_mixture_predictions(ds.y_test, r_b.f_test_draws, r_b.sigma_draws, method="Bayes")
    r_e = run_efp_ghmc(model, pc, N=32, T=8000, lam=lam, init_mode="prior", seed=seed + 30)
    ev_e = evaluate_mixture_predictions(ds.y_test, r_e.f_test_draws, r_e.sigma_draws, method="EFP-GHMC(N=32)")
    gp_fit = fit_gp_sinogram(ds)
    ev_gp = evaluate_mixture_predictions(ds.y_test, gp_fit.mu_test[None, :], gp_fit.std_test[None, :], method="GP-Sinogram")
    print(f"  Oracle={ev_or.nll:.4f} | Bayes={ev_b.nll:.4f} (rhat={r_b.rhat_logp:.3f}) | EFP(N=32)={ev_e.nll:.4f} (d={r_e.delta_frozen:.3f}) | GP={ev_gp.nll:.4f}", flush=True)
    return {
        "scenario": "2B",
        "s_train": s_train,
        "n_train": ds.n_train,
        "Oracle": _ev_dict(ev_or),
        "Bayes": _ev_dict(ev_b, {"rhat_logp": r_b.rhat_logp, "wall_s": r_b.wall_time}),
        "EFP-GHMC(N=32)": _ev_dict(ev_e, {"min_z": r_e.min_z_bar, "wall_s": r_e.wall_time}),
        "GP-Sinogram": _ev_dict(ev_gp),
    }


def main():
    t0 = time.perf_counter()
    out_dir = Path("results/tomography_scout")
    out_dir.mkdir(parents=True, exist_ok=True)

    summary = {"M": 64, "sigma": 0.020, "motion_mode": "sinusoidal", "seed": 0, "runs": {}}
    # 1. Scenario 2A Low-n (n=1,792) and Large-n (n=28,672)
    summary["runs"]["2A_n1792"] = run_regime_2a(s_train=4, M=64, sigma=0.020, seed=0)
    (out_dir / "scout_summary.json").write_text(json.dumps(summary, indent=2))

    summary["runs"]["2A_n28672"] = run_regime_2a(s_train=64, M=64, sigma=0.020, seed=0)
    (out_dir / "scout_summary.json").write_text(json.dumps(summary, indent=2))

    # 2. Scenario 2B Static Control (both n)
    summary["runs"]["2B_n1792"] = run_regime_2b(s_train=4, M=64, sigma=0.020, seed=0)
    summary["runs"]["2B_n28672"] = run_regime_2b(s_train=64, M=64, sigma=0.020, seed=0)
    summary["total_wall_s"] = time.perf_counter() - t0
    (out_dir / "scout_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\nALL SCOUT RUNS COMPLETE in {summary['total_wall_s']:.1f}s -> {out_dir / 'scout_summary.json'}", flush=True)


if __name__ == "__main__":
    main()
