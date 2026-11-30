"""Stage-3 High-Dimensional Continuum Benchmark: M = 512 (p_theta = 262,144, Seed 0)
across BOTH small-n (n = 1,792, p_theta / n = 146.3) and large-n (n = 28,672,
p_theta / n = 9.14, lam_val = 1,792), plus Scenario 2B static control.

Demonstrates continuum mesh invariance of preconditioned EFP-GHMC / PT-EFP and
DEO-NRPT certification up to 262,144 parameters, alongside PS-MCMC comparisons
(N=1 Bayes collapse, vanilla Joint-HMC-Zeta step-size collapse in millions of
dimensions, sequential Gibbs GPU penalty, and certified frozen-Q_z duality gap).
"""

from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Any, Dict, List, Tuple

import pro_efp.config  # noqa: F401
import numpy as np

from pro_efp.tomography.certify import bregman_d_l, certify_deo_nrpt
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
    run_pt_efp_ghmc,
)
from pro_efp.tomography.model import build_dataset, build_model, build_subspace_precond
from pro_efp.tomography.pro_gp import fit_gp_sinogram, select_and_run_pro_gp


def _ev_dict(ev, extra: Dict[str, Any] | None = None) -> Dict[str, Any]:
    d = {
        "method": ev.method,
        "nll": ev.nll,
        "nll_boundary": ev.nll_boundary,
        "nll_static": ev.nll_static,
        "ece_pit": ev.ece_pit,
        "cov90_central_all": ev.cov90_central_all,
        "cov90_hpd_all": ev.cov90_hpd_all,
        "cov90_hpd_boundary": ev.cov90_hpd_boundary,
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
        "delta_cold": cert.delta_cold,
        "accept_cold": cert.accept_cold,
        "min_swap": cert.min_swap,
        "mean_swap": cert.mean_swap,
        "total_round_trips": cert.total_round_trips,
        "frozen_nll": ev.nll,
        "frozen_nll_boundary": ev.nll_boundary,
        "frozen_ece_pit": ev.ece_pit,
        "frozen_cov90_hpd_all": ev.cov90_hpd_all,
        "wall_s": cert.wall_time,
    }


def run_m512_regime(
    tag: str,
    s_train: int,
    lam: float,
    out_dir: Path,
    sigma: float = 0.020,
    seed: int = 0,
    use_pt_efp: bool = False,
) -> Dict[str, Any]:
    t_reg = time.perf_counter()
    M = 512
    ds = build_dataset(scenario="2A", s_train=s_train, motion_mode="sinusoidal", sigma=sigma)
    model = build_model(ds, M=M)
    pc = build_subspace_precond(model, K_max=28, max_rank=256, eig_thresh=0.25)
    lam_ratio = float(lam) / float(ds.n_train)
    nf_mean, nf_p95 = simulate_pit_noise_floor(ds.n_test)

    print(
        f"\n================================================================================\n"
        f"[{tag}] M={M} (p_theta={model.p_theta:,}) | S_train={s_train} (n={ds.n_train:,}, "
        f"p/n={model.p_theta/ds.n_train:.1f}) | lam={lam:.0f} (fast_f32_ops={model.fast_f32_ops})\n"
        f"Precond rank={pc.Q.shape[1]}, max_eig={float(pc.eigvals.max()):.1f}\n"
        f"================================================================================",
        flush=True,
    )

    res: Dict[str, Any] = {
        "tag": tag,
        "M": M,
        "p_theta": model.p_theta,
        "s_train": s_train,
        "n_train": ds.n_train,
        "p_over_n": model.p_theta / ds.n_train,
        "lam": float(lam),
        "sigma": sigma,
        "fast_f32_ops": model.fast_f32_ops,
        "precond_rank": int(pc.Q.shape[1]),
        "precond_max_eig": float(pc.eigvals.max()),
        "pit_noise_floor_mean": nf_mean,
        "methods": {},
        "certs": {},
        "two_start": {},
        "paired_vs_ref": {},
    }
    logp_store: Dict[str, np.ndarray] = {}

    def _rec(k: str, ev, extra=None):
        res["methods"][k] = _ev_dict(ev, extra)
        logp_store[k] = ev.per_obs_logp

    # 1. Oracle
    ev_or = evaluate_mixture_predictions(ds.y_test, ds.oracle_f_test, np.full(len(ds.oracle_f_test), sigma), method="Oracle")
    _rec("Oracle", ev_or)
    print(f"[Oracle]                 NLL={ev_or.nll:.4f} (bnd={ev_or.nll_boundary:.4f}) ECE={ev_or.ece_pit:.4f} HPD90={ev_or.cov90_hpd_all:.3f}", flush=True)

    # 2. Bayes, Tempered-Bayes (if lam < n), Bayes-LearnSigma
    r_b = run_bayes_inf_ghmc(model, pc, lam_scale=1.0, n_chains=8, n_warmup=1500, n_keep=2000, seed=seed)
    ev_b = evaluate_mixture_predictions(ds.y_test, r_b.f_test_draws, r_b.sigma_draws, method="Bayes")
    _rec("Bayes", ev_b, {"delta": r_b.delta_frozen, "rhat": r_b.rhat_logp, "wall_s": r_b.wall_time, "grads": r_b.grad_evals})
    print(f"[Bayes]                  NLL={ev_b.nll:.4f} (bnd={ev_b.nll_boundary:.4f}) ECE={ev_b.ece_pit:.4f} HPD90={ev_b.cov90_hpd_all:.3f} tailSR={ev_b.tail1_surprise_ratio:.2f} | d={r_b.delta_frozen:.3f} rhat={r_b.rhat_logp:.3f} {r_b.wall_time:.1f}s", flush=True)

    if abs(lam_ratio - 1.0) > 1e-6:
        r_tb = run_bayes_inf_ghmc(model, pc, lam_scale=lam_ratio, n_chains=8, n_warmup=1500, n_keep=2000, seed=seed + 2, name="Tempered-Bayes")
        ev_tb = evaluate_mixture_predictions(ds.y_test, r_tb.f_test_draws, r_tb.sigma_draws, method="Tempered-Bayes")
        _rec("Tempered-Bayes", ev_tb, {"delta": r_tb.delta_frozen, "rhat": r_tb.rhat_logp, "wall_s": r_tb.wall_time})
        print(f"[Tempered-Bayes]         NLL={ev_tb.nll:.4f} (bnd={ev_tb.nll_boundary:.4f}) ECE={ev_tb.ece_pit:.4f} | d={r_tb.delta_frozen:.3f} {r_tb.wall_time:.1f}s", flush=True)
        bayes_init_zetas = r_tb.zeta_draws
    else:
        bayes_init_zetas = r_b.zeta_draws

    r_bls = run_bayes_learn_sigma(model, pc, n_chains=8, n_warmup=1000, n_keep=1500, seed=seed + 3)
    ev_bls = evaluate_mixture_predictions(ds.y_test, r_bls.f_test_draws, r_bls.sigma_draws, method="Bayes-LearnSigma")
    _rec("Bayes-LearnSigma", ev_bls, {"sigma_post_mean": float(np.mean(r_bls.sigma_draws)), "wall_s": r_bls.wall_time})
    print(f"[Bayes-LearnSigma]       NLL={ev_bls.nll:.4f} (bnd={ev_bls.nll_boundary:.4f}) ECE={ev_bls.ece_pit:.4f} | sig={np.mean(r_bls.sigma_draws):.4f} {r_bls.wall_time:.1f}s", flush=True)

    # 3. GP-Sinogram & PrO-GP (mesh-independent, fast!)
    gp_fit = fit_gp_sinogram(ds)
    ev_gp = evaluate_mixture_predictions(ds.y_test, gp_fit.mu_test[None, :], gp_fit.std_test[None, :], method="GP-Sinogram")
    _rec("GP-Sinogram", ev_gp, {"sigma_gp": gp_fit.sigma_gp, "wall_s": gp_fit.wall_time})
    pro_gp, _ = select_and_run_pro_gp(ds, gp_fit, K_p=64, n_burn=200, n_keep=200, seed=seed)
    ev_pgp = evaluate_mixture_predictions(ds.y_test, pro_gp.mu_test_draws, pro_gp.std_test_draws, method="PrO-GP")
    _rec("PrO-GP", ev_pgp, {"sigma_selected": pro_gp.sigma, "wall_s": pro_gp.wall_time})
    print(f"[GP-Sinogram / PrO-GP]   GP={ev_gp.nll:.4f} | PrO-GP={ev_pgp.nll:.4f} (bnd={ev_pgp.nll_boundary:.4f}, sig={pro_gp.sigma:.4f})", flush=True)

    cert_queue: List[Tuple[str, np.ndarray]] = []

    # 4. EFP-GHMC (N=1, N=8, and N=32 for large-n) + PT-EFP for small-n
    r_efp1 = run_efp_ghmc(model, pc, N=1, T=10000, lam=lam, init_mode="prior", seed=seed + 10)
    ev_efp1 = evaluate_mixture_predictions(ds.y_test, r_efp1.f_test_draws, r_efp1.sigma_draws, method="EFP-GHMC(N=1)")
    _rec("EFP-GHMC(N=1)", ev_efp1, {"N": 1, "T": 10000, "delta": r_efp1.delta_frozen, "acc": r_efp1.accept_tail, "min_z": r_efp1.min_z_bar, "wall_s": r_efp1.wall_time, "grads": r_efp1.grad_evals})
    print(f"[EFP-GHMC N= 1 T=10k]    NLL={ev_efp1.nll:.4f} (bnd={ev_efp1.nll_boundary:.4f}) ECE={ev_efp1.ece_pit:.4f} HPD90={ev_efp1.cov90_hpd_all:.3f} | d={r_efp1.delta_frozen:.3f} {r_efp1.wall_time:.1f}s", flush=True)

    r_efp8 = run_efp_ghmc(model, pc, N=8, T=10000, lam=lam, init_mode="prior", seed=seed + 20)
    ev_efp8 = evaluate_mixture_predictions(ds.y_test, r_efp8.f_test_draws, r_efp8.sigma_draws, method="EFP-GHMC(N=8)")
    _rec("EFP-GHMC(N=8)", ev_efp8, {"N": 8, "T": 10000, "delta": r_efp8.delta_frozen, "acc": r_efp8.accept_tail, "min_z": r_efp8.min_z_bar, "wall_s": r_efp8.wall_time, "grads": r_efp8.grad_evals})
    print(f"[EFP-GHMC N= 8 T=10k]    NLL={ev_efp8.nll:.4f} (bnd={ev_efp8.nll_boundary:.4f}) ECE={ev_efp8.ece_pit:.4f} HPD90={ev_efp8.cov90_hpd_all:.3f} | d={r_efp8.delta_frozen:.3f} {r_efp8.wall_time:.1f}s", flush=True)

    if use_pt_efp:
        # Small-n separated 4-mode regime: PT-EFP in single-particle space
        r_pt1 = run_pt_efp_ghmc(model, pc, n_cold=1, n_rungs=16, T=8000, lam=lam, init_mode="prior", seed=seed + 30)
        ev_pt1 = evaluate_mixture_predictions(ds.y_test, r_pt1.f_test_draws, r_pt1.sigma_draws, method="PT-EFP(N=1,R=16)")
        _rec("PT-EFP(N=1,R=16)", ev_pt1, {"N_cold": 1, "R": 16, "T": 8000, "delta": r_pt1.delta_frozen, "swap": r_pt1.hop_imh_acc, "wall_s": r_pt1.wall_time, "grads": r_pt1.grad_evals})
        print(f"[PT-EFP N=1xR=16 T=8k]   NLL={ev_pt1.nll:.4f} (bnd={ev_pt1.nll_boundary:.4f}) ECE={ev_pt1.ece_pit:.4f} HPD90={ev_pt1.cov90_hpd_all:.3f} | d={r_pt1.delta_frozen:.3f} sw={r_pt1.hop_imh_acc:.2f} {r_pt1.wall_time:.1f}s", flush=True)
        cert_queue.append(("PT-EFP(N=1,R=16)", r_pt1.z_bar))

        # Two-start check for PT-EFP 1x16 (fast at M=512!)
        r_pt1_by = run_pt_efp_ghmc(model, pc, n_cold=1, n_rungs=16, T=8000, lam=lam, init_mode="bayes", bayes_init_zetas=bayes_init_zetas, seed=seed + 31)
        ev_pt1_by = evaluate_mixture_predictions(ds.y_test, r_pt1_by.f_test_draws, r_pt1_by.sigma_draws, method="PT-EFP(N=1,R=16,BayesInit)")
        dl1 = bregman_d_l(r_pt1.z_bar, r_pt1_by.z_bar)
        corr = float(np.corrcoef(r_pt1.z_bar.ravel(), r_pt1_by.z_bar.ravel())[0, 1])
        res["two_start"]["PT-EFP(N=1,R=16)"] = {"D_L": dl1, "corr": corr, "bayes_init_nll": ev_pt1_by.nll}
        print(f"[Two-Start PT-EFP 1x16]  D_L={dl1:.3e} corr={corr:.6f} BayesInit NLL={ev_pt1_by.nll:.4f}", flush=True)

        gm_mu, gm_sig = build_gaussian_match_params(r_pt1.f_test_draws, r_pt1.sigma_draws)
        ev_gm = evaluate_mixture_predictions(ds.y_test, gm_mu, gm_sig, method="EFP-Gaussian-Match")
        _rec("EFP-Gaussian-Match", ev_gm)
        print(f"[EFP-Gaussian-Match]     NLL={ev_gm.nll:.4f} (bnd={ev_gm.nll_boundary:.4f}) | vs PT-EFP={ev_gm.nll - ev_pt1.nll:+.4f}", flush=True)
        efp_headline = "PT-EFP(N=1,R=16)"
    else:
        # Large-n certified lam_val=1,792 regime: plain EFP-GHMC works with zero tempering!
        r_efp32 = run_efp_ghmc(model, pc, N=32, T=8000, lam=lam, init_mode="prior", seed=seed + 30)
        ev_efp32 = evaluate_mixture_predictions(ds.y_test, r_efp32.f_test_draws, r_efp32.sigma_draws, method="EFP-GHMC(N=32)")
        _rec("EFP-GHMC(N=32)", ev_efp32, {"N": 32, "T": 8000, "delta": r_efp32.delta_frozen, "acc": r_efp32.accept_tail, "min_z": r_efp32.min_z_bar, "wall_s": r_efp32.wall_time, "grads": r_efp32.grad_evals})
        print(f"[EFP-GHMC N=32 T= 8k]    NLL={ev_efp32.nll:.4f} (bnd={ev_efp32.nll_boundary:.4f}) ECE={ev_efp32.ece_pit:.4f} HPD90={ev_efp32.cov90_hpd_all:.3f} | d={r_efp32.delta_frozen:.3f} {r_efp32.wall_time:.1f}s", flush=True)

        r_efp8_by = run_efp_ghmc(model, pc, N=8, T=10000, lam=lam, init_mode="bayes", bayes_init_zetas=bayes_init_zetas, seed=seed + 21)
        ev_efp8_by = evaluate_mixture_predictions(ds.y_test, r_efp8_by.f_test_draws, r_efp8_by.sigma_draws, method="EFP-GHMC(N=8,BayesInit)")
        dl1 = bregman_d_l(r_efp8.z_bar, r_efp8_by.z_bar)
        corr = float(np.corrcoef(r_efp8.z_bar.ravel(), r_efp8_by.z_bar.ravel())[0, 1])
        res["two_start"]["EFP-GHMC(N=8)"] = {"D_L": dl1, "corr": corr, "bayes_init_nll": ev_efp8_by.nll}
        print(f"[Two-Start EFP N=8]      D_L={dl1:.3e} corr={corr:.6f} BayesInit NLL={ev_efp8_by.nll:.4f}", flush=True)

        gm_mu, gm_sig = build_gaussian_match_params(r_efp32.f_test_draws, r_efp32.sigma_draws)
        ev_gm = evaluate_mixture_predictions(ds.y_test, gm_mu, gm_sig, method="EFP-Gaussian-Match")
        _rec("EFP-Gaussian-Match", ev_gm)
        print(f"[EFP-Gaussian-Match]     NLL={ev_gm.nll:.4f} (bnd={ev_gm.nll_boundary:.4f}) | vs EFP32={ev_gm.nll - ev_efp32.nll:+.4f}", flush=True)

        cert_queue.append(("EFP-GHMC(N=1)", r_efp1.z_bar))
        cert_queue.append(("EFP-GHMC(N=8)", r_efp8.z_bar))
        cert_queue.append(("EFP-GHMC(N=32)", r_efp32.z_bar))
        efp_headline = "EFP-GHMC(N=32)"

    # 5. PS-MCMC at M=512 (p_theta = 262,144): N=1 (=Bayes/Temp-Bayes), N=8 (Vanilla, Joint, Gibbs), N=32 (Joint)
    r_ps1 = run_ps_mcmc_joint(model, pc, N=1, T=10000, lam=lam, use_exact_prior_split=True, seed=seed + 40, name="PS-MCMC(N=1)")
    ev_ps1 = evaluate_mixture_predictions(ds.y_test, r_ps1.f_test_draws, r_ps1.sigma_draws, method="PS-MCMC(N=1)")
    _rec("PS-MCMC(N=1)", ev_ps1, {"N": 1, "T": 10000, "delta": r_ps1.delta_frozen, "wall_s": r_ps1.wall_time, "grads": r_ps1.grad_evals})
    print(f"[PS-MCMC N= 1 (=Bayes)]  NLL={ev_ps1.nll:.4f} (bnd={ev_ps1.nll_boundary:.4f}) ECE={ev_ps1.ece_pit:.4f} | d={r_ps1.delta_frozen:.3f} {r_ps1.wall_time:.1f}s", flush=True)

    # Vanilla Euclidean Joint HMC on 8 * 262,144 = 2.1M dimensions!
    r_ps_van = run_ps_mcmc_joint(model, pc, N=8, T=10000, lam=lam, use_exact_prior_split=False, seed=seed + 50)
    ev_ps_van = evaluate_mixture_predictions(ds.y_test, r_ps_van.f_test_draws, r_ps_van.sigma_draws, method="PS-MCMC-Joint-HMC-Zeta(N=8)")
    _rec("PS-MCMC-Joint-HMC-Zeta(N=8)", ev_ps_van, {"N": 8, "T": 10000, "delta": r_ps_van.delta_frozen, "acc": r_ps_van.accept_tail, "wall_s": r_ps_van.wall_time, "grads": r_ps_van.grad_evals})
    print(f"[PS-Joint-HMC N=8 (2.1M)] NLL={ev_ps_van.nll:.4f} (bnd={ev_ps_van.nll_boundary:.4f}) ECE={ev_ps_van.ece_pit:.4f} | d={r_ps_van.delta_frozen:.5f} {r_ps_van.wall_time:.1f}s", flush=True)

    # Upgraded Kernel 1: PS-MCMC-Joint (N=8 and N=32)
    r_pj8 = run_ps_mcmc_joint(model, pc, N=8, T=10000, lam=lam, use_exact_prior_split=True, seed=seed + 51)
    ev_pj8 = evaluate_mixture_predictions(ds.y_test, r_pj8.f_test_draws, r_pj8.sigma_draws, method="PS-MCMC-Joint(N=8)")
    _rec("PS-MCMC-Joint(N=8)", ev_pj8, {"N": 8, "T": 10000, "delta": r_pj8.delta_frozen, "acc": r_pj8.accept_tail, "wall_s": r_pj8.wall_time, "grads": r_pj8.grad_evals})
    print(f"[PS-Joint N= 8 T=10k]    NLL={ev_pj8.nll:.4f} (bnd={ev_pj8.nll_boundary:.4f}) ECE={ev_pj8.ece_pit:.4f} | d={r_pj8.delta_frozen:.4f} {r_pj8.wall_time:.1f}s", flush=True)
    cert_queue.append(("PS-MCMC-Joint(N=8)", r_pj8.z_bar))

    # Upgraded Kernel 2: PS-MCMC-Gibbs (N=8, wall-clock matched T=1,500 due to 15x sequential penalty!)
    r_pg8 = run_ps_mcmc_gibbs(model, pc, N=8, T=1500, lam=lam, seed=seed + 52)
    ev_pg8 = evaluate_mixture_predictions(ds.y_test, r_pg8.f_test_draws, r_pg8.sigma_draws, method="PS-MCMC-Gibbs(N=8)")
    _rec("PS-MCMC-Gibbs(N=8)", ev_pg8, {"N": 8, "T": 1500, "delta": r_pg8.delta_frozen, "acc": r_pg8.accept_tail, "wall_s": r_pg8.wall_time, "grads": r_pg8.grad_evals})
    print(f"[PS-Gibbs N= 8 T=1.5k]   NLL={ev_pg8.nll:.4f} (bnd={ev_pg8.nll_boundary:.4f}) ECE={ev_pg8.ece_pit:.4f} | d={r_pg8.delta_frozen:.4f} {r_pg8.wall_time:.1f}s", flush=True)
    cert_queue.append(("PS-MCMC-Gibbs(N=8)", r_pg8.z_bar))

    if not use_pt_efp:
        # N=32 Joint on 8.39M dimensions (directly matched with EFP-GHMC N=32!)
        r_pj32 = run_ps_mcmc_joint(model, pc, N=32, T=8000, lam=lam, use_exact_prior_split=True, seed=seed + 61)
        ev_pj32 = evaluate_mixture_predictions(ds.y_test, r_pj32.f_test_draws, r_pj32.sigma_draws, method="PS-MCMC-Joint(N=32)")
        _rec("PS-MCMC-Joint(N=32)", ev_pj32, {"N": 32, "T": 8000, "delta": r_pj32.delta_frozen, "acc": r_pj32.accept_tail, "wall_s": r_pj32.wall_time, "grads": r_pj32.grad_evals})
        print(f"[PS-Joint N=32 T= 8k]    NLL={ev_pj32.nll:.4f} (bnd={ev_pj32.nll_boundary:.4f}) ECE={ev_pj32.ece_pit:.4f} | d={r_pj32.delta_frozen:.4f} {r_pj32.wall_time:.1f}s", flush=True)
        cert_queue.append(("PS-MCMC-Joint(N=32)", r_pj32.z_bar))

    # 6. Frozen-Q_z Certification at p_theta = 262,144 (DEO-NRPT 4x32, 600 adapt + 1500 keep)
    print(f"\n--- Frozen-Q_z Certification [{tag}, p_theta=262,144] (DEO-NRPT 4x32, keep=1500) ---", flush=True)
    for idx_c, (tname, z_t) in enumerate(cert_queue):
        c_nr = certify_deo_nrpt(
            model, pc, z_t, lam=lam, n_ladders=4, n_rungs=32, n_adapt=600, n_keep=1500,
            seed=seed + 200 + idx_c * 10, target_name=tname,
        )
        ev_nr = evaluate_mixture_predictions(ds.y_test, c_nr.f_test_draws, c_nr.sigma_draws, method=f"{tname}|NRPT")
        res["certs"][tname] = _cert_dict(c_nr, ev_nr)
        logp_store[f"{tname}|NRPT"] = ev_nr.per_obs_logp
        print(
            f"  [{tname:22s}] NRPT: G_split={c_nr.gap_split:+.3e} (plug={c_nr.gap_plug:.3e}±{c_nr.jk_se:.1e}, quad={c_nr.gap_quad:+.3e}) "
            f"Rhat={c_nr.rhat_logq:.3f} R16={c_nr.max_rhat_16:.3f} RTs={c_nr.total_round_trips:2d} swap=[{c_nr.min_swap:.2f},{c_nr.mean_swap:.2f}] "
            f"NLL={ev_nr.nll:.4f} ({c_nr.wall_time:.1f}s)",
            flush=True,
        )

    # Key paired bootstrap tests
    res["paired_vs_ref"]["headline_vs_Bayes"] = paired_bootstrap_nll_diff(logp_store[efp_headline], logp_store["Bayes"])
    res["paired_vs_ref"]["headline_vs_PrOGP"] = paired_bootstrap_nll_diff(logp_store[efp_headline], logp_store["PrO-GP"])
    res["paired_vs_ref"]["headline_vs_GaussMatch"] = paired_bootstrap_nll_diff(logp_store[efp_headline], logp_store["EFP-Gaussian-Match"])
    res["paired_vs_ref"]["EFP_N1_vs_PS_N1"] = paired_bootstrap_nll_diff(logp_store["EFP-GHMC(N=1)"], logp_store["PS-MCMC(N=1)"])
    res["total_wall_s"] = time.perf_counter() - t_reg

    npz_payload = {
        f"logp__{k.replace('(', '_').replace(')', '').replace('=', '_').replace(',', '_').replace('|', '_').replace('-', '_')}": v
        for k, v in logp_store.items()
    }
    np.savez_compressed(out_dir / f"per_obs_{tag}.npz", **npz_payload)
    return res


def run_m512_static_control(seed: int = 0) -> Dict[str, Any]:
    ds = build_dataset(scenario="2B", s_train=4, motion_mode="static", sigma=0.020)
    model = build_model(ds, M=512)
    pc = build_subspace_precond(model, K_max=28, max_rank=256, eig_thresh=0.25)
    ev_or = evaluate_mixture_predictions(ds.y_test, ds.oracle_f_test, np.full(len(ds.oracle_f_test), 0.020), method="Oracle")
    r_b = run_bayes_inf_ghmc(model, pc, lam_scale=1.0, n_chains=8, n_warmup=1200, n_keep=1500, seed=seed)
    ev_b = evaluate_mixture_predictions(ds.y_test, r_b.f_test_draws, r_b.sigma_draws, method="Bayes")
    r_e = run_efp_ghmc(model, pc, N=8, T=6000, lam=float(ds.n_train), init_mode="prior", seed=seed + 10)
    ev_e = evaluate_mixture_predictions(ds.y_test, r_e.f_test_draws, r_e.sigma_draws, method="EFP-GHMC(N=8)")
    print(f"\n[Static 2B M=512 n=1,792] Oracle={ev_or.nll:.4f} | Bayes={ev_b.nll:.4f} (rhat={r_b.rhat_logp:.3f}) | EFP(N=8)={ev_e.nll:.4f}", flush=True)
    return {"Oracle": _ev_dict(ev_or), "Bayes": _ev_dict(ev_b), "EFP-GHMC(N=8)": _ev_dict(ev_e)}


def main():
    t0 = time.perf_counter()
    out_dir = Path("results/tomography_m512")
    out_dir.mkdir(parents=True, exist_ok=True)
    summary: Dict[str, Any] = {"M": 512, "p_theta": 262144, "sigma": 0.020, "motion_mode": "sinusoidal", "seed": 0, "regimes": {}}

    summary["regimes"]["small_n1792_lam1792"] = run_m512_regime(
        tag="m512_small_n1792_lam1792", s_train=4, lam=1792.0, out_dir=out_dir, use_pt_efp=True
    )
    (out_dir / "m512_benchmark.json").write_text(json.dumps(summary, indent=2))

    summary["regimes"]["large_n28672_lam1792"] = run_m512_regime(
        tag="m512_large_n28672_lam1792", s_train=64, lam=1792.0, out_dir=out_dir, use_pt_efp=False
    )
    (out_dir / "m512_benchmark.json").write_text(json.dumps(summary, indent=2))

    summary["static_2B_n1792"] = run_m512_static_control(seed=0)
    summary["total_wall_s"] = time.perf_counter() - t0
    (out_dir / "m512_benchmark.json").write_text(json.dumps(summary, indent=2))
    print(f"\nALL M=512 (p_theta=262,144) BENCHMARK RUNS COMPLETE in {summary['total_wall_s']:.1f}s -> {out_dir / 'm512_benchmark.json'}", flush=True)


if __name__ == "__main__":
    main()
