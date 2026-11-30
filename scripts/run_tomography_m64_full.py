"""Complete M = 64 (p_theta = 4,096, Seed 0) Stage-1 Benchmark across BOTH
small-n (n = 1,792, p_theta > n) and large-n (n = 28,672) regimes.

Covers:
  - Regime 1 (Small n, p_theta > n): S = 4 (n = 1,792), lam = lam_val = n = 1,792
  - Regime 2 (Large n, certified lam_val): S = 64 (n = 28,672), lam = lam_val = 1,792
  - Regime 3 (Large n, full lam = n): S = 64 (n = 28,672), lam = n = 28,672

Solvers & Baselines:
  - Oracle, Bayes, Tempered-Bayes (at lam_val), Bayes-LearnSigma
  - GP-Sinogram & PrO-GP (K_p = 64, validated sigma)
  - EFP-GHMC (N in {1, 8, 64}) + PT-EFP (single-particle-space tempering) + EFP-Gaussian-Match
  - PS-MCMC (N in {1, 8, 64}; N=1 equals Bayes/Tempered-Bayes):
      * Vanilla PS-MCMC-Joint-HMC-Zeta (Euclidean leapfrog HMC on R^{N M^2})
      * Upgraded PS-MCMC-Joint (preconditioned exact-prior-split inf-GHMC)
      * Upgraded PS-MCMC-Gibbs (single-particle preconditioned inf-GHMC)
  - Frozen-Q_z Certification (DEO-NRPT, Prior-Chains, Cloud-Chains) across N in {1, 8, 64}.
"""

from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Any, Dict, List, Tuple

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


def run_benchmark_regime(
    tag: str,
    s_train: int,
    lam: float,
    out_dir: Path,
    M: int = 64,
    sigma: float = 0.020,
    seed: int = 0,
    run_pt_efp: bool = False,
    pt_rungs: int = 16,
    certify_all: bool = True,
) -> Dict[str, Any]:
    t_reg = time.perf_counter()
    ds = build_dataset(scenario="2A", s_train=s_train, motion_mode="sinusoidal", sigma=sigma)
    model = build_model(ds, M=M)
    pc = build_subspace_precond(model, K_max=28, max_rank=256, eig_thresh=0.25)
    lam_ratio = float(lam) / float(ds.n_train)
    nf_mean, nf_p95 = simulate_pit_noise_floor(ds.n_test)

    print(
        f"\n================================================================================\n"
        f"[{tag}] M={M} (p={model.p_theta}) | S_train={s_train} (n={ds.n_train}, p/n={model.p_theta/ds.n_train:.2f}) | "
        f"lam={lam:.0f} (lam/n={lam_ratio:.4f})\n"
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
        "lam_over_n": lam_ratio,
        "sigma": sigma,
        "pit_noise_floor_mean": nf_mean,
        "pit_noise_floor_p95": nf_p95,
        "methods": {},
        "certs": {},
        "two_start": {},
        "paired_vs_ref": {},
    }
    logp_store: Dict[str, np.ndarray] = {}
    pit_store: Dict[str, np.ndarray] = {}

    def _record(key: str, ev, extra: Dict[str, Any] | None = None):
        res["methods"][key] = _ev_dict(ev, extra)
        logp_store[key] = ev.per_obs_logp
        pit_store[key] = ev.per_obs_pit

    # 1. Oracle
    ev_or = evaluate_mixture_predictions(ds.y_test, ds.oracle_f_test, np.full(len(ds.oracle_f_test), sigma), method="Oracle")
    _record("Oracle", ev_or)
    print(f"[Oracle]                NLL={ev_or.nll:.4f} (bnd={ev_or.nll_boundary:.4f}) ECE={ev_or.ece_pit:.4f} HPD90={ev_or.cov90_hpd_all:.3f}", flush=True)

    # 2. Bayes, Tempered-Bayes (if lam < n), Bayes-LearnSigma
    r_b = run_bayes_inf_ghmc(model, pc, lam_scale=1.0, n_chains=8, n_warmup=2000, n_keep=3000, seed=seed)
    ev_b = evaluate_mixture_predictions(ds.y_test, r_b.f_test_draws, r_b.sigma_draws, method="Bayes")
    _record("Bayes", ev_b, {"delta": r_b.delta_frozen, "rhat": r_b.rhat_logp, "wall_s": r_b.wall_time, "grads": r_b.grad_evals})
    print(f"[Bayes]                 NLL={ev_b.nll:.4f} (bnd={ev_b.nll_boundary:.4f}) ECE={ev_b.ece_pit:.4f} HPD90={ev_b.cov90_hpd_all:.3f} tailSR={ev_b.tail1_surprise_ratio:.2f} | {r_b.wall_time:.1f}s", flush=True)

    if abs(lam_ratio - 1.0) > 1e-6:
        r_tb = run_bayes_inf_ghmc(model, pc, lam_scale=lam_ratio, n_chains=8, n_warmup=2000, n_keep=3000, seed=seed + 2, name="Tempered-Bayes")
        ev_tb = evaluate_mixture_predictions(ds.y_test, r_tb.f_test_draws, r_tb.sigma_draws, method="Tempered-Bayes")
        _record("Tempered-Bayes", ev_tb, {"delta": r_tb.delta_frozen, "rhat": r_tb.rhat_logp, "wall_s": r_tb.wall_time, "grads": r_tb.grad_evals})
        print(f"[Tempered-Bayes]        NLL={ev_tb.nll:.4f} (bnd={ev_tb.nll_boundary:.4f}) ECE={ev_tb.ece_pit:.4f} HPD90={ev_tb.cov90_hpd_all:.3f} tailSR={ev_tb.tail1_surprise_ratio:.2f} | {r_tb.wall_time:.1f}s", flush=True)
        # Note: PS-MCMC at N=1 at this lam equals Tempered-Bayes!
        r_ps1_z = None
        ps1_init_zetas = r_tb.zeta_draws
    else:
        ps1_init_zetas = r_b.zeta_draws

    r_bls = run_bayes_learn_sigma(model, pc, n_chains=8, n_warmup=1500, n_keep=2500, seed=seed + 3)
    ev_bls = evaluate_mixture_predictions(ds.y_test, r_bls.f_test_draws, r_bls.sigma_draws, method="Bayes-LearnSigma")
    _record("Bayes-LearnSigma", ev_bls, {"sigma_post_mean": float(np.mean(r_bls.sigma_draws)), "wall_s": r_bls.wall_time})
    print(f"[Bayes-LearnSigma]      NLL={ev_bls.nll:.4f} (bnd={ev_bls.nll_boundary:.4f}) ECE={ev_bls.ece_pit:.4f} HPD90={ev_bls.cov90_hpd_all:.3f} | sig={np.mean(r_bls.sigma_draws):.4f} {r_bls.wall_time:.1f}s", flush=True)

    # 3. GP-Sinogram & PrO-GP (K_p = 64)
    gp_fit = fit_gp_sinogram(ds)
    ev_gp = evaluate_mixture_predictions(ds.y_test, gp_fit.mu_test[None, :], gp_fit.std_test[None, :], method="GP-Sinogram")
    _record("GP-Sinogram", ev_gp, {"sigma_gp": gp_fit.sigma_gp, "wall_s": gp_fit.wall_time})
    print(f"[GP-Sinogram]           NLL={ev_gp.nll:.4f} (bnd={ev_gp.nll_boundary:.4f}) ECE={ev_gp.ece_pit:.4f} HPD90={ev_gp.cov90_hpd_all:.3f} | sig={gp_fit.sigma_gp:.4f} {gp_fit.wall_time:.1f}s", flush=True)

    pro_gp, pg_grid = select_and_run_pro_gp(ds, gp_fit, K_p=64, n_burn=200, n_keep=200, seed=seed)
    ev_pgp = evaluate_mixture_predictions(ds.y_test, pro_gp.mu_test_draws, pro_gp.std_test_draws, method="PrO-GP")
    _record("PrO-GP", ev_pgp, {"sigma_selected": pro_gp.sigma, "val_grid": pg_grid, "wall_s": pro_gp.wall_time})
    print(f"[PrO-GP K=64]           NLL={ev_pgp.nll:.4f} (bnd={ev_pgp.nll_boundary:.4f}) ECE={ev_pgp.ece_pit:.4f} HPD90={ev_pgp.cov90_hpd_all:.3f} | sig={pro_gp.sigma:.4f} {pro_gp.wall_time:.1f}s", flush=True)

    # 4. EFP-GHMC across N in {1, 8, 64}
    cert_queue: List[Tuple[str, np.ndarray, np.ndarray, bool]] = []  # (name, z_bar, bank, run_chains)

    for N_efp, T_efp, s_off in [(1, 20000, 10), (8, 15000, 20), (64, 10000, 30)]:
        r_e = run_efp_ghmc(model, pc, N=N_efp, T=T_efp, lam=lam, hop_every=0, init_mode="prior", seed=seed + s_off)
        ev_e = evaluate_mixture_predictions(ds.y_test, r_e.f_test_draws, r_e.sigma_draws, method=f"EFP-GHMC(N={N_efp})")
        _record(f"EFP-GHMC(N={N_efp})", ev_e, {
            "N": N_efp, "T": T_efp, "delta": r_e.delta_frozen, "acc": r_e.accept_tail,
            "min_z": r_e.min_z_bar, "floored": r_e.n_floored_z_bar, "wall_s": r_e.wall_time, "grads": r_e.grad_evals,
        })
        print(f"[EFP-GHMC N={N_efp:2d} T={T_efp//1000:2d}k]  NLL={ev_e.nll:.4f} (bnd={ev_e.nll_boundary:.4f}) ECE={ev_e.ece_pit:.4f} HPD90={ev_e.cov90_hpd_all:.3f} | d={r_e.delta_frozen:.3f} min_z={r_e.min_z_bar:.2e} {r_e.wall_time:.1f}s", flush=True)
        cert_queue.append((f"EFP-GHMC(N={N_efp})", r_e.z_bar, r_e.bank_final, N_efp == 64))

        if N_efp == 64:
            # Gaussian-match diagnostic + Two-Start check
            gm_mu, gm_sig = build_gaussian_match_params(r_e.f_test_draws, r_e.sigma_draws)
            ev_gm = evaluate_mixture_predictions(ds.y_test, gm_mu, gm_sig, method="EFP-Gaussian-Match")
            _record("EFP-Gaussian-Match", ev_gm)
            print(f"[EFP-Gaussian-Match]    NLL={ev_gm.nll:.4f} (bnd={ev_gm.nll_boundary:.4f}) ECE={ev_gm.ece_pit:.4f} | vs EFP64={ev_gm.nll - ev_e.nll:+.4f}", flush=True)

            r_e_by = run_efp_ghmc(
                model, pc, N=64, T=10000, lam=lam, hop_every=0, init_mode="bayes",
                bayes_init_zetas=ps1_init_zetas, seed=seed + 31
            )
            ev_e_by = evaluate_mixture_predictions(ds.y_test, r_e_by.f_test_draws, r_e_by.sigma_draws, method="EFP-GHMC(N=64,BayesInit)")
            dl1 = bregman_d_l(r_e.z_bar, r_e_by.z_bar)
            dl2 = bregman_d_l(r_e_by.z_bar, r_e.z_bar)
            corr = float(np.corrcoef(r_e.z_bar.ravel(), r_e_by.z_bar.ravel())[0, 1])
            res["two_start"]["EFP-GHMC(N=64)"] = {"D_L_pr_by": dl1, "D_L_by_pr": dl2, "corr": corr, "bayes_init_nll": ev_e_by.nll}
            print(f"[Two-Start EFP N=64]    D_L(pr,by)={dl1:.3e} D_L(by,pr)={dl2:.3e} corr={corr:.6f} BayesInit NLL={ev_e_by.nll:.4f}", flush=True)

    # 5. Optional PT-EFP (single-particle-space tempering for separated modes / dead-prior rescue)
    if run_pt_efp:
        for n_cold, T_pt, s_off in [(1, 10000, 35), (4, 10000, 36)]:
            r_pt = run_pt_efp_ghmc(model, pc, n_cold=n_cold, n_rungs=pt_rungs, T=T_pt, lam=lam, init_mode="prior", seed=seed + s_off)
            ev_pt = evaluate_mixture_predictions(ds.y_test, r_pt.f_test_draws, r_pt.sigma_draws, method=f"PT-EFP(N={n_cold},R={pt_rungs})")
            _record(f"PT-EFP(N={n_cold},R={pt_rungs})", ev_pt, {
                "N_cold": n_cold, "R": pt_rungs, "T": T_pt, "delta": r_pt.delta_frozen, "swap": r_pt.hop_imh_acc,
                "min_z": r_pt.min_z_bar, "wall_s": r_pt.wall_time, "grads": r_pt.grad_evals,
            })
            print(f"[PT-EFP N={n_cold}xR={pt_rungs} T={T_pt//1000:2d}k] NLL={ev_pt.nll:.4f} (bnd={ev_pt.nll_boundary:.4f}) ECE={ev_pt.ece_pit:.4f} HPD90={ev_pt.cov90_hpd_all:.3f} | d={r_pt.delta_frozen:.3f} sw={r_pt.hop_imh_acc:.2f} {r_pt.wall_time:.1f}s", flush=True)
            cert_queue.append((f"PT-EFP(N={n_cold},R={pt_rungs})", r_pt.z_bar, r_pt.bank_final, n_cold == 4))

            if n_cold == 4:
                r_pt_by = run_pt_efp_ghmc(
                    model, pc, n_cold=4, n_rungs=pt_rungs, T=T_pt, lam=lam,
                    init_mode="bayes", bayes_init_zetas=ps1_init_zetas, seed=seed + 37
                )
                ev_pt_by = evaluate_mixture_predictions(ds.y_test, r_pt_by.f_test_draws, r_pt_by.sigma_draws, method=f"PT-EFP(N=4,R={pt_rungs},BayesInit)")
                dl1 = bregman_d_l(r_pt.z_bar, r_pt_by.z_bar)
                dl2 = bregman_d_l(r_pt_by.z_bar, r_pt.z_bar)
                corr = float(np.corrcoef(r_pt.z_bar.ravel(), r_pt_by.z_bar.ravel())[0, 1])
                res["two_start"][f"PT-EFP(N=4,R={pt_rungs})"] = {"D_L_pr_by": dl1, "D_L_by_pr": dl2, "corr": corr, "bayes_init_nll": ev_pt_by.nll}
                print(f"[Two-Start PT-EFP 4x{pt_rungs}] D_L(pr,by)={dl1:.3e} D_L(by,pr)={dl2:.3e} corr={corr:.6f} BayesInit NLL={ev_pt_by.nll:.4f}", flush=True)

    # 6. PS-MCMC across N in {1, 8, 64} (N=1 via Joint = exact Bayes/Tempered-Bayes)
    r_ps1 = run_ps_mcmc_joint(model, pc, N=1, T=15000, lam=lam, use_exact_prior_split=True, seed=seed + 40, name="PS-MCMC(N=1)")
    ev_ps1 = evaluate_mixture_predictions(ds.y_test, r_ps1.f_test_draws, r_ps1.sigma_draws, method="PS-MCMC(N=1)")
    _record("PS-MCMC(N=1)", ev_ps1, {"N": 1, "T": 15000, "delta": r_ps1.delta_frozen, "acc": r_ps1.accept_tail, "wall_s": r_ps1.wall_time, "grads": r_ps1.grad_evals})
    print(f"[PS-MCMC N= 1 (=Bayes)] NLL={ev_ps1.nll:.4f} (bnd={ev_ps1.nll_boundary:.4f}) ECE={ev_ps1.ece_pit:.4f} HPD90={ev_ps1.cov90_hpd_all:.3f} | d={r_ps1.delta_frozen:.3f} {r_ps1.wall_time:.1f}s", flush=True)
    cert_queue.append(("PS-MCMC(N=1)", r_ps1.z_bar, r_ps1.bank_final, False))

    for N_ps, T_jnt, T_gbs, s_off in [(8, 15000, 15000, 50), (64, 10000, 3000, 60)]:
        # (a) Vanilla McLatchie et al. Euclidean Joint HMC (whitened zeta)
        r_van = run_ps_mcmc_joint(model, pc, N=N_ps, T=T_jnt, lam=lam, use_exact_prior_split=False, seed=seed + s_off)
        ev_van = evaluate_mixture_predictions(ds.y_test, r_van.f_test_draws, r_van.sigma_draws, method=f"PS-MCMC-Joint-HMC-Zeta(N={N_ps})")
        _record(f"PS-MCMC-Joint-HMC-Zeta(N={N_ps})", ev_van, {
            "N": N_ps, "T": T_jnt, "delta": r_van.delta_frozen, "acc": r_van.accept_tail,
            "min_z": r_van.min_z_bar, "wall_s": r_van.wall_time, "grads": r_van.grad_evals,
        })
        print(f"[PS-Joint-HMC N={N_ps:2d}]    NLL={ev_van.nll:.4f} (bnd={ev_van.nll_boundary:.4f}) ECE={ev_van.ece_pit:.4f} HPD90={ev_van.cov90_hpd_all:.3f} | d={r_van.delta_frozen:.4f} {r_van.wall_time:.1f}s", flush=True)

        # (b) Upgraded Kernel 1: Joint preconditioned inf-GHMC
        r_pj = run_ps_mcmc_joint(model, pc, N=N_ps, T=T_jnt, lam=lam, use_exact_prior_split=True, seed=seed + s_off + 1)
        ev_pj = evaluate_mixture_predictions(ds.y_test, r_pj.f_test_draws, r_pj.sigma_draws, method=f"PS-MCMC-Joint(N={N_ps})")
        _record(f"PS-MCMC-Joint(N={N_ps})", ev_pj, {
            "N": N_ps, "T": T_jnt, "delta": r_pj.delta_frozen, "acc": r_pj.accept_tail,
            "min_z": r_pj.min_z_bar, "wall_s": r_pj.wall_time, "grads": r_pj.grad_evals,
        })
        print(f"[PS-Joint N={N_ps:2d} T={T_jnt//1000:2d}k]    NLL={ev_pj.nll:.4f} (bnd={ev_pj.nll_boundary:.4f}) ECE={ev_pj.ece_pit:.4f} HPD90={ev_pj.cov90_hpd_all:.3f} | d={r_pj.delta_frozen:.4f} {r_pj.wall_time:.1f}s", flush=True)
        cert_queue.append((f"PS-MCMC-Joint(N={N_ps})", r_pj.z_bar, r_pj.bank_final, N_ps == 64))

        # (c) Upgraded Kernel 2: Particle-in-Gibbs preconditioned inf-GHMC
        r_pg = run_ps_mcmc_gibbs(model, pc, N=N_ps, T=T_gbs, lam=lam, seed=seed + s_off + 2)
        ev_pg = evaluate_mixture_predictions(ds.y_test, r_pg.f_test_draws, r_pg.sigma_draws, method=f"PS-MCMC-Gibbs(N={N_ps})")
        _record(f"PS-MCMC-Gibbs(N={N_ps})", ev_pg, {
            "N": N_ps, "T": T_gbs, "delta": r_pg.delta_frozen, "acc": r_pg.accept_tail,
            "min_z": r_pg.min_z_bar, "wall_s": r_pg.wall_time, "grads": r_pg.grad_evals,
        })
        print(f"[PS-Gibbs N={N_ps:2d} T={T_gbs//1000:2d}k]    NLL={ev_pg.nll:.4f} (bnd={ev_pg.nll_boundary:.4f}) ECE={ev_pg.ece_pit:.4f} HPD90={ev_pg.cov90_hpd_all:.3f} | d={r_pg.delta_frozen:.4f} {r_pg.wall_time:.1f}s", flush=True)
        cert_queue.append((f"PS-MCMC-Gibbs(N={N_ps})", r_pg.z_bar, r_pg.bank_final, N_ps == 64))

    # 7. Gold-Standard Frozen-Q_z Certification
    if certify_all:
        n_rungs_cert = 32 if lam <= 7168.0 else 48
        n_keep_cert = 2000 if lam <= 7168.0 else 1500
        print(f"\n--- Frozen-Q_z Certification [{tag}] (DEO-NRPT R={n_rungs_cert}, keep={n_keep_cert}) ---", flush=True)
        for idx_c, (tname, z_t, bank_t, do_chains) in enumerate(cert_queue):
            res["certs"][tname] = {}
            c_nr = certify_deo_nrpt(
                model, pc, z_t, lam=lam, n_ladders=4, n_rungs=n_rungs_cert, n_adapt=600, n_keep=n_keep_cert,
                seed=seed + 200 + idx_c * 10, target_name=tname
            )
            ev_nr = evaluate_mixture_predictions(ds.y_test, c_nr.f_test_draws, c_nr.sigma_draws, method=f"{tname}|NRPT")
            res["certs"][tname]["DEO-NRPT"] = _cert_dict(c_nr, ev_nr)
            logp_store[f"{tname}|NRPT"] = ev_nr.per_obs_logp
            print(
                f"  [{tname:24s}] NRPT: G_split={c_nr.gap_split:+.3e} (plug={c_nr.gap_plug:.3e}±{c_nr.jk_se:.1e}, quad={c_nr.gap_quad:+.3e}) "
                f"Rhat={c_nr.rhat_logq:.3f} R16={c_nr.max_rhat_16:.3f} RTs={c_nr.total_round_trips:2d} swap=[{c_nr.min_swap:.2f},{c_nr.mean_swap:.2f}] "
                f"NLL={ev_nr.nll:.4f} ({c_nr.wall_time:.1f}s)",
                flush=True,
            )
            if do_chains:
                c_pr = certify_frozen_qz_chains(
                    model, pc, z_t, lam=lam, init_mode="prior", n_chains=32, n_warmup=1000, n_keep=800,
                    seed=seed + 201 + idx_c * 10, target_name=tname
                )
                ev_pr = evaluate_mixture_predictions(ds.y_test, c_pr.f_test_draws, c_pr.sigma_draws, method=f"{tname}|Prior")
                res["certs"][tname]["Prior-Chains"] = _cert_dict(c_pr, ev_pr)

                c_cl = certify_frozen_qz_chains(
                    model, pc, z_t, lam=lam, init_mode="cloud", cloud_bank=bank_t, n_chains=32, n_warmup=1000, n_keep=800,
                    seed=seed + 202 + idx_c * 10, target_name=tname
                )
                ev_cl = evaluate_mixture_predictions(ds.y_test, c_cl.f_test_draws, c_cl.sigma_draws, method=f"{tname}|Cloud")
                res["certs"][tname]["Cloud-Chains"] = _cert_dict(c_cl, ev_cl)
                print(
                    f"    Prior-Chains: G_split={c_pr.gap_split:+.3e} (±{c_pr.jk_se:.1e}) Rhat={c_pr.rhat_logq:.3f} NLL={ev_pr.nll:.4f} | "
                    f"Cloud-Chains: G_split={c_cl.gap_split:+.3e} (±{c_cl.jk_se:.1e}) Rhat={c_cl.rhat_logq:.3f} NLL={ev_cl.nll:.4f}",
                    flush=True,
                )

    # Save per-observation logp & PIT arrays (.npz) for exact paired bootstrap
    npz_payload = {}
    for k, arr in logp_store.items():
        safe_k = k.replace("(", "_").replace(")", "").replace("=", "_").replace(",", "_").replace("|", "_").replace("-", "_")
        npz_payload[f"logp__{safe_k}"] = arr
    for k, arr in pit_store.items():
        safe_k = k.replace("(", "_").replace(")", "").replace("=", "_").replace(",", "_").replace("|", "_").replace("-", "_")
        npz_payload[f"pit__{safe_k}"] = arr
    np.savez_compressed(out_dir / f"per_obs_{tag}.npz", **npz_payload)

    # Paired bootstrap diffs vs Bayes & vs PrO-GP & vs EFP-Gaussian-Match
    for mname, lp in logp_store.items():
        if mname != "Bayes":
            res["paired_vs_ref"][f"{mname}_vs_Bayes"] = paired_bootstrap_nll_diff(lp, logp_store["Bayes"])
    for efp_key in [k for k in ("PT-EFP(N=4,R=16)", "PT-EFP(N=4,R=24)", "EFP-GHMC(N=64)") if k in logp_store]:
        res["paired_vs_ref"][f"{efp_key}_vs_PrOGP"] = paired_bootstrap_nll_diff(logp_store[efp_key], logp_store["PrO-GP"])
        if "EFP-Gaussian-Match" in logp_store:
            res["paired_vs_ref"][f"{efp_key}_vs_GaussMatch"] = paired_bootstrap_nll_diff(logp_store[efp_key], logp_store["EFP-Gaussian-Match"])
    res["total_wall_s"] = time.perf_counter() - t_reg
    return res


def main():
    t0 = time.perf_counter()
    out_dir = Path("results/tomography_m64")
    out_dir.mkdir(parents=True, exist_ok=True)
    summary: Dict[str, Any] = {"M": 64, "p_theta": 4096, "sigma": 0.020, "motion_mode": "sinusoidal", "seed": 0, "regimes": {}}

    # Regime 1: Small n (S=4, n=1,792, p_theta > n), lam = lam_val = n = 1,792
    summary["regimes"]["small_n1792_lam1792"] = run_benchmark_regime(
        tag="small_n1792_lam1792",
        s_train=4,
        lam=1792.0,
        out_dir=out_dir,
        run_pt_efp=True,
        pt_rungs=16,
        certify_all=True,
    )
    (out_dir / "m64_benchmark.json").write_text(json.dumps(summary, indent=2))

    # Regime 2: Large n (S=64, n=28,672), validation-selected lam_val = 1,792 (fully certifiable!)
    summary["regimes"]["large_n28672_lam1792"] = run_benchmark_regime(
        tag="large_n28672_lam1792",
        s_train=64,
        lam=1792.0,
        out_dir=out_dir,
        run_pt_efp=False,
        certify_all=True,
    )
    (out_dir / "m64_benchmark.json").write_text(json.dumps(summary, indent=2))

    # Regime 3: Large n (S=64, n=28,672), full lam = n = 28,672 (with PT-EFP rescue!)
    summary["regimes"]["large_n28672_lam28672"] = run_benchmark_regime(
        tag="large_n28672_lam28672",
        s_train=64,
        lam=28672.0,
        out_dir=out_dir,
        run_pt_efp=True,
        pt_rungs=24,
        certify_all=False,  # Certify selectively below to save time since lam=28672 is stiff
    )
    summary["total_wall_s"] = time.perf_counter() - t0
    (out_dir / "m64_benchmark.json").write_text(json.dumps(summary, indent=2))
    print(f"\nALL M=64 BENCHMARK REGIMES COMPLETE in {summary['total_wall_s']:.1f}s -> {out_dir / 'm64_benchmark.json'}", flush=True)


if __name__ == "__main__":
    main()
