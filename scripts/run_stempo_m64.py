"""Phase 3 Real-Data Benchmark: STEMPO Dynamic X-Ray Tomography at M = 64 (p_theta = 4,096, Seed 0).

Covers:
  1. Small-n Sparse-Angle Dynamic STEMPO (n = 3,360, p_theta / n = 1.22, all 8 rotations x 6 dirs)
  2. Full Dynamic STEMPO (n = 17,360, p_theta / n = 0.24, Spec §4.4: all 8 rotations x 31 dirs)
  3. Static STEMPO Control (n = 2,170, 1 rotation x 31 dirs)

Includes:
  - Identical-model comparison (nonlinear positive attenuation F = mu0 * W @ exp(theta)):
      Bayes, Bayes-LearnSigma, Bayes-Per-Rotation (time-labeled reference),
      EFP-GHMC (N=1, 8, 64/32 with slow gain decay c=0.5, beta=0.75 + Two-Start + Gaussian-Match),
      PS-MCMC (N=1, Vanilla Joint-HMC-Zeta, Upgraded Joint & Gibbs),
      and DEO-NRPT frozen-Q_z certification.
  - Conjugate nonparametric PrO-GP baselines (Lau et al. 2026):
      (a) Sinogram GP-Sinogram & PrO-GP (Spec §4.5, no W)
      (b) Physics-informed Radon-induced linear GP (`GP-Radon-Linear` & `PrO-GP-Radon`, using exact W C_0 W^T)
      (c) Identical-model `EFP-LinearSigned(N=8)` directly matched to `PrO-GP-Radon` (zero model asymmetry!).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import time
from typing import Any, Dict, List, Sequence, Tuple

import pro_efp.config  # noqa: F401
import numpy as np
from scipy.special import erfc, logsumexp

from pro_efp.tomography.certify import bregman_d_l, certify_deo_nrpt
from pro_efp.tomography.eval import (
    build_gaussian_match_params,
    compute_pit_ece,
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
from pro_efp.tomography.model import build_subspace_precond
from pro_efp.tomography.pro_gp import (
    fit_gp_radon_linear,
    fit_gp_sinogram,
    select_and_run_pro_gp,
)
from pro_efp.tomography.stempo import (
    STEMPO_N_ROTS,
    STEMPO_TRAIN_DIR_IDXS,
    StempoRawData,
    build_stempo_dataset,
    build_stempo_model,
    load_stempo_raw,
)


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


def run_bayes_per_rotation_reference(
    raw: StempoRawData,
    sigma: float,
    mu0: float,
    angle_sign: float,
    train_dir_idxs: Sequence[int],
    M: int = 64,
    seed: int = 0,
) -> Tuple[Dict[str, Any], np.ndarray]:
    """Spec §4.5 time-labeled reference: one Bayes fit per rotation k, scored on test rays of rotation k."""
    t0 = time.perf_counter()
    spec_full = build_stempo_dataset(
        raw, mode="dynamic", sigma=sigma, mu0=mu0, angle_sign=angle_sign, train_dir_idxs=train_dir_idxs
    )
    y_te_all = spec_full.dataset.y_test  # (8, J_test)
    S, J_te = y_te_all.shape
    per_obs_logp = np.empty((S, J_te), dtype=np.float64)
    per_obs_pit = np.empty((S, J_te), dtype=np.float64)
    in_hpd = np.empty((S, J_te), dtype=bool)
    rng = np.random.default_rng(9999)

    for k in range(STEMPO_N_ROTS):
        spec_k = build_stempo_dataset(
            raw,
            mode="dynamic",
            sigma=sigma,
            mu0=mu0,
            angle_sign=angle_sign,
            train_rotations=(k,),
            train_dir_idxs=train_dir_idxs,
        )
        m_k = build_stempo_model(spec_k, M=M, sigma_prior=0.65, forward_mode="linear")
        pc_k = build_subspace_precond(m_k, K_max=28, max_rank=256, eig_thresh=0.25)
        r_k = run_bayes_inf_ghmc(m_k, pc_k, lam_scale=1.0, n_chains=8, n_warmup=1000, n_keep=1200, seed=seed + 3 * k)
        mu = r_k.f_test_draws  # (M_draw, J_te)
        M_d = mu.shape[0]
        log_M = math.log(float(M_d))
        var = sigma * sigma
        log_norm = -0.5 * math.log(2.0 * math.pi * var)
        diff = y_te_all[k : k + 1, :] - mu
        lp = log_norm - 0.5 * (diff * diff) / var
        per_obs_logp[k] = logsumexp(lp, axis=0) - log_M
        per_obs_pit[k] = 0.5 * np.mean(erfc(-diff / (math.sqrt(2.0) * sigma)), axis=0)

        # HPD 90% threshold for rotation k
        n_sim = 1000
        comp_idx = rng.integers(0, M_d, size=(n_sim, J_te))
        col_idx = np.arange(J_te)[None, :]
        y_sim = mu[comp_idx, col_idx] + sigma * rng.normal(size=(n_sim, J_te))
        sim_lp = np.empty((n_sim, J_te), dtype=np.float64)
        for st in range(0, n_sim, 100):
            en = min(n_sim, st + 100)
            dd = y_sim[st:en, None, :] - mu[None, :, :]
            sim_lp[st:en] = logsumexp(log_norm - 0.5 * (dd * dd) / var, axis=1) - log_M
        thresh = np.quantile(sim_lp, 0.10, axis=0)
        in_hpd[k] = per_obs_logp[k] >= thresh

    ray_std = np.std(y_te_all, axis=0)
    bnd = ray_std >= np.quantile(ray_std, 0.75)
    sta = ray_std <= np.quantile(ray_std, 0.25)
    in_central = (per_obs_pit >= 0.05) & (per_obs_pit <= 0.95)
    tail1_sr = float(np.mean((per_obs_pit < 0.005) | (per_obs_pit > 0.995))) / 0.010

    res = {
        "method": "Bayes-Per-Rotation",
        "nll": float(-np.mean(per_obs_logp)),
        "nll_boundary": float(-np.mean(per_obs_logp[:, bnd])),
        "nll_static": float(-np.mean(per_obs_logp[:, sta])),
        "ece_pit": compute_pit_ece(per_obs_pit.ravel()),
        "cov90_central_all": float(np.mean(in_central)),
        "cov90_hpd_all": float(np.mean(in_hpd)),
        "cov90_hpd_boundary": float(np.mean(in_hpd[:, bnd])),
        "tail1_sr": tail1_sr,
        "wall_s": time.perf_counter() - t0,
    }
    return res, per_obs_logp


def run_stempo_dynamic_regime(
    tag: str,
    raw: StempoRawData,
    sigma: float,
    mu0: float,
    angle_sign: float,
    train_dir_idxs: Sequence[int],
    out_dir: Path,
    N_large: int = 32,
    T_efp: int = 16000,
    T_ps: int = 16000,
    T_gibbs: int = 4000,
    pro_gp_kp: int = 32,
    pro_gp_burn: int = 150,
    pro_gp_keep: int = 100,
    seed: int = 0,
) -> Dict[str, Any]:
    t_reg = time.perf_counter()
    M = 64
    spec = build_stempo_dataset(
        raw,
        mode="dynamic",
        sigma=sigma,
        mu0=mu0,
        angle_sign=angle_sign,
        train_dir_idxs=train_dir_idxs,
    )
    ds = spec.dataset
    model = build_stempo_model(spec, M=M, sigma_prior=0.65, forward_mode="linear")
    pc = build_subspace_precond(model, K_max=28, max_rank=256, eig_thresh=0.25)
    lam = float(ds.n_train)
    nf_mean, nf_p95 = simulate_pit_noise_floor(ds.n_test)

    print(
        f"\n================================================================================\n"
        f"[{tag}] STEMPO M={M} (p_theta={model.p_theta:,}) | dirs={len(train_dir_idxs)} x 8 rots "
        f"(n={ds.n_train:,}, p/n={model.p_theta/ds.n_train:.2f}) | lam={lam:.0f} | sig={sigma:.5f}\n"
        f"Precond rank={pc.Q.shape[1]}, max_eig={float(pc.eigvals.max()):.1f}\n"
        f"================================================================================",
        flush=True,
    )

    res: Dict[str, Any] = {
        "tag": tag,
        "M": M,
        "p_theta": model.p_theta,
        "n_train_dirs": len(train_dir_idxs),
        "n_train": ds.n_train,
        "p_over_n": model.p_theta / ds.n_train,
        "lam": lam,
        "sigma": sigma,
        "mu0": mu0,
        "angle_sign": angle_sign,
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

    # 1. Bayes-Per-Rotation (time-labeled reference, Spec §4.5)
    bpr_dict, bpr_logp = run_bayes_per_rotation_reference(
        raw, sigma=sigma, mu0=mu0, angle_sign=angle_sign, train_dir_idxs=train_dir_idxs, M=M, seed=seed + 500
    )
    res["methods"]["Bayes-Per-Rotation"] = bpr_dict
    logp_store["Bayes-Per-Rotation"] = bpr_logp
    print(
        f"[Bayes-Per-Rotation(ref)] NLL={bpr_dict['nll']:.4f} (bnd={bpr_dict['nll_boundary']:.4f}) "
        f"ECE={bpr_dict['ece_pit']:.4f} HPD90={bpr_dict['cov90_hpd_all']:.3f} ({bpr_dict['wall_s']:.1f}s)",
        flush=True,
    )

    # 2. Bayes & Bayes-LearnSigma
    r_b = run_bayes_inf_ghmc(model, pc, lam_scale=1.0, n_chains=8, n_warmup=1500, n_keep=2000, seed=seed)
    ev_b = evaluate_mixture_predictions(ds.y_test, r_b.f_test_draws, r_b.sigma_draws, method="Bayes")
    _rec("Bayes", ev_b, {"delta": r_b.delta_frozen, "rhat": r_b.rhat_logp, "wall_s": r_b.wall_time, "grads": r_b.grad_evals})
    print(
        f"[Bayes]                   NLL={ev_b.nll:.4f} (bnd={ev_b.nll_boundary:.4f}) "
        f"ECE={ev_b.ece_pit:.4f} HPD90={ev_b.cov90_hpd_all:.3f} tailSR={ev_b.tail1_surprise_ratio:.2f} | "
        f"d={r_b.delta_frozen:.3f} rhat={r_b.rhat_logp:.3f} {r_b.wall_time:.1f}s",
        flush=True,
    )

    r_bls = run_bayes_learn_sigma(model, pc, n_chains=8, n_warmup=1200, n_keep=1500, seed=seed + 3)
    ev_bls = evaluate_mixture_predictions(ds.y_test, r_bls.f_test_draws, r_bls.sigma_draws, method="Bayes-LearnSigma")
    _rec("Bayes-LearnSigma", ev_bls, {"sigma_post_mean": float(np.mean(r_bls.sigma_draws)), "wall_s": r_bls.wall_time})
    print(
        f"[Bayes-LearnSigma]        NLL={ev_bls.nll:.4f} (bnd={ev_bls.nll_boundary:.4f}) "
        f"ECE={ev_bls.ece_pit:.4f} | sig={np.mean(r_bls.sigma_draws):.4f} {r_bls.wall_time:.1f}s",
        flush=True,
    )

    # 3a. Sinogram GP-Sinogram & PrO-GP (Spec §4.5, symmetrize=False)
    gp_sino = fit_gp_sinogram(ds, symmetrize=False)
    ev_gps = evaluate_mixture_predictions(ds.y_test, gp_sino.mu_test[None, :], gp_sino.std_test[None, :], method="GP-Sinogram")
    _rec("GP-Sinogram", ev_gps, {"sigma_gp": gp_sino.sigma_gp, "wall_s": gp_sino.wall_time})
    pgp_sino, _ = select_and_run_pro_gp(
        ds, gp_sino, K_p=pro_gp_kp, n_burn=pro_gp_burn, n_keep=pro_gp_keep, seed=seed
    )
    ev_pgps = evaluate_mixture_predictions(ds.y_test, pgp_sino.mu_test_draws, pgp_sino.std_test_draws, method="PrO-GP(Sinogram)")
    _rec("PrO-GP(Sinogram)", ev_pgps, {"sigma_selected": pgp_sino.sigma, "wall_s": pgp_sino.wall_time})
    print(
        f"[GP-Sino / PrO-GP-Sino]   GP={ev_gps.nll:.4f} | PrO-GP={ev_pgps.nll:.4f} "
        f"(bnd={ev_pgps.nll_boundary:.4f}, sig={pgp_sino.sigma:.4f}, {pgp_sino.wall_time:.1f}s)",
        flush=True,
    )

    # 3b. Physics-Informed Linear Radon GP (`GP-Radon-Linear` & `PrO-GP-Radon`) + Identical-Model `EFP-LinearSigned(N=8)`
    model_ls = build_stempo_model(spec, M=M, sigma_prior=0.65, forward_mode="linear_signed")
    gp_rad = fit_gp_radon_linear(model_ls, ds)
    ev_gpr = evaluate_mixture_predictions(ds.y_test, gp_rad.mu_test[None, :], gp_rad.std_test[None, :], method="GP-Radon-Linear")
    _rec("GP-Radon-Linear", ev_gpr, {"sigma_gp": gp_rad.sigma_gp, "wall_s": gp_rad.wall_time})
    pgp_rad, _ = select_and_run_pro_gp(
        ds, gp_rad, K_p=pro_gp_kp, n_burn=pro_gp_burn, n_keep=pro_gp_keep, seed=seed + 7
    )
    ev_pgpr = evaluate_mixture_predictions(ds.y_test, pgp_rad.mu_test_draws, pgp_rad.std_test_draws, method="PrO-GP(Radon)")
    _rec("PrO-GP(Radon)", ev_pgpr, {"sigma_selected": pgp_rad.sigma, "wall_s": pgp_rad.wall_time})
    print(
        f"[GP-Radon / PrO-GP-Radon] GP={ev_gpr.nll:.4f} | PrO-GP={ev_pgpr.nll:.4f} "
        f"(bnd={ev_pgpr.nll_boundary:.4f}, sig={pgp_rad.sigma:.4f}, {pgp_rad.wall_time:.1f}s)",
        flush=True,
    )

    # Exact identical-model EFP-GHMC on `linear_signed` at same sigma = pgp_rad.sigma!
    spec_ls_eq = build_stempo_dataset(
        raw, mode="dynamic", sigma=pgp_rad.sigma, mu0=mu0, angle_sign=angle_sign, train_dir_idxs=train_dir_idxs
    )
    m_ls_eq = build_stempo_model(spec_ls_eq, M=M, sigma_prior=0.65, forward_mode="linear_signed")
    pc_ls_eq = build_subspace_precond(m_ls_eq, K_max=28, max_rank=256, eig_thresh=0.25)
    r_efp_ls = run_efp_ghmc(
        m_ls_eq, pc_ls_eq, N=8, T=T_efp, lam=lam, gain_c=0.5, gain_beta=0.75, init_mode="prior", seed=seed + 19
    )
    ev_efp_ls = evaluate_mixture_predictions(ds.y_test, r_efp_ls.f_test_draws, r_efp_ls.sigma_draws, method="EFP-LinearSigned(N=8)")
    _rec("EFP-LinearSigned(N=8)", ev_efp_ls, {"sigma": pgp_rad.sigma, "delta": r_efp_ls.delta_frozen, "wall_s": r_efp_ls.wall_time})
    print(
        f"[EFP-LinearSigned N=8*]   NLL={ev_efp_ls.nll:.4f} (bnd={ev_efp_ls.nll_boundary:.4f}) "
        f"vs PrO-GP(Radon)={ev_pgpr.nll:.4f} (exact same model, sig={pgp_rad.sigma:.4f}, {r_efp_ls.wall_time:.1f}s)",
        flush=True,
    )

    # 4. EFP-GHMC (N=1, N=8, N=N_large) with winning slow-decay gain schedule (c=0.5, beta=0.75)
    cert_queue: List[Tuple[str, np.ndarray]] = []

    r_e1 = run_efp_ghmc(model, pc, N=1, T=T_efp, lam=lam, gain_c=0.5, gain_beta=0.75, init_mode="prior", seed=seed + 10)
    ev_e1 = evaluate_mixture_predictions(ds.y_test, r_e1.f_test_draws, r_e1.sigma_draws, method="EFP-GHMC(N=1)")
    _rec("EFP-GHMC(N=1)", ev_e1, {"N": 1, "T": T_efp, "delta": r_e1.delta_frozen, "acc": r_e1.accept_tail, "min_z": r_e1.min_z_bar, "wall_s": r_e1.wall_time, "grads": r_e1.grad_evals})
    print(
        f"[EFP-GHMC N= 1 T={T_efp//1000:2d}k]     NLL={ev_e1.nll:.4f} (bnd={ev_e1.nll_boundary:.4f}) "
        f"ECE={ev_e1.ece_pit:.4f} HPD90={ev_e1.cov90_hpd_all:.3f} | d={r_e1.delta_frozen:.3f} min_z={r_e1.min_z_bar:.2e} {r_e1.wall_time:.1f}s",
        flush=True,
    )
    cert_queue.append(("EFP-GHMC(N=1)", r_e1.z_bar))

    r_e8 = run_efp_ghmc(model, pc, N=8, T=T_efp, lam=lam, gain_c=0.5, gain_beta=0.75, init_mode="prior", seed=seed + 20)
    ev_e8 = evaluate_mixture_predictions(ds.y_test, r_e8.f_test_draws, r_e8.sigma_draws, method="EFP-GHMC(N=8)")
    _rec("EFP-GHMC(N=8)", ev_e8, {"N": 8, "T": T_efp, "delta": r_e8.delta_frozen, "acc": r_e8.accept_tail, "min_z": r_e8.min_z_bar, "wall_s": r_e8.wall_time, "grads": r_e8.grad_evals})
    print(
        f"[EFP-GHMC N= 8 T={T_efp//1000:2d}k]     NLL={ev_e8.nll:.4f} (bnd={ev_e8.nll_boundary:.4f}) "
        f"ECE={ev_e8.ece_pit:.4f} HPD90={ev_e8.cov90_hpd_all:.3f} | d={r_e8.delta_frozen:.3f} min_z={r_e8.min_z_bar:.2e} {r_e8.wall_time:.1f}s",
        flush=True,
    )
    cert_queue.append(("EFP-GHMC(N=8)", r_e8.z_bar))

    # Two-Start check for EFP-GHMC(N=8)
    r_e8_by = run_efp_ghmc(
        model, pc, N=8, T=T_efp, lam=lam, gain_c=0.5, gain_beta=0.75,
        init_mode="bayes", bayes_init_zetas=r_b.zeta_draws, seed=seed + 21,
    )
    ev_e8_by = evaluate_mixture_predictions(ds.y_test, r_e8_by.f_test_draws, r_e8_by.sigma_draws, method="EFP-GHMC(N=8,BayesInit)")
    dl8 = bregman_d_l(r_e8.z_bar, r_e8_by.z_bar)
    corr8 = float(np.corrcoef(r_e8.z_bar.ravel(), r_e8_by.z_bar.ravel())[0, 1])
    res["two_start"]["EFP-GHMC(N=8)"] = {"D_L": dl8, "corr": corr8, "bayes_init_nll": ev_e8_by.nll}
    print(f"[Two-Start EFP N=8]       D_L={dl8:.3e} corr={corr8:.6f} BayesInit NLL={ev_e8_by.nll:.4f}", flush=True)

    r_eL = run_efp_ghmc(model, pc, N=N_large, T=T_efp, lam=lam, gain_c=0.5, gain_beta=0.75, init_mode="prior", seed=seed + 30)
    ev_eL = evaluate_mixture_predictions(ds.y_test, r_eL.f_test_draws, r_eL.sigma_draws, method=f"EFP-GHMC(N={N_large})")
    _rec(f"EFP-GHMC(N={N_large})", ev_eL, {"N": N_large, "T": T_efp, "delta": r_eL.delta_frozen, "acc": r_eL.accept_tail, "min_z": r_eL.min_z_bar, "wall_s": r_eL.wall_time, "grads": r_eL.grad_evals})
    print(
        f"[EFP-GHMC N={N_large:2d} T={T_efp//1000:2d}k]     NLL={ev_eL.nll:.4f} (bnd={ev_eL.nll_boundary:.4f}) "
        f"ECE={ev_eL.ece_pit:.4f} HPD90={ev_eL.cov90_hpd_all:.3f} | d={r_eL.delta_frozen:.3f} min_z={r_eL.min_z_bar:.2e} {r_eL.wall_time:.1f}s",
        flush=True,
    )
    cert_queue.append((f"EFP-GHMC(N={N_large})", r_eL.z_bar))

    # Also run single-cold-particle PT-EFP(1x16) to verify multimodal/high-lambda mixing
    r_pt = run_pt_efp_ghmc(model, pc, n_cold=1, n_rungs=16, T=12000, lam=lam, gain_c=0.5, gain_beta=0.75, seed=seed + 35)
    ev_pt = evaluate_mixture_predictions(ds.y_test, r_pt.f_test_draws, r_pt.sigma_draws, method="PT-EFP(N=1,R=16)")
    _rec("PT-EFP(N=1,R=16)", ev_pt, {"N_cold": 1, "R": 16, "T": 12000, "delta": r_pt.delta_frozen, "swap": r_pt.hop_imh_acc, "wall_s": r_pt.wall_time})
    print(
        f"[PT-EFP N=1xR=16 T=12k]   NLL={ev_pt.nll:.4f} (bnd={ev_pt.nll_boundary:.4f}) "
        f"ECE={ev_pt.ece_pit:.4f} HPD90={ev_pt.cov90_hpd_all:.3f} | d={r_pt.delta_frozen:.3f} sw={r_pt.hop_imh_acc:.2f} {r_pt.wall_time:.1f}s",
        flush=True,
    )
    cert_queue.append(("PT-EFP(N=1,R=16)", r_pt.z_bar))

    # EFP-Gaussian-Match diagnostic
    gm_mu, gm_sig = build_gaussian_match_params(r_eL.f_test_draws, r_eL.sigma_draws)
    ev_gm = evaluate_mixture_predictions(ds.y_test, gm_mu, gm_sig, method="EFP-Gaussian-Match")
    _rec("EFP-Gaussian-Match", ev_gm)
    print(f"[EFP-Gaussian-Match]      NLL={ev_gm.nll:.4f} (bnd={ev_gm.nll_boundary:.4f}) | vs EFP({N_large})={ev_gm.nll - ev_eL.nll:+.4f}", flush=True)

    # 5. PS-MCMC (N=1, Vanilla Joint-HMC-Zeta N=8, Upgraded Joint N=8 & N_large, Upgraded Gibbs N=8)
    r_ps1 = run_ps_mcmc_joint(model, pc, N=1, T=T_ps, lam=lam, use_exact_prior_split=True, seed=seed + 40, name="PS-MCMC(N=1)")
    ev_ps1 = evaluate_mixture_predictions(ds.y_test, r_ps1.f_test_draws, r_ps1.sigma_draws, method="PS-MCMC(N=1)")
    _rec("PS-MCMC(N=1)", ev_ps1, {"N": 1, "T": T_ps, "delta": r_ps1.delta_frozen, "wall_s": r_ps1.wall_time, "grads": r_ps1.grad_evals})
    print(
        f"[PS-MCMC N= 1 (=Bayes)]   NLL={ev_ps1.nll:.4f} (bnd={ev_ps1.nll_boundary:.4f}) "
        f"ECE={ev_ps1.ece_pit:.4f} | d={r_ps1.delta_frozen:.3f} {r_ps1.wall_time:.1f}s",
        flush=True,
    )

    r_pvan = run_ps_mcmc_joint(model, pc, N=8, T=T_ps, lam=lam, use_exact_prior_split=False, seed=seed + 50)
    ev_pvan = evaluate_mixture_predictions(ds.y_test, r_pvan.f_test_draws, r_pvan.sigma_draws, method="PS-MCMC-Joint-HMC-Zeta(N=8)")
    _rec("PS-MCMC-Joint-HMC-Zeta(N=8)", ev_pvan, {"N": 8, "T": T_ps, "delta": r_pvan.delta_frozen, "acc": r_pvan.accept_tail, "wall_s": r_pvan.wall_time})
    print(
        f"[PS-Joint-HMC N=8 (van)]  NLL={ev_pvan.nll:.4f} (bnd={ev_pvan.nll_boundary:.4f}) "
        f"ECE={ev_pvan.ece_pit:.4f} | d={r_pvan.delta_frozen:.5f} {r_pvan.wall_time:.1f}s",
        flush=True,
    )

    r_pj8 = run_ps_mcmc_joint(model, pc, N=8, T=T_ps, lam=lam, use_exact_prior_split=True, seed=seed + 51)
    ev_pj8 = evaluate_mixture_predictions(ds.y_test, r_pj8.f_test_draws, r_pj8.sigma_draws, method="PS-MCMC-Joint(N=8)")
    _rec("PS-MCMC-Joint(N=8)", ev_pj8, {"N": 8, "T": T_ps, "delta": r_pj8.delta_frozen, "acc": r_pj8.accept_tail, "wall_s": r_pj8.wall_time})
    print(
        f"[PS-Joint N= 8 T={T_ps//1000:2d}k]     NLL={ev_pj8.nll:.4f} (bnd={ev_pj8.nll_boundary:.4f}) "
        f"ECE={ev_pj8.ece_pit:.4f} | d={r_pj8.delta_frozen:.4f} {r_pj8.wall_time:.1f}s",
        flush=True,
    )
    cert_queue.append(("PS-MCMC-Joint(N=8)", r_pj8.z_bar))

    r_pg8 = run_ps_mcmc_gibbs(model, pc, N=8, T=T_gibbs, lam=lam, seed=seed + 52)
    ev_pg8 = evaluate_mixture_predictions(ds.y_test, r_pg8.f_test_draws, r_pg8.sigma_draws, method="PS-MCMC-Gibbs(N=8)")
    _rec("PS-MCMC-Gibbs(N=8)", ev_pg8, {"N": 8, "T": T_gibbs, "delta": r_pg8.delta_frozen, "acc": r_pg8.accept_tail, "wall_s": r_pg8.wall_time})
    print(
        f"[PS-Gibbs N= 8 T={T_gibbs//1000:2d}k]     NLL={ev_pg8.nll:.4f} (bnd={ev_pg8.nll_boundary:.4f}) "
        f"ECE={ev_pg8.ece_pit:.4f} | d={r_pg8.delta_frozen:.4f} {r_pg8.wall_time:.1f}s",
        flush=True,
    )
    cert_queue.append(("PS-MCMC-Gibbs(N=8)", r_pg8.z_bar))

    r_pjL = run_ps_mcmc_joint(model, pc, N=N_large, T=T_ps, lam=lam, use_exact_prior_split=True, seed=seed + 61)
    ev_pjL = evaluate_mixture_predictions(ds.y_test, r_pjL.f_test_draws, r_pjL.sigma_draws, method=f"PS-MCMC-Joint(N={N_large})")
    _rec(f"PS-MCMC-Joint(N={N_large})", ev_pjL, {"N": N_large, "T": T_ps, "delta": r_pjL.delta_frozen, "acc": r_pjL.accept_tail, "wall_s": r_pjL.wall_time})
    print(
        f"[PS-Joint N={N_large:2d} T={T_ps//1000:2d}k]     NLL={ev_pjL.nll:.4f} (bnd={ev_pjL.nll_boundary:.4f}) "
        f"ECE={ev_pjL.ece_pit:.4f} | d={r_pjL.delta_frozen:.4f} {r_pjL.wall_time:.1f}s",
        flush=True,
    )
    cert_queue.append((f"PS-MCMC-Joint(N={N_large})", r_pjL.z_bar))

    # 6. Frozen-Q_z Certification (DEO-NRPT 4x32)
    print(f"\n--- Frozen-Q_z Certification [{tag}, STEMPO M=64] (DEO-NRPT 4x32, keep=1200) ---", flush=True)
    for idx_c, (tname, z_t) in enumerate(cert_queue):
        c_nr = certify_deo_nrpt(
            model, pc, z_t, lam=lam, n_ladders=4, n_rungs=32, n_adapt=600, n_keep=1200,
            seed=seed + 200 + idx_c * 10, target_name=tname,
        )
        ev_nr = evaluate_mixture_predictions(ds.y_test, c_nr.f_test_draws, c_nr.sigma_draws, method=f"{tname}|NRPT")
        res["certs"][tname] = _cert_dict(c_nr, ev_nr)
        logp_store[f"{tname}|NRPT"] = ev_nr.per_obs_logp
        print(
            f"  [{tname:22s}] NRPT: G_split={c_nr.gap_split:+.3e} (plug={c_nr.gap_plug:.3e}±{c_nr.jk_se:.1e}) "
            f"Rhat={c_nr.rhat_logq:.3f} R16={c_nr.max_rhat_16:.3f} RTs={c_nr.total_round_trips:2d} "
            f"swap=[{c_nr.min_swap:.2f},{c_nr.mean_swap:.2f}] NLL={ev_nr.nll:.4f} ({c_nr.wall_time:.1f}s)",
            flush=True,
        )

    # Paired bootstrap comparisons
    efp_head = f"EFP-GHMC(N={N_large})"
    res["paired_vs_ref"]["headline_vs_Bayes"] = paired_bootstrap_nll_diff(logp_store[efp_head], logp_store["Bayes"])
    res["paired_vs_ref"]["headline_vs_BayesLearnSigma"] = paired_bootstrap_nll_diff(logp_store[efp_head], logp_store["Bayes-LearnSigma"])
    res["paired_vs_ref"]["headline_vs_PrOGP_Sino"] = paired_bootstrap_nll_diff(logp_store[efp_head], logp_store["PrO-GP(Sinogram)"])
    res["paired_vs_ref"]["headline_vs_PrOGP_Radon"] = paired_bootstrap_nll_diff(logp_store[efp_head], logp_store["PrO-GP(Radon)"])
    res["paired_vs_ref"]["headline_vs_GaussMatch"] = paired_bootstrap_nll_diff(logp_store[efp_head], logp_store["EFP-Gaussian-Match"])
    res["paired_vs_ref"]["EFP_N1_vs_PS_N1"] = paired_bootstrap_nll_diff(logp_store["EFP-GHMC(N=1)"], logp_store["PS-MCMC(N=1)"])
    res["paired_vs_ref"]["EFP_LinSig_vs_PrOGP_Radon"] = paired_bootstrap_nll_diff(
        logp_store["EFP-LinearSigned(N=8)"], logp_store["PrO-GP(Radon)"]
    )
    res["total_wall_s"] = time.perf_counter() - t_reg

    npz_payload = {
        f"logp__{k.replace('(', '_').replace(')', '').replace('=', '_').replace(',', '_').replace('|', '_').replace('-', '_')}": v
        for k, v in logp_store.items()
    }
    np.savez_compressed(out_dir / f"per_obs_{tag}.npz", **npz_payload)
    return res


def main():
    t0 = time.perf_counter()
    out_dir = Path("results/stempo_m64")
    out_dir.mkdir(parents=True, exist_ok=True)
    cal = json.loads((out_dir / "stempo_calibration.json").read_text())
    angle_sign = float(cal["best_sign"])
    mu0 = float(cal["mu0"])
    sigma = float(cal["sigma_frozen"])

    raw = load_stempo_raw("data/stempo")
    summary: Dict[str, Any] = {
        "M": 64,
        "p_theta": 4096,
        "angle_sign": angle_sign,
        "mu0": mu0,
        "sigma_frozen": sigma,
        "gain_schedule": {"c": 0.5, "beta": 0.75, "b": 500.0},
        "seed": 0,
        "static_control": cal["static_control_m64"],
        "regimes": {},
    }

    # Regime 1: Small-n Sparse-Angle Dynamic STEMPO (6 evenly spaced dirs x 8 rots x 70 dets = 3,360 < p_theta=4,096)
    sparse_dirs = (0, 8, 16, 23, 31, 39)
    assert all(d in STEMPO_TRAIN_DIR_IDXS for d in sparse_dirs)
    summary["regimes"]["sparse_n3360"] = run_stempo_dynamic_regime(
        tag="stempo_m64_sparse_n3360",
        raw=raw,
        sigma=sigma,
        mu0=mu0,
        angle_sign=angle_sign,
        train_dir_idxs=sparse_dirs,
        out_dir=out_dir,
        N_large=64,
        T_efp=16000,
        T_ps=16000,
        T_gibbs=4000,
        pro_gp_kp=64,
        pro_gp_burn=200,
        pro_gp_keep=150,
        seed=0,
    )
    (out_dir / "stempo_m64_benchmark.json").write_text(json.dumps(summary, indent=2))

    # Regime 2: Full Dynamic STEMPO (Spec §4.4: 31 dirs x 8 rots x 70 dets = 17,360)
    summary["regimes"]["full_n17360"] = run_stempo_dynamic_regime(
        tag="stempo_m64_full_n17360",
        raw=raw,
        sigma=sigma,
        mu0=mu0,
        angle_sign=angle_sign,
        train_dir_idxs=STEMPO_TRAIN_DIR_IDXS,
        out_dir=out_dir,
        N_large=32,
        T_efp=16000,
        T_ps=16000,
        T_gibbs=3000,
        pro_gp_kp=32,
        pro_gp_burn=120,
        pro_gp_keep=80,
        seed=0,
    )
    summary["total_wall_s"] = time.perf_counter() - t0
    (out_dir / "stempo_m64_benchmark.json").write_text(json.dumps(summary, indent=2))
    print(f"\nALL STEMPO M=64 BENCHMARK RUNS COMPLETE in {summary['total_wall_s']:.1f}s -> {out_dir / 'stempo_m64_benchmark.json'}", flush=True)


if __name__ == "__main__":
    main()
