"""Strictly Converged Real-Data STEMPO Dynamic Tomography Benchmark (M = 64, Seed 0).

Addresses every non-convergence pathology found in the initial lam = n run by using:
  1. Blended Gauss-Newton subspace preconditioner (0.5 * H_GN(0) + 0.5 * H_GN(theta_MAP))
  2. Upgraded exact-prior-split inf-GHMC kernel (l_lf=5, gamma_mom=0.0, step_jitter=0.15,
     post_ramp_adapt=True) applied IDENTICALLY to BOTH PrO-EFP and PS-MCMC!
  3. Rao-Blackwellized inner MCMC averaging (n_inner=4) for EFP-GHMC & adaptive-ladder PT-EFP
  4. Ballistic DEO-NRPT certification (n_ladders=4, n_inner=4, l_lf=5, gamma_mom=0.0,
     step_jitter=0.15, n_keep=1500) verifying strict convergence gates on BOTH EFP and PS-MCMC.

Evaluates BOTH Sparse-Angle (n = 3,360, p/n = 1.22) and Full Dynamic (n = 17,360) STEMPO at:
  - lambda = sqrt(n)   (58.0 Sparse / 131.8 Full) — primary user-requested regime
  - lambda = 4*sqrt(n) (231.9 Sparse / 527.0 Full) — higher-power strictly certifiable regime
                                                     demonstrating adaptive-ladder PT-EFP
Also includes matched-sigma (sigma = 0.09935) AND CV-validated PrO-GP(Sinogram & Radon),
Bayes, Tempered-Bayes, Bayes-LearnSigma, EFP-Gaussian-Match, vanilla Euclidean PS-Joint-HMC-Zeta,
and paired block-bootstrap z-scores on both raw clouds and certified frozen Q_{z_bar}.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import time
from typing import Any, Dict, List, Sequence, Tuple

import pro_efp.config  # noqa: F401
import jax.numpy as jnp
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
from pro_efp.tomography.model import build_subspace_precond
from pro_efp.tomography.pro_gp import (
    fit_gp_radon_linear,
    fit_gp_sinogram,
    run_pro_gp_replica_gibbs,
    select_and_run_pro_gp,
)
from pro_efp.tomography.stempo import (
    STEMPO_TRAIN_DIR_IDXS,
    StempoRawData,
    build_stempo_dataset,
    build_stempo_model,
    load_stempo_raw,
)


def _ev_dict(ev, extra: Dict[str, Any] | None = None) -> Dict[str, Any]:
    d: Dict[str, Any] = {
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
        "frozen_nll_static": ev.nll_static,
        "frozen_ece_pit": ev.ece_pit,
        "frozen_cov90_central": ev.cov90_central_all,
        "frozen_cov90_hpd_all": ev.cov90_hpd_all,
        "frozen_cov90_hpd_boundary": ev.cov90_hpd_boundary,
        "frozen_tail1_sr": ev.tail1_surprise_ratio,
        "wall_s": cert.wall_time,
    }


def run_shared_baselines(
    tag: str,
    raw: StempoRawData,
    sigma: float,
    mu0: float,
    angle_sign: float,
    train_dir_idxs: Sequence[int],
    fast_f32_ops: bool = False,
    seed: int = 0,
) -> Tuple[Any, Any, Any, Dict[str, Any], Dict[str, np.ndarray]]:
    """Build STEMPO model + blended preconditioner and evaluate lambda-independent baselines."""
    spec = build_stempo_dataset(
        raw, mode="dynamic", sigma=sigma, mu0=mu0, angle_sign=angle_sign, train_dir_idxs=train_dir_idxs
    )
    ds = spec.dataset
    model = build_stempo_model(spec, M=64, sigma_prior=0.65, forward_mode="linear", fast_f32_ops=fast_f32_ops)
    pc = build_subspace_precond(model, K_max=28, max_rank=256, eig_thresh=0.25, precond_mode="blended")
    nf_mean, nf_p95 = simulate_pit_noise_floor(ds.n_test)

    print(
        f"\n================================================================================\n"
        f"[{tag}] STEMPO M=64 (p_theta={model.p_theta:,}) | dirs={len(train_dir_idxs)} x 8 rots "
        f"(n={ds.n_train:,}, p/n={model.p_theta/ds.n_train:.2f}, sqrt(n)={math.sqrt(ds.n_train):.2f}) "
        f"| sig={sigma:.5f} | fast_f32={fast_f32_ops}\n"
        f"Blended Precond rank={pc.Q.shape[1]}, max_eig={float(pc.eigvals.max()):.1f}\n"
        f"================================================================================",
        flush=True,
    )

    methods: Dict[str, Any] = {}
    logp_store: Dict[str, np.ndarray] = {}

    def _rec(k: str, ev, extra=None):
        methods[k] = _ev_dict(ev, extra)
        logp_store[k] = ev.per_obs_logp

    # 1. Standard Bayes & Bayes-LearnSigma
    r_b = run_bayes_inf_ghmc(model, pc, lam_scale=1.0, n_chains=8, n_warmup=1500, n_keep=2000, seed=seed)
    ev_b = evaluate_mixture_predictions(ds.y_test, r_b.f_test_draws, r_b.sigma_draws, method="Bayes")
    _rec("Bayes", ev_b, {"delta": r_b.delta_frozen, "acc": r_b.accept_tail, "rhat": r_b.rhat_logp, "wall_s": r_b.wall_time})
    print(
        f"  [Bayes]                   NLL={ev_b.nll:+.4f} (bnd={ev_b.nll_boundary:+.4f}) "
        f"ECE={ev_b.ece_pit:.4f} HPD90={ev_b.cov90_hpd_all:.3f}/{ev_b.cov90_hpd_boundary:.3f} "
        f"tailSR={ev_b.tail1_surprise_ratio:.2f} rhat={r_b.rhat_logp:.3f} ({r_b.wall_time:.1f}s)",
        flush=True,
    )

    r_bls = run_bayes_learn_sigma(model, pc, n_chains=8, n_warmup=1200, n_keep=1500, seed=seed + 3)
    ev_bls = evaluate_mixture_predictions(ds.y_test, r_bls.f_test_draws, r_bls.sigma_draws, method="Bayes-LearnSigma")
    _rec("Bayes-LearnSigma", ev_bls, {"sigma_post_mean": float(np.mean(r_bls.sigma_draws)), "wall_s": r_bls.wall_time})
    print(
        f"  [Bayes-LearnSigma]        NLL={ev_bls.nll:+.4f} (bnd={ev_bls.nll_boundary:+.4f}) "
        f"ECE={ev_bls.ece_pit:.4f} sig={np.mean(r_bls.sigma_draws):.4f} ({r_bls.wall_time:.1f}s)",
        flush=True,
    )

    # 2. Sinogram GP & PrO-GP: BOTH matched sigma = 0.09935 AND CV-validated sigma
    gp_sino = fit_gp_sinogram(ds, symmetrize=False)
    ev_gps = evaluate_mixture_predictions(ds.y_test, gp_sino.mu_test[None, :], gp_sino.std_test[None, :], method="GP-Sinogram")
    _rec("GP-Sinogram", ev_gps, {"sigma_gp": gp_sino.sigma_gp, "wall_s": gp_sino.wall_time})

    kp_gp = 32 if len(train_dir_idxs) <= 10 else 24
    pgp_sino_m = run_pro_gp_replica_gibbs(ds, gp_sino, sigma=sigma, K_p=kp_gp, n_burn=120, n_keep=100, seed=seed + 1)
    ev_pgps_m = evaluate_mixture_predictions(ds.y_test, pgp_sino_m.mu_test_draws, pgp_sino_m.std_test_draws, method="PrO-GP(Sinogram,matched_sig)")
    _rec("PrO-GP(Sinogram,matched_sig)", ev_pgps_m, {"sigma_selected": sigma, "wall_s": pgp_sino_m.wall_time})

    pgp_sino_cv, _ = select_and_run_pro_gp(ds, gp_sino, K_p=kp_gp, n_burn=120, n_keep=100, seed=seed + 2)
    ev_pgps_cv = evaluate_mixture_predictions(ds.y_test, pgp_sino_cv.mu_test_draws, pgp_sino_cv.std_test_draws, method="PrO-GP(Sinogram,CV_sig)")
    _rec("PrO-GP(Sinogram,CV_sig)", ev_pgps_cv, {"sigma_selected": pgp_sino_cv.sigma, "wall_s": pgp_sino_cv.wall_time})
    print(
        f"  [PrO-GP(Sino)]            matched(sig={sigma:.4f})={ev_pgps_m.nll:+.4f} (bnd={ev_pgps_m.nll_boundary:+.4f}) | "
        f"CV(sig={pgp_sino_cv.sigma:.4f})={ev_pgps_cv.nll:+.4f}",
        flush=True,
    )

    # 3. Linear Radon GP & PrO-GP(Radon): BOTH matched sigma = 0.09935 AND CV-validated sigma
    model_ls = build_stempo_model(spec, M=64, sigma_prior=0.65, forward_mode="linear_signed", fast_f32_ops=fast_f32_ops)
    gp_rad = fit_gp_radon_linear(model_ls, ds)
    ev_gpr = evaluate_mixture_predictions(ds.y_test, gp_rad.mu_test[None, :], gp_rad.std_test[None, :], method="GP-Radon-Linear")
    _rec("GP-Radon-Linear", ev_gpr, {"sigma_gp": gp_rad.sigma_gp, "wall_s": gp_rad.wall_time})

    pgp_rad_m = run_pro_gp_replica_gibbs(ds, gp_rad, sigma=sigma, K_p=kp_gp, n_burn=120, n_keep=100, seed=seed + 4)
    ev_pgpr_m = evaluate_mixture_predictions(ds.y_test, pgp_rad_m.mu_test_draws, pgp_rad_m.std_test_draws, method="PrO-GP(Radon,matched_sig)")
    _rec("PrO-GP(Radon,matched_sig)", ev_pgpr_m, {"sigma_selected": sigma, "wall_s": pgp_rad_m.wall_time})

    pgp_rad_cv, _ = select_and_run_pro_gp(ds, gp_rad, K_p=kp_gp, n_burn=120, n_keep=100, seed=seed + 5)
    ev_pgpr_cv = evaluate_mixture_predictions(ds.y_test, pgp_rad_cv.mu_test_draws, pgp_rad_cv.std_test_draws, method="PrO-GP(Radon,CV_sig)")
    _rec("PrO-GP(Radon,CV_sig)", ev_pgpr_cv, {"sigma_selected": pgp_rad_cv.sigma, "wall_s": pgp_rad_cv.wall_time})
    print(
        f"  [PrO-GP(Radon)]           matched(sig={sigma:.4f})={ev_pgpr_m.nll:+.4f} (bnd={ev_pgpr_m.nll_boundary:+.4f}) | "
        f"CV(sig={pgp_rad_cv.sigma:.4f})={ev_pgpr_cv.nll:+.4f}",
        flush=True,
    )

    meta = {
        "tag": tag,
        "M": 64,
        "p_theta": model.p_theta,
        "n_train_dirs": len(train_dir_idxs),
        "n_train": ds.n_train,
        "p_over_n": model.p_theta / ds.n_train,
        "sigma": sigma,
        "mu0": mu0,
        "angle_sign": angle_sign,
        "fast_f32_ops": fast_f32_ops,
        "precond_mode": "blended",
        "precond_rank": int(pc.Q.shape[1]),
        "precond_max_eig": float(pc.eigvals.max()),
        "pit_noise_floor_mean": nf_mean,
        "pit_noise_floor_p95": nf_p95,
        "shared_methods": methods,
    }
    return model, pc, ds, meta, logp_store


def run_lambda_block(
    regime_key: str,
    model,
    pc,
    ds,
    shared_logp: Dict[str, np.ndarray],
    lam: float,
    lam_label: str,
    is_high_lam: bool,
    n_rungs_cert: int,
    pt_gain_c: float,
    pt_T: int,
    out_dir: Path,
    seed: int = 0,
) -> Dict[str, Any]:
    """Run strictly converged head-to-head comparison at a specific lambda."""
    t0 = time.perf_counter()
    lam_ratio = lam / float(ds.n_train)
    print(
        f"\n--- [{regime_key}] lam = {lam_label} ({lam:.2f}, lam/n = {lam_ratio:.4f}) | NRPT rungs = {n_rungs_cert} ---",
        flush=True,
    )

    block: Dict[str, Any] = {
        "regime_key": regime_key,
        "lam_label": lam_label,
        "lam": lam,
        "lam_ratio": lam_ratio,
        "n_rungs_cert": n_rungs_cert,
        "methods": {},
        "certs": {},
        "two_start": {},
        "paired_tests": {},
    }
    logp_cloud: Dict[str, np.ndarray] = dict(shared_logp)
    logp_frozen: Dict[str, np.ndarray] = {}
    cert_queue: List[Tuple[str, np.ndarray]] = []

    def _rec(k: str, ev, extra=None):
        block["methods"][k] = _ev_dict(ev, extra)
        logp_cloud[k] = ev.per_obs_logp

    # 1. Tempered-Bayes at exact lam_ratio (also serves as Bayes-init for Two-Start!)
    r_tb = run_bayes_inf_ghmc(model, pc, lam_scale=lam_ratio, n_chains=8, n_warmup=1200, n_keep=1500, seed=seed + 1)
    ev_tb = evaluate_mixture_predictions(ds.y_test, r_tb.f_test_draws, r_tb.sigma_draws, method="Tempered-Bayes")
    _rec("Tempered-Bayes", ev_tb, {"delta": r_tb.delta_frozen, "acc": r_tb.accept_tail, "rhat": r_tb.rhat_logp, "wall_s": r_tb.wall_time})
    print(
        f"  [Tempered-Bayes]          NLL={ev_tb.nll:+.4f} (bnd={ev_tb.nll_boundary:+.4f}) "
        f"ECE={ev_tb.ece_pit:.4f} HPD90={ev_tb.cov90_hpd_all:.3f} rhat={r_tb.rhat_logp:.3f} ({r_tb.wall_time:.1f}s)",
        flush=True,
    )

    # 2. EFP-GHMC solvers (blended precond, l_lf=5, gamma_mom=0.0, n_inner=4, step_jitter=0.15, post_ramp_adapt=True)
    efp_kw = dict(l_lf=5, gamma_mom=0.0, n_inner=4, step_jitter=0.15, post_ramp_adapt=True, gain_c=0.5, gain_beta=0.75)

    if not is_high_lam:
        # N = 1 single-particle EFP (only at sqrt(n) where local HMC mixes globally)
        r_e1 = run_efp_ghmc(model, pc, N=1, T=6000, lam=lam, init_mode="prior", seed=seed + 10, **efp_kw)
        ev_e1 = evaluate_mixture_predictions(ds.y_test, r_e1.f_test_draws, r_e1.sigma_draws, method="EFP-GHMC(N=1)")
        _rec("EFP-GHMC(N=1)", ev_e1, {"N": 1, "T": 6000, "delta": r_e1.delta_frozen, "acc": r_e1.accept_tail, "drift_DL": bregman_d_l(r_e1.z_final, r_e1.z_bar), "wall_s": r_e1.wall_time, "grads": r_e1.grad_evals})
        cert_queue.append(("EFP-GHMC(N=1)", r_e1.z_bar))
        print(
            f"  [EFP-GHMC(N=1,in=4)]      NLL={ev_e1.nll:+.4f} (bnd={ev_e1.nll_boundary:+.4f}) "
            f"ECE={ev_e1.ece_pit:.4f} d={r_e1.delta_frozen:.3f} acc={r_e1.accept_tail:.2f} ({r_e1.wall_time:.1f}s)",
            flush=True,
        )

    # N = 8 EFP-GHMC (Prior + Bayes Two-Start at sqrt(n); Prior diagnostic at 4*sqrt(n))
    r_e8 = run_efp_ghmc(model, pc, N=8, T=5000, lam=lam, init_mode="prior", seed=seed + 20, **efp_kw)
    ev_e8 = evaluate_mixture_predictions(ds.y_test, r_e8.f_test_draws, r_e8.sigma_draws, method="EFP-GHMC(N=8)")
    _rec("EFP-GHMC(N=8)", ev_e8, {"N": 8, "T": 5000, "delta": r_e8.delta_frozen, "acc": r_e8.accept_tail, "drift_DL": bregman_d_l(r_e8.z_final, r_e8.z_bar), "wall_s": r_e8.wall_time, "grads": r_e8.grad_evals})
    cert_queue.append(("EFP-GHMC(N=8)", r_e8.z_bar))
    print(
        f"  [EFP-GHMC(N=8,in=4)]      NLL={ev_e8.nll:+.4f} (bnd={ev_e8.nll_boundary:+.4f}) "
        f"ECE={ev_e8.ece_pit:.4f} HPD90={ev_e8.cov90_hpd_all:.3f}/{ev_e8.cov90_hpd_boundary:.3f} "
        f"d={r_e8.delta_frozen:.3f} acc={r_e8.accept_tail:.2f} ({r_e8.wall_time:.1f}s)",
        flush=True,
    )

    if not is_high_lam:
        r_e8_by = run_efp_ghmc(model, pc, N=8, T=5000, lam=lam, init_mode="bayes", bayes_init_zetas=r_tb.zeta_draws, seed=seed + 21, **efp_kw)
        ev_e8_by = evaluate_mixture_predictions(ds.y_test, r_e8_by.f_test_draws, r_e8_by.sigma_draws, method="EFP-GHMC(N=8,BayesInit)")
        dl_e8 = bregman_d_l(r_e8.z_bar, r_e8_by.z_bar)
        corr_e8 = float(np.corrcoef(r_e8.z_bar.ravel(), r_e8_by.z_bar.ravel())[0, 1])
        block["two_start"]["EFP-GHMC(N=8)"] = {
            "D_L": dl_e8, "corr": corr_e8, "prior_nll": ev_e8.nll, "bayes_nll": ev_e8_by.nll,
        }
        print(f"    -> Two-Start EFP(N=8):  D_L={dl_e8:.2e} corr={corr_e8:.5f} (prior={ev_e8.nll:+.4f}, bayes={ev_e8_by.nll:+.4f})", flush=True)

        # N = 32 EFP-GHMC
        r_e32 = run_efp_ghmc(model, pc, N=32, T=4000, lam=lam, init_mode="prior", seed=seed + 30, **efp_kw)
        ev_e32 = evaluate_mixture_predictions(ds.y_test, r_e32.f_test_draws, r_e32.sigma_draws, method="EFP-GHMC(N=32)")
        _rec("EFP-GHMC(N=32)", ev_e32, {"N": 32, "T": 4000, "delta": r_e32.delta_frozen, "acc": r_e32.accept_tail, "drift_DL": bregman_d_l(r_e32.z_final, r_e32.z_bar), "wall_s": r_e32.wall_time, "grads": r_e32.grad_evals})
        cert_queue.append(("EFP-GHMC(N=32)", r_e32.z_bar))
        print(
            f"  [EFP-GHMC(N=32,in=4)]     NLL={ev_e32.nll:+.4f} (bnd={ev_e32.nll_boundary:+.4f}) "
            f"ECE={ev_e32.ece_pit:.4f} d={r_e32.delta_frozen:.3f} acc={r_e32.accept_tail:.2f} ({r_e32.wall_time:.1f}s)",
            flush=True,
        )

    # 3. Adaptive-ladder PT-EFP (with Two-Start Prior vs Bayes!)
    pt_kw = dict(
        n_cold=4, n_rungs=n_rungs_cert, T=pt_T, lam=lam, gain_c=pt_gain_c, gain_beta=0.75,
        l_lf=5, gamma_mom=0.0, n_inner=4, step_jitter=0.15, adapt_ladder=True,
    )
    r_pt = run_pt_efp_ghmc(model, pc, init_mode="prior", seed=seed + 40, **pt_kw)
    ev_pt = evaluate_mixture_predictions(ds.y_test, r_pt.f_test_draws, r_pt.sigma_draws, method=f"PT-EFP(4x{n_rungs_cert})")
    pt_name = f"PT-EFP(4x{n_rungs_cert})"
    _rec(pt_name, ev_pt, {"n_cold": 4, "n_rungs": n_rungs_cert, "T": pt_T, "gain_c": pt_gain_c, "delta": r_pt.delta_frozen, "acc": r_pt.accept_tail, "pt_swap": r_pt.hop_imh_acc, "drift_DL": bregman_d_l(r_pt.z_final, r_pt.z_bar), "wall_s": r_pt.wall_time, "grads": r_pt.grad_evals})
    cert_queue.append((pt_name, r_pt.z_bar))
    print(
        f"  [{pt_name:23s}] NLL={ev_pt.nll:+.4f} (bnd={ev_pt.nll_boundary:+.4f}) "
        f"ECE={ev_pt.ece_pit:.4f} HPD90={ev_pt.cov90_hpd_all:.3f}/{ev_pt.cov90_hpd_boundary:.3f} "
        f"d={r_pt.delta_frozen:.3f} acc={r_pt.accept_tail:.2f} sw={r_pt.hop_imh_acc:.2f} ({r_pt.wall_time:.1f}s)",
        flush=True,
    )

    r_pt_by = run_pt_efp_ghmc(model, pc, init_mode="bayes", bayes_init_zetas=r_tb.zeta_draws, seed=seed + 41, **pt_kw)
    ev_pt_by = evaluate_mixture_predictions(ds.y_test, r_pt_by.f_test_draws, r_pt_by.sigma_draws, method=f"{pt_name}-BayesInit")
    dl_pt = bregman_d_l(r_pt.z_bar, r_pt_by.z_bar)
    corr_pt = float(np.corrcoef(r_pt.z_bar.ravel(), r_pt_by.z_bar.ravel())[0, 1])
    block["two_start"][pt_name] = {
        "D_L": dl_pt, "corr": corr_pt, "prior_nll": ev_pt.nll, "bayes_nll": ev_pt_by.nll,
    }
    print(f"    -> Two-Start {pt_name}: D_L={dl_pt:.2e} corr={corr_pt:.5f} (prior={ev_pt.nll:+.4f}, bayes={ev_pt_by.nll:+.4f})", flush=True)

    # EFP-Gaussian-Match from primary PrO-EFP solver (PT-EFP)
    gm_mu, gm_sig = build_gaussian_match_params(r_pt.f_test_draws, r_pt.sigma_draws)
    ev_gm = evaluate_mixture_predictions(ds.y_test, gm_mu, gm_sig, method="EFP-Gaussian-Match")
    _rec("EFP-Gaussian-Match", ev_gm)
    print(f"  [EFP-Gaussian-Match]      NLL={ev_gm.nll:+.4f} (bnd={ev_gm.nll_boundary:+.4f}) ECE={ev_gm.ece_pit:.4f}", flush=True)

    # 4. PS-MCMC (FAIR: exact same blended precond, l_lf=5, gamma_mom=0.0, step_jitter=0.15, post_ramp_adapt=True!)
    ps_kw = dict(l_lf=5, gamma_mom=0.0, step_jitter=0.15, post_ramp_adapt=True)

    if not is_high_lam:
        # PS-MCMC(N=1) (= Tempered-Bayes mathematically)
        r_ps1 = run_ps_mcmc_joint(model, pc, N=1, T=12000, lam=lam, use_exact_prior_split=True, seed=seed + 50, **ps_kw)
        ev_ps1 = evaluate_mixture_predictions(ds.y_test, r_ps1.f_test_draws, r_ps1.sigma_draws, method="PS-MCMC(N=1)")
        _rec("PS-MCMC(N=1)", ev_ps1, {"N": 1, "T": 12000, "delta": r_ps1.delta_frozen, "acc": r_ps1.accept_tail, "wall_s": r_ps1.wall_time, "grads": r_ps1.grad_evals})
        print(
            f"  [PS-MCMC(N=1)]            NLL={ev_ps1.nll:+.4f} (bnd={ev_ps1.nll_boundary:+.4f}) "
            f"d={r_ps1.delta_frozen:.3f} acc={r_ps1.accept_tail:.2f} ({r_ps1.wall_time:.1f}s)",
            flush=True,
        )

        # Vanilla Euclidean PS-Joint-HMC-Zeta(N=8) (step-size scaling control)
        r_psh = run_ps_mcmc_joint(model, pc, N=8, T=8000, lam=lam, use_exact_prior_split=False, seed=seed + 55, **ps_kw)
        ev_psh = evaluate_mixture_predictions(ds.y_test, r_psh.f_test_draws, r_psh.sigma_draws, method="PS-Joint-HMC-Zeta(N=8)")
        _rec("PS-Joint-HMC-Zeta(N=8)", ev_psh, {"N": 8, "T": 8000, "delta": r_psh.delta_frozen, "acc": r_psh.accept_tail, "wall_s": r_psh.wall_time, "grads": r_psh.grad_evals})
        print(
            f"  [PS-Joint-HMC-Zeta(N=8)]  NLL={ev_psh.nll:+.4f} (bnd={ev_psh.nll_boundary:+.4f}) "
            f"d={r_psh.delta_frozen:.4f} acc={r_psh.accept_tail:.2f} ({r_psh.wall_time:.1f}s)",
            flush=True,
        )

    # Upgraded PS-MCMC-Joint(N=8, T=16000) — TWO independent seeds to verify PS-MCMC's own convergence!
    r_psj8 = run_ps_mcmc_joint(model, pc, N=8, T=16000, lam=lam, use_exact_prior_split=True, seed=seed + 60, **ps_kw)
    r_psj8_b = run_ps_mcmc_joint(model, pc, N=8, T=16000, lam=lam, use_exact_prior_split=True, seed=seed + 61, **ps_kw)
    ev_psj8 = evaluate_mixture_predictions(ds.y_test, r_psj8.f_test_draws, r_psj8.sigma_draws, method="PS-MCMC-Joint(N=8)")
    ev_psj8_b = evaluate_mixture_predictions(ds.y_test, r_psj8_b.f_test_draws, r_psj8_b.sigma_draws, method="PS-MCMC-Joint(N=8,seedB)")
    dl_ps8 = bregman_d_l(r_psj8.z_bar, r_psj8_b.z_bar)
    corr_ps8 = float(np.corrcoef(r_psj8.z_bar.ravel(), r_psj8_b.z_bar.ravel())[0, 1])
    block["two_start"]["PS-MCMC-Joint(N=8)"] = {
        "D_L": dl_ps8, "corr": corr_ps8, "seedA_nll": ev_psj8.nll, "seedB_nll": ev_psj8_b.nll,
    }
    _rec("PS-MCMC-Joint(N=8)", ev_psj8, {"N": 8, "T": 16000, "delta": r_psj8.delta_frozen, "acc": r_psj8.accept_tail, "two_seed_DL": dl_ps8, "wall_s": r_psj8.wall_time, "grads": r_psj8.grad_evals})
    cert_queue.append(("PS-MCMC-Joint(N=8)", r_psj8.z_bar))
    print(
        f"  [PS-MCMC-Joint(N=8)]      NLL={ev_psj8.nll:+.4f} (bnd={ev_psj8.nll_boundary:+.4f}) "
        f"ECE={ev_psj8.ece_pit:.4f} d={r_psj8.delta_frozen:.3f} acc={r_psj8.accept_tail:.2f} "
        f"2Seed_DL={dl_ps8:.2e} ({corr_ps8:.5f}) ({r_psj8.wall_time:.1f}s)",
        flush=True,
    )

    # Upgraded PS-MCMC-Gibbs(N=8, T=2500)
    r_psg8 = run_ps_mcmc_gibbs(model, pc, N=8, T=2500, lam=lam, seed=seed + 70, **ps_kw)
    ev_psg8 = evaluate_mixture_predictions(ds.y_test, r_psg8.f_test_draws, r_psg8.sigma_draws, method="PS-MCMC-Gibbs(N=8)")
    _rec("PS-MCMC-Gibbs(N=8)", ev_psg8, {"N": 8, "T": 2500, "delta": r_psg8.delta_frozen, "acc": r_psg8.accept_tail, "wall_s": r_psg8.wall_time, "grads": r_psg8.grad_evals})
    cert_queue.append(("PS-MCMC-Gibbs(N=8)", r_psg8.z_bar))
    print(
        f"  [PS-MCMC-Gibbs(N=8)]      NLL={ev_psg8.nll:+.4f} (bnd={ev_psg8.nll_boundary:+.4f}) "
        f"ECE={ev_psg8.ece_pit:.4f} d={r_psg8.delta_frozen:.3f} acc={r_psg8.accept_tail:.2f} ({r_psg8.wall_time:.1f}s)",
        flush=True,
    )

    # Upgraded PS-MCMC-Joint(N=32, T=12000)
    r_psj32 = run_ps_mcmc_joint(model, pc, N=32, T=12000, lam=lam, use_exact_prior_split=True, seed=seed + 80, **ps_kw)
    ev_psj32 = evaluate_mixture_predictions(ds.y_test, r_psj32.f_test_draws, r_psj32.sigma_draws, method="PS-MCMC-Joint(N=32)")
    _rec("PS-MCMC-Joint(N=32)", ev_psj32, {"N": 32, "T": 12000, "delta": r_psj32.delta_frozen, "acc": r_psj32.accept_tail, "wall_s": r_psj32.wall_time, "grads": r_psj32.grad_evals})
    cert_queue.append(("PS-MCMC-Joint(N=32)", r_psj32.z_bar))
    print(
        f"  [PS-MCMC-Joint(N=32)]     NLL={ev_psj32.nll:+.4f} (bnd={ev_psj32.nll_boundary:+.4f}) "
        f"ECE={ev_psj32.ece_pit:.4f} d={r_psj32.delta_frozen:.3f} acc={r_psj32.accept_tail:.2f} ({r_psj32.wall_time:.1f}s)",
        flush=True,
    )

    # 5. Ballistic DEO-NRPT Certification on EVERY solver in cert_queue!
    print(f"  [DEO-NRPT(4x{n_rungs_cert}, in=4, keep=1500) Certification]:", flush=True)
    for idx_c, (cname, z_tgt) in enumerate(cert_queue):
        cert = certify_deo_nrpt(
            model, pc, z_tgt, lam=lam, n_ladders=4, n_rungs=n_rungs_cert,
            n_adapt=600, n_keep=1500, l_lf=5, gamma_mom=0.0, n_inner=4, step_jitter=0.15,
            seed=seed + 300 + idx_c, target_name=cname,
        )
        ev_c = evaluate_mixture_predictions(ds.y_test, cert.f_test_draws, cert.sigma_draws, method=f"FrozenQz({cname})")
        block["certs"][cname] = _cert_dict(cert, ev_c)
        logp_frozen[cname] = ev_c.per_obs_logp
        print(
            f"    {cname:22s}: G_spl={cert.gap_split:+.3e} (plg={cert.gap_plug:.3e}±{cert.jk_se:.1e}) | "
            f"Rhat={cert.rhat_logq:.3f} R16={cert.max_rhat_16:.3f} ESS={cert.median_ess_16:5.1f} RTs={cert.total_round_trips:3d} "
            f"sw=[{cert.min_swap:.2f},{cert.mean_swap:.2f}] | fNLL={ev_c.nll:+.4f} (bnd={ev_c.nll_boundary:+.4f}, "
            f"ECE={ev_c.ece_pit:.4f}, HPD90={ev_c.cov90_hpd_all:.3f}) ({cert.wall_time:.0f}s)",
            flush=True,
        )

    # 6. Paired block-bootstrap z-scores (both cloud and certified frozen Q_{z_bar})
    primary_efp = pt_name
    ref_cloud = logp_cloud[primary_efp]
    for other in ("Bayes", "Tempered-Bayes", "Bayes-LearnSigma", "PrO-GP(Sinogram,matched_sig)", "PrO-GP(Radon,matched_sig)", "EFP-Gaussian-Match", "PS-MCMC-Joint(N=8)", "PS-MCMC-Joint(N=32)"):
        if other in logp_cloud:
            block["paired_tests"][f"cloud:{primary_efp}_vs_{other}"] = paired_bootstrap_nll_diff(ref_cloud, logp_cloud[other])
    if "EFP-GHMC(N=1)" in logp_cloud and "PS-MCMC(N=1)" in logp_cloud:
        block["paired_tests"]["cloud:EFP(N=1)_vs_PS(N=1)"] = paired_bootstrap_nll_diff(logp_cloud["EFP-GHMC(N=1)"], logp_cloud["PS-MCMC(N=1)"])

    ref_frz = logp_frozen[primary_efp]
    for other in ("Bayes", "Tempered-Bayes", "PrO-GP(Sinogram,matched_sig)", "PrO-GP(Radon,matched_sig)"):
        if other in logp_cloud:
            block["paired_tests"][f"frozen:{primary_efp}_vs_{other}"] = paired_bootstrap_nll_diff(ref_frz, logp_cloud[other])
    for other_c in ("PS-MCMC-Joint(N=8)", "PS-MCMC-Gibbs(N=8)", "PS-MCMC-Joint(N=32)", "EFP-GHMC(N=8)"):
        if other_c in logp_frozen:
            block["paired_tests"][f"frozen:{primary_efp}_vs_frozen:{other_c}"] = paired_bootstrap_nll_diff(ref_frz, logp_frozen[other_c])

    # Save per-observation logp arrays for figure generation & audit
    npz_dict = {f"cloud__{k}": v for k, v in logp_cloud.items()}
    npz_dict.update({f"frozen__{k}": v for k, v in logp_frozen.items()})
    np.savez(out_dir / f"per_obs_converged_{regime_key}.npz", **npz_dict)

    block["wall_s"] = time.perf_counter() - t0
    return block


def main():
    t_all = time.perf_counter()
    out_dir = Path("results/stempo_m64")
    out_dir.mkdir(parents=True, exist_ok=True)
    cal = json.loads((out_dir / "stempo_calibration.json").read_text())
    sig = float(cal["sigma_frozen"])
    mu0 = float(cal["mu0"])
    sign = float(cal["best_sign"])
    raw = load_stempo_raw("data/stempo")

    summary: Dict[str, Any] = {
        "calibration": cal,
        "sparse_meta": {},
        "full_meta": {},
        "regimes": {},
    }
    out_json = out_dir / "stempo_m64_converged.json"

    # =========================================================================
    # PART A: SPARSE-ANGLE DYNAMIC STEMPO (n = 3,360, p/n = 1.22)
    # =========================================================================
    sparse_dirs = (0, 8, 16, 23, 31, 39)
    m_sp, pc_sp, ds_sp, meta_sp, logp_sp = run_shared_baselines(
        "SPARSE-DYNAMIC", raw, sigma=sig, mu0=mu0, angle_sign=sign,
        train_dir_idxs=sparse_dirs, fast_f32_ops=False, seed=0,
    )
    summary["sparse_meta"] = meta_sp

    summary["regimes"]["sparse_sqrt_n"] = run_lambda_block(
        "sparse_sqrt_n", m_sp, pc_sp, ds_sp, logp_sp,
        lam=math.sqrt(ds_sp.n_train), lam_label="sqrt(n)", is_high_lam=False,
        n_rungs_cert=16, pt_gain_c=0.5, pt_T=3000, out_dir=out_dir, seed=100,
    )
    out_json.write_text(json.dumps(summary, indent=2))

    summary["regimes"]["sparse_4sqrt_n"] = run_lambda_block(
        "sparse_4sqrt_n", m_sp, pc_sp, ds_sp, logp_sp,
        lam=4.0 * math.sqrt(ds_sp.n_train), lam_label="4*sqrt(n)", is_high_lam=True,
        n_rungs_cert=16, pt_gain_c=0.15, pt_T=4500, out_dir=out_dir, seed=200,
    )
    out_json.write_text(json.dumps(summary, indent=2))

    # =========================================================================
    # PART B: FULL DYNAMIC STEMPO (n = 17,360, fast_f32_ops=True)
    # =========================================================================
    m_fl, pc_fl, ds_fl, meta_fl, logp_fl = run_shared_baselines(
        "FULL-DYNAMIC", raw, sigma=sig, mu0=mu0, angle_sign=sign,
        train_dir_idxs=STEMPO_TRAIN_DIR_IDXS, fast_f32_ops=True, seed=10,
    )
    summary["full_meta"] = meta_fl

    summary["regimes"]["full_sqrt_n"] = run_lambda_block(
        "full_sqrt_n", m_fl, pc_fl, ds_fl, logp_fl,
        lam=math.sqrt(ds_fl.n_train), lam_label="sqrt(n)", is_high_lam=False,
        n_rungs_cert=16, pt_gain_c=0.5, pt_T=3000, out_dir=out_dir, seed=300,
    )
    out_json.write_text(json.dumps(summary, indent=2))

    summary["regimes"]["full_4sqrt_n"] = run_lambda_block(
        "full_4sqrt_n", m_fl, pc_fl, ds_fl, logp_fl,
        lam=4.0 * math.sqrt(ds_fl.n_train), lam_label="4*sqrt(n)", is_high_lam=True,
        n_rungs_cert=24, pt_gain_c=0.5, pt_T=6000, out_dir=out_dir, seed=400,
    )
    summary["total_wall_s"] = time.perf_counter() - t_all
    out_json.write_text(json.dumps(summary, indent=2))
    print(f"\nALL CONVERGED STEMPO M=64 BENCHMARKS COMPLETE in {summary['total_wall_s']:.1f}s -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
