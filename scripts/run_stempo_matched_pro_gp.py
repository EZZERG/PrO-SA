"""Exact Model-Matched PrO-EFP vs. PrO-GP Benchmark on Real Laboratory STEMPO Tomography (M = 64).

Isolates ALGORITHM vs. ALGORITHM (`PrO-EFP` without using conjugacy vs. `PrO-GP` conjugate
Replica-Gibbs) by matching prior, forward map, likelihood, noise sigma, and PrO strength lambda
100% identically across TWO exact model pairings:

  - Pairing A (Radon-Linear, p_theta = 4,096):
      PrO-EFP(Radon-Linear) via TomographyModel(forward_mode="linear_signed") in full 4,096D
      image/DCT space vs. PrO-GP(Radon) via fit_gp_radon_linear + run_pro_gp_replica_gibbs.
  - Pairing B (Sinogram-GP, J = 420 Sparse / J = 2,170 Full):
      PrO-EFP(Sinogram-GP) via SinogramGPModel (spectrally whitened non-conjugate EFP)
      vs. PrO-GP(Sinogram) via fit_gp_sinogram(symmetrize=False) + run_pro_gp_replica_gibbs.

Every single solver's z_bar — BOTH PrO-EFP AND PrO-GP — is independently certified by the
IDENTICAL ballistic DEO-NRPT frozen-Q_{z_bar} certifier (n_ladders=4, n_inner=4, l_lf=5,
gamma_mom=0.0, step_jitter=0.15), exposing PrO-GP's O(lambda / K_p) finite-particle bias
directly alongside raw predictive clouds and paired bootstrap z-scores.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import time
from typing import Any, Dict, List, Sequence, Tuple

import pro_efp.config  # noqa: F401
import numpy as np

from pro_efp.tomography.certify import bregman_d_l, certify_deo_nrpt
from pro_efp.tomography.eval import (
    evaluate_mixture_predictions,
    paired_bootstrap_nll_diff,
    simulate_pit_noise_floor,
)
from pro_efp.tomography.kernels import (
    run_bayes_inf_ghmc,
    run_efp_ghmc,
    run_pt_efp_ghmc,
)
from pro_efp.tomography.model import build_subspace_precond
from pro_efp.tomography.pro_gp import (
    GPSinogramResult,
    fit_gp_radon_linear,
    fit_gp_sinogram,
    run_pro_gp_replica_gibbs,
)
from pro_efp.tomography.sinogram_efp import (
    SinogramGPModel,
    build_sinogram_gp_efp_model,
    certify_sinogram_deo_nrpt,
    run_sinogram_efp_ghmc,
    run_sinogram_pt_efp,
)
from pro_efp.tomography.stempo import (
    STEMPO_TRAIN_DIR_IDXS,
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


def exact_gp_bayes_predictive(
    ds,
    gp_fit: GPSinogramResult,
    sigma: float,
    lam_ratio: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Exact closed-form (Tempered-)Bayes GP test predictive (mu_test, std_test) at exact sigma & lam_ratio."""
    y_tr = np.asarray(ds.y_train, dtype=np.float64)
    S, J = y_tr.shape
    L_p = np.asarray(gp_fit.L_prior, dtype=np.float64)
    m0_tr = (
        np.asarray(gp_fit.m0_tr, dtype=np.float64)
        if gp_fit.m0_tr is not None
        else np.full((J,), float(gp_fit.m0), dtype=np.float64)
    )
    m0_te = (
        np.asarray(gp_fit.m0_test, dtype=np.float64)
        if gp_fit.m0_test is not None
        else np.full((ds.j_test,), float(gp_fit.m0), dtype=np.float64)
    )
    G = L_p @ L_p.T
    A = G + ((sigma * sigma) / (float(lam_ratio) * float(S))) * np.eye(J, dtype=np.float64)
    L_A = np.linalg.cholesky(0.5 * (A + A.T))
    ybar_diff = np.mean(y_tr, axis=0) - m0_tr
    alpha = np.linalg.solve(L_A.T, np.linalg.solve(L_A, ybar_diff))

    v_G = L_p.T @ gp_fit.b_test            # (J, J_test)
    K_xs = L_p @ v_G                        # (J, J_test) = G @ b_test
    v_A = np.linalg.solve(L_A, K_xs)        # (J, J_test)
    mu_te = m0_te + K_xs.T @ alpha
    epistemic_var = np.maximum(np.sum(v_G * v_G, axis=0) - np.sum(v_A * v_A, axis=0), 0.0)
    tot_var = sigma * sigma + np.asarray(gp_fit.s_test, dtype=np.float64) + epistemic_var
    return mu_te, np.sqrt(tot_var)


def run_pairing_a_block(
    block_key: str,
    model_ls,
    pc_ls,
    gp_rad: GPSinogramResult,
    ds,
    sigma: float,
    lam: float,
    lam_label: str,
    kp_list: Sequence[int],
    run_plain_efp: bool,
    efp_T: int,
    pt_rungs: int,
    pt_T: int,
    pt_gain_c: float,
    cert_rungs: int,
    cert_adapt: int,
    cert_keep: int,
    z_floor: float,
    out_dir: Path,
    seed: int,
) -> Dict[str, Any]:
    """Pairing A: Exact Model-Matched PrO-EFP(Radon-Linear, 4096D) vs. PrO-GP(Radon)."""
    t0 = time.perf_counter()
    lam_ratio = lam / float(ds.n_train)
    print(
        f"\n================================================================================\n"
        f"[PAIRING A: Radon-Linear | {block_key}] lam={lam_label} ({lam:.2f}, lam/n={lam_ratio:.5f}) "
        f"| sig={sigma:.5f} | K_p={list(kp_list)} | PT(4x{pt_rungs},T={pt_T}) | NRPT(4x{cert_rungs},keep={cert_keep})\n"
        f"================================================================================",
        flush=True,
    )

    block: Dict[str, Any] = {
        "pairing": "A_Radon_Linear",
        "block_key": block_key,
        "sigma": sigma,
        "lam": lam,
        "lam_label": lam_label,
        "lam_ratio": lam_ratio,
        "z_floor": z_floor,
        "methods": {},
        "certs": {},
        "two_start": {},
        "z_bar_compare": {},
        "paired_tests": {},
    }
    logp_cloud: Dict[str, np.ndarray] = {}
    logp_frozen: Dict[str, np.ndarray] = {}
    z_bars: Dict[str, np.ndarray] = {}
    cert_queue: List[Tuple[str, np.ndarray]] = []

    def _rec(k: str, ev, extra=None):
        block["methods"][k] = _ev_dict(ev, extra)
        logp_cloud[k] = ev.per_obs_logp

    # 1. Exact Closed-Form GP-Bayes & GP-Tempered-Bayes (at exact matched sigma)
    mu_b, std_b = exact_gp_bayes_predictive(ds, gp_rad, sigma=sigma, lam_ratio=1.0)
    ev_b = evaluate_mixture_predictions(ds.y_test, mu_b[None, :], std_b[None, :], method="GP-Bayes(Radon)")
    _rec("GP-Bayes(Radon)", ev_b)

    mu_tb, std_tb = exact_gp_bayes_predictive(ds, gp_rad, sigma=sigma, lam_ratio=lam_ratio)
    ev_tb_ex = evaluate_mixture_predictions(ds.y_test, mu_tb[None, :], std_tb[None, :], method="GP-TemperedBayes(Radon)")
    _rec("GP-TemperedBayes(Radon)", ev_tb_ex)
    print(
        f"  [Exact GP-Bayes]          full_sig NLL={ev_b.nll:+.4f} (bnd={ev_b.nll_boundary:+.4f}) | "
        f"Tempered(lam/n) NLL={ev_tb_ex.nll:+.4f} (bnd={ev_tb_ex.nll_boundary:+.4f})",
        flush=True,
    )

    # 4,096D Tempered-Bayes MCMC draws (also serves as BayesInit for Two-Start!)
    r_tb = run_bayes_inf_ghmc(
        model_ls, pc_ls, lam_scale=lam_ratio, n_chains=8, n_warmup=1000, n_keep=1200, m_draw=1024, seed=seed + 1
    )
    ev_tb_mc = evaluate_mixture_predictions(ds.y_test, r_tb.f_test_draws, r_tb.sigma_draws, method="TemperedBayes-MCMC(4096D)")
    _rec("TemperedBayes-MCMC(4096D)", ev_tb_mc, {"rhat": r_tb.rhat_logp, "acc": r_tb.accept_tail, "wall_s": r_tb.wall_time})
    print(
        f"  [TemperedBayes-MCMC 4kD]  NLL={ev_tb_mc.nll:+.4f} (vs exact GP {ev_tb_ex.nll:+.4f}, "
        f"diff={ev_tb_mc.nll - ev_tb_ex.nll:+.4f}) rhat={r_tb.rhat_logp:.3f} ({r_tb.wall_time:.1f}s)",
        flush=True,
    )

    # 2. PrO-GP(Radon) Replica-Gibbs across kp_list at EXACT matched (sigma, lam)
    n_burn_gp = 200 if ds.j_train < 1000 else 150
    n_keep_gp = 200 if ds.j_train < 1000 else 150
    for ik, kp in enumerate(kp_list):
        r_int = int(round(kp * lam / float(ds.n_train)))
        gname = f"PrO-GP(Radon,K={kp},r={r_int})"
        rg = run_pro_gp_replica_gibbs(
            ds, gp_rad, sigma=sigma, K_p=kp, lam=lam,
            n_burn=n_burn_gp, n_keep=n_keep_gp, m_draw=1024, seed=seed + 10 + ik, name=gname,
        )
        ev_rg = evaluate_mixture_predictions(ds.y_test, rg.mu_test_draws, rg.std_test_draws, method=gname)
        _rec(
            gname, ev_rg,
            {
                "K_p": kp, "r_int": r_int, "val_nll": rg.val_nll,
                "min_z_bar": float(np.min(rg.z_bar)), "n_floored_z_bar": int(np.sum(rg.z_bar < z_floor)),
                "wall_s": rg.wall_time,
            },
        )
        z_bars[gname] = rg.z_bar
        cert_queue.append((gname, rg.z_bar))
        print(
            f"  [{gname:26s}] NLL={ev_rg.nll:+.4f} (bnd={ev_rg.nll_boundary:+.4f}) "
            f"ECE={ev_rg.ece_pit:.4f} HPD90={ev_rg.cov90_hpd_all:.3f}/{ev_rg.cov90_hpd_boundary:.3f} "
            f"min_z={np.min(rg.z_bar):.2e} ({rg.wall_time:.1f}s)",
            flush=True,
        )

    # 3. Non-conjugate PrO-EFP(Radon-Linear) in full 4,096D pixel/DCT space
    efp_kw = dict(
        l_lf=5, gamma_mom=0.0, n_inner=4, step_jitter=0.15, post_ramp_adapt=True,
        gain_c=0.5, gain_beta=0.75, z_floor=z_floor, m_draw=1024,
    )
    if run_plain_efp:
        ename = "PrO-EFP(Radon,N=8)"
        r_e8 = run_efp_ghmc(model_ls, pc_ls, N=8, T=efp_T, lam=lam, init_mode="prior", seed=seed + 30, **efp_kw)
        ev_e8 = evaluate_mixture_predictions(ds.y_test, r_e8.f_test_draws, r_e8.sigma_draws, method=ename)
        _rec(
            ename, ev_e8,
            {
                "N": 8, "T": efp_T, "delta": r_e8.delta_frozen, "acc": r_e8.accept_tail,
                "drift_DL": bregman_d_l(r_e8.z_final, r_e8.z_bar),
                "min_z_bar": float(np.min(r_e8.z_bar)), "n_floored_z_bar": int(np.sum(r_e8.z_bar < z_floor)),
                "wall_s": r_e8.wall_time, "grads": r_e8.grad_evals,
            },
        )
        z_bars[ename] = r_e8.z_bar
        cert_queue.append((ename, r_e8.z_bar))
        print(
            f"  [{ename:26s}] NLL={ev_e8.nll:+.4f} (bnd={ev_e8.nll_boundary:+.4f}) "
            f"ECE={ev_e8.ece_pit:.4f} HPD90={ev_e8.cov90_hpd_all:.3f}/{ev_e8.cov90_hpd_boundary:.3f} "
            f"d={r_e8.delta_frozen:.3f} acc={r_e8.accept_tail:.2f} ({r_e8.wall_time:.1f}s)",
            flush=True,
        )

    # Adaptive-ladder PT-EFP(Radon-Linear) + Two-Start (Prior vs Bayes)
    pt_name = f"PrO-EFP-PT(Radon,4x{pt_rungs})"
    pt_kw = dict(
        n_cold=4, n_rungs=pt_rungs, T=pt_T, lam=lam, gain_c=pt_gain_c, gain_beta=0.75,
        z_floor=z_floor, l_lf=5, gamma_mom=0.0, n_inner=4, step_jitter=0.15,
        adapt_ladder=True, m_draw=1024,
    )
    r_pt = run_pt_efp_ghmc(model_ls, pc_ls, init_mode="prior", seed=seed + 40, **pt_kw)
    ev_pt = evaluate_mixture_predictions(ds.y_test, r_pt.f_test_draws, r_pt.sigma_draws, method=pt_name)
    _rec(
        pt_name, ev_pt,
        {
            "n_cold": 4, "n_rungs": pt_rungs, "T": pt_T, "gain_c": pt_gain_c,
            "delta": r_pt.delta_frozen, "acc": r_pt.accept_tail, "pt_swap": r_pt.hop_imh_acc,
            "drift_DL": bregman_d_l(r_pt.z_final, r_pt.z_bar),
            "min_z_bar": float(np.min(r_pt.z_bar)), "n_floored_z_bar": int(np.sum(r_pt.z_bar < z_floor)),
            "wall_s": r_pt.wall_time, "grads": r_pt.grad_evals,
        },
    )
    z_bars[pt_name] = r_pt.z_bar
    cert_queue.append((pt_name, r_pt.z_bar))
    print(
        f"  [{pt_name:26s}] NLL={ev_pt.nll:+.4f} (bnd={ev_pt.nll_boundary:+.4f}) "
        f"ECE={ev_pt.ece_pit:.4f} HPD90={ev_pt.cov90_hpd_all:.3f}/{ev_pt.cov90_hpd_boundary:.3f} "
        f"d={r_pt.delta_frozen:.3f} acc={r_pt.accept_tail:.2f} sw={r_pt.hop_imh_acc:.2f} ({r_pt.wall_time:.1f}s)",
        flush=True,
    )

    r_pt_by = run_pt_efp_ghmc(
        model_ls, pc_ls, init_mode="bayes", bayes_init_zetas=r_tb.zeta_draws, seed=seed + 41, **pt_kw
    )
    ev_pt_by = evaluate_mixture_predictions(ds.y_test, r_pt_by.f_test_draws, r_pt_by.sigma_draws, method=f"{pt_name}-BayesInit")
    dl_2s = bregman_d_l(r_pt.z_bar, r_pt_by.z_bar)
    corr_2s = float(np.corrcoef(r_pt.z_bar.ravel(), r_pt_by.z_bar.ravel())[0, 1])
    block["two_start"][pt_name] = {
        "D_L": dl_2s, "corr": corr_2s, "prior_nll": ev_pt.nll, "bayes_nll": ev_pt_by.nll,
    }
    print(
        f"    -> Two-Start {pt_name}: D_L={dl_2s:.2e} corr={corr_2s:.5f} (prior={ev_pt.nll:+.4f}, bayes={ev_pt_by.nll:+.4f})",
        flush=True,
    )

    # Compare z_bar between primary PrO-EFP and every PrO-GP(K_p)
    for cname, z_c in z_bars.items():
        if cname != pt_name:
            block["z_bar_compare"][f"{pt_name}_vs_{cname}"] = {
                "D_L_efp_to_other": bregman_d_l(r_pt.z_bar, z_c),
                "D_L_other_to_efp": bregman_d_l(z_c, r_pt.z_bar),
                "corr": float(np.corrcoef(r_pt.z_bar.ravel(), z_c.ravel())[0, 1]),
                "max_abs": float(np.max(np.abs(r_pt.z_bar - z_c))),
            }

    # 4. Identical 4,096D Ballistic DEO-NRPT Certification on BOTH PrO-EFP AND PrO-GP!
    print(f"  [DEO-NRPT 4096D Certification (4x{cert_rungs}, in=4, keep={cert_keep})]:", flush=True)
    for ic, (cname, z_tgt) in enumerate(cert_queue):
        cert = certify_deo_nrpt(
            model_ls, pc_ls, z_tgt, lam=lam, z_floor=z_floor,
            n_ladders=4, n_rungs=cert_rungs, n_adapt=cert_adapt, n_keep=cert_keep,
            l_lf=5, gamma_mom=0.0, n_inner=4, step_jitter=0.15, m_draw=1024,
            seed=seed + 200 + ic, target_name=cname,
        )
        ev_c = evaluate_mixture_predictions(ds.y_test, cert.f_test_draws, cert.sigma_draws, method=f"FrozenQz({cname})")
        block["certs"][cname] = _cert_dict(cert, ev_c)
        logp_frozen[cname] = ev_c.per_obs_logp
        print(
            f"    {cname:26s}: G_spl={cert.gap_split:+.3e} (plg={cert.gap_plug:.3e}±{cert.jk_se:.1e}) | "
            f"Rhat={cert.rhat_logq:.3f} R16={cert.max_rhat_16:.3f} ESS={cert.median_ess_16:5.1f} RTs={cert.total_round_trips:3d} "
            f"sw=[{cert.min_swap:.2f},{cert.mean_swap:.2f}] | fNLL={ev_c.nll:+.4f} (bnd={ev_c.nll_boundary:+.4f}, "
            f"ECE={ev_c.ece_pit:.4f}, HPD90={ev_c.cov90_hpd_all:.3f}) ({cert.wall_time:.0f}s)",
            flush=True,
        )

    # 5. Paired bootstrap z-scores (cloud and certified frozen Q_{z_bar})
    for cname in logp_cloud:
        if cname != pt_name:
            block["paired_tests"][f"cloud:{pt_name}_vs_{cname}"] = paired_bootstrap_nll_diff(
                logp_cloud[pt_name], logp_cloud[cname]
            )
    for cname in logp_frozen:
        if cname != pt_name:
            block["paired_tests"][f"frozen:{pt_name}_vs_frozen:{cname}"] = paired_bootstrap_nll_diff(
                logp_frozen[pt_name], logp_frozen[cname]
            )
            block["paired_tests"][f"frozen:{pt_name}_vs_cloud:{cname}"] = paired_bootstrap_nll_diff(
                logp_frozen[pt_name], logp_cloud[cname]
            )

    npz_dict = {f"cloud__{k}": v for k, v in logp_cloud.items()}
    npz_dict.update({f"frozen__{k}": v for k, v in logp_frozen.items()})
    np.savez(out_dir / f"per_obs_matched_{block_key}.npz", **npz_dict)
    block["wall_s"] = time.perf_counter() - t0
    return block


def run_pairing_b_block(
    block_key: str,
    smodel: SinogramGPModel,
    gp_sino: GPSinogramResult,
    ds,
    sigma: float,
    lam: float,
    lam_label: str,
    kp_list: Sequence[int],
    run_plain_efp: bool,
    efp_T: int,
    pt_rungs: int,
    pt_T: int,
    pt_gain_c: float,
    cert_rungs: int,
    cert_adapt: int,
    cert_keep: int,
    z_floor: float,
    out_dir: Path,
    seed: int,
) -> Dict[str, Any]:
    """Pairing B: Exact Model-Matched PrO-EFP(Sinogram-GP) vs. PrO-GP(Sinogram)."""
    t0 = time.perf_counter()
    lam_ratio = lam / float(ds.n_train)
    print(
        f"\n================================================================================\n"
        f"[PAIRING B: Sinogram-GP | {block_key}] lam={lam_label} ({lam:.2f}, lam/n={lam_ratio:.5f}) "
        f"| sig={sigma:.5f} | J={smodel.J} (f32_U={smodel.fast_f32_ops}) | K_p={list(kp_list)} "
        f"| PT(4x{pt_rungs},T={pt_T}) | NRPT(4x{cert_rungs},keep={cert_keep})\n"
        f"================================================================================",
        flush=True,
    )

    block: Dict[str, Any] = {
        "pairing": "B_Sinogram_GP",
        "block_key": block_key,
        "sigma": sigma,
        "J": smodel.J,
        "fast_f32_ops": smodel.fast_f32_ops,
        "lam": lam,
        "lam_label": lam_label,
        "lam_ratio": lam_ratio,
        "z_floor": z_floor,
        "methods": {},
        "certs": {},
        "two_start": {},
        "z_bar_compare": {},
        "paired_tests": {},
    }
    logp_cloud: Dict[str, np.ndarray] = {}
    logp_frozen: Dict[str, np.ndarray] = {}
    z_bars: Dict[str, np.ndarray] = {}
    cert_queue: List[Tuple[str, np.ndarray]] = []

    def _rec(k: str, ev, extra=None):
        block["methods"][k] = _ev_dict(ev, extra)
        logp_cloud[k] = ev.per_obs_logp

    # 1. Exact Closed-Form GP-Bayes & GP-Tempered-Bayes (at exact matched sigma)
    mu_b, std_b = exact_gp_bayes_predictive(ds, gp_sino, sigma=sigma, lam_ratio=1.0)
    ev_b = evaluate_mixture_predictions(ds.y_test, mu_b[None, :], std_b[None, :], method="GP-Bayes(Sino)")
    _rec("GP-Bayes(Sino)", ev_b)

    mu_tb, std_tb = exact_gp_bayes_predictive(ds, gp_sino, sigma=sigma, lam_ratio=lam_ratio)
    ev_tb = evaluate_mixture_predictions(ds.y_test, mu_tb[None, :], std_tb[None, :], method="GP-TemperedBayes(Sino)")
    _rec("GP-TemperedBayes(Sino)", ev_tb)
    print(
        f"  [Exact GP-Bayes(Sino)]    full_sig NLL={ev_b.nll:+.4f} (bnd={ev_b.nll_boundary:+.4f}) | "
        f"Tempered(lam/n) NLL={ev_tb.nll:+.4f} (bnd={ev_tb.nll_boundary:+.4f})",
        flush=True,
    )

    # Exact Tempered-Bayes draws for Two-Start BayesInit
    tb_zetas = smodel.sample_exact_tempered_bayes(lam_ratio=lam_ratio, n_draws=64, seed=seed + 1)

    # 2. PrO-GP(Sinogram) Replica-Gibbs across kp_list at EXACT matched (sigma, lam)
    n_burn_gp = 200 if smodel.J < 1000 else 150
    n_keep_gp = 200 if smodel.J < 1000 else 150
    for ik, kp in enumerate(kp_list):
        r_int = int(round(kp * lam / float(ds.n_train)))
        gname = f"PrO-GP(Sino,K={kp},r={r_int})"
        rg = run_pro_gp_replica_gibbs(
            ds, gp_sino, sigma=sigma, K_p=kp, lam=lam,
            n_burn=n_burn_gp, n_keep=n_keep_gp, m_draw=1024, seed=seed + 10 + ik, name=gname,
        )
        ev_rg = evaluate_mixture_predictions(ds.y_test, rg.mu_test_draws, rg.std_test_draws, method=gname)
        _rec(
            gname, ev_rg,
            {
                "K_p": kp, "r_int": r_int, "val_nll": rg.val_nll,
                "min_z_bar": float(np.min(rg.z_bar)), "n_floored_z_bar": int(np.sum(rg.z_bar < z_floor)),
                "wall_s": rg.wall_time,
            },
        )
        z_bars[gname] = rg.z_bar
        cert_queue.append((gname, rg.z_bar))
        print(
            f"  [{gname:26s}] NLL={ev_rg.nll:+.4f} (bnd={ev_rg.nll_boundary:+.4f}) "
            f"ECE={ev_rg.ece_pit:.4f} HPD90={ev_rg.cov90_hpd_all:.3f}/{ev_rg.cov90_hpd_boundary:.3f} "
            f"min_z={np.min(rg.z_bar):.2e} ({rg.wall_time:.1f}s)",
            flush=True,
        )

    # 3. Non-conjugate PrO-EFP(Sinogram-GP)
    if run_plain_efp:
        ename = "PrO-EFP(Sino,N=8)"
        r_e8 = run_sinogram_efp_ghmc(
            smodel, N=8, T=efp_T, lam=lam, gain_c=0.5, gain_beta=0.75, z_floor=z_floor,
            l_lf=5, gamma_mom=0.0, n_inner=4, step_jitter=0.15, post_ramp_adapt=True,
            m_draw=1024, init_mode="prior", seed=seed + 30, name=ename,
        )
        ev_e8 = evaluate_mixture_predictions(ds.y_test, r_e8.mu_test_draws, r_e8.std_test_draws, method=ename)
        _rec(
            ename, ev_e8,
            {
                "N": 8, "T": efp_T, "delta": r_e8.delta_frozen, "acc": r_e8.accept_tail,
                "drift_DL": bregman_d_l(r_e8.z_final, r_e8.z_bar),
                "min_z_bar": r_e8.min_z_bar, "n_floored_z_bar": r_e8.n_floored_z_bar,
                "wall_s": r_e8.wall_time,
            },
        )
        z_bars[ename] = r_e8.z_bar
        cert_queue.append((ename, r_e8.z_bar))
        print(
            f"  [{ename:26s}] NLL={ev_e8.nll:+.4f} (bnd={ev_e8.nll_boundary:+.4f}) "
            f"ECE={ev_e8.ece_pit:.4f} HPD90={ev_e8.cov90_hpd_all:.3f}/{ev_e8.cov90_hpd_boundary:.3f} "
            f"d={r_e8.delta_frozen:.3f} acc={r_e8.accept_tail:.2f} ({r_e8.wall_time:.1f}s)",
            flush=True,
        )

    # Adaptive-ladder PT-EFP(Sinogram-GP) + Two-Start (Prior vs Bayes)
    pt_name = f"PrO-EFP-PT(Sino,4x{pt_rungs})"
    pt_kw = dict(
        n_cold=4, n_rungs=pt_rungs, T=pt_T, lam=lam, gain_c=pt_gain_c, gain_beta=0.75,
        z_floor=z_floor, l_lf=5, gamma_mom=0.0, n_inner=4, step_jitter=0.15,
        adapt_ladder=True, m_draw=1024,
    )
    r_pt = run_sinogram_pt_efp(smodel, init_mode="prior", seed=seed + 40, name=pt_name, **pt_kw)
    ev_pt = evaluate_mixture_predictions(ds.y_test, r_pt.mu_test_draws, r_pt.std_test_draws, method=pt_name)
    _rec(
        pt_name, ev_pt,
        {
            "n_cold": 4, "n_rungs": pt_rungs, "T": pt_T, "gain_c": pt_gain_c,
            "delta": r_pt.delta_frozen, "acc": r_pt.accept_tail, "pt_swap": r_pt.pt_swap,
            "drift_DL": bregman_d_l(r_pt.z_final, r_pt.z_bar),
            "min_z_bar": r_pt.min_z_bar, "n_floored_z_bar": r_pt.n_floored_z_bar,
            "wall_s": r_pt.wall_time,
        },
    )
    z_bars[pt_name] = r_pt.z_bar
    cert_queue.append((pt_name, r_pt.z_bar))
    print(
        f"  [{pt_name:26s}] NLL={ev_pt.nll:+.4f} (bnd={ev_pt.nll_boundary:+.4f}) "
        f"ECE={ev_pt.ece_pit:.4f} HPD90={ev_pt.cov90_hpd_all:.3f}/{ev_pt.cov90_hpd_boundary:.3f} "
        f"d={r_pt.delta_frozen:.3f} acc={r_pt.accept_tail:.2f} sw={r_pt.pt_swap:.2f} ({r_pt.wall_time:.1f}s)",
        flush=True,
    )

    r_pt_by = run_sinogram_pt_efp(
        smodel, init_mode="bayes", bayes_init_zetas=tb_zetas, seed=seed + 41, name=f"{pt_name}-BayesInit", **pt_kw
    )
    ev_pt_by = evaluate_mixture_predictions(ds.y_test, r_pt_by.mu_test_draws, r_pt_by.std_test_draws, method=f"{pt_name}-BayesInit")
    dl_2s = bregman_d_l(r_pt.z_bar, r_pt_by.z_bar)
    corr_2s = float(np.corrcoef(r_pt.z_bar.ravel(), r_pt_by.z_bar.ravel())[0, 1])
    block["two_start"][pt_name] = {
        "D_L": dl_2s, "corr": corr_2s, "prior_nll": ev_pt.nll, "bayes_nll": ev_pt_by.nll,
    }
    print(
        f"    -> Two-Start {pt_name}: D_L={dl_2s:.2e} corr={corr_2s:.5f} (prior={ev_pt.nll:+.4f}, bayes={ev_pt_by.nll:+.4f})",
        flush=True,
    )

    # Compare z_bar between primary PrO-EFP and every PrO-GP(K_p)
    for cname, z_c in z_bars.items():
        if cname != pt_name:
            block["z_bar_compare"][f"{pt_name}_vs_{cname}"] = {
                "D_L_efp_to_other": bregman_d_l(r_pt.z_bar, z_c),
                "D_L_other_to_efp": bregman_d_l(z_c, r_pt.z_bar),
                "corr": float(np.corrcoef(r_pt.z_bar.ravel(), z_c.ravel())[0, 1]),
                "max_abs": float(np.max(np.abs(r_pt.z_bar - z_c))),
            }

    # 4. Identical Sinogram-GP Ballistic DEO-NRPT Certification on BOTH PrO-EFP AND PrO-GP!
    print(f"  [DEO-NRPT Sinogram Certification (4x{cert_rungs}, in=4, keep={cert_keep})]:", flush=True)
    for ic, (cname, z_tgt) in enumerate(cert_queue):
        cert, mu_c, std_c = certify_sinogram_deo_nrpt(
            smodel, z_tgt, lam=lam, z_floor=z_floor,
            n_ladders=4, n_rungs=cert_rungs, n_adapt=cert_adapt, n_keep=cert_keep,
            l_lf=5, gamma_mom=0.0, n_inner=4, step_jitter=0.15, m_draw=1024,
            seed=seed + 200 + ic, target_name=cname,
        )
        ev_c = evaluate_mixture_predictions(ds.y_test, mu_c, std_c, method=f"FrozenQz({cname})")
        block["certs"][cname] = _cert_dict(cert, ev_c)
        logp_frozen[cname] = ev_c.per_obs_logp
        print(
            f"    {cname:26s}: G_spl={cert.gap_split:+.3e} (plg={cert.gap_plug:.3e}±{cert.jk_se:.1e}) | "
            f"Rhat={cert.rhat_logq:.3f} R16={cert.max_rhat_16:.3f} ESS={cert.median_ess_16:5.1f} RTs={cert.total_round_trips:3d} "
            f"sw=[{cert.min_swap:.2f},{cert.mean_swap:.2f}] | fNLL={ev_c.nll:+.4f} (bnd={ev_c.nll_boundary:+.4f}, "
            f"ECE={ev_c.ece_pit:.4f}, HPD90={ev_c.cov90_hpd_all:.3f}) ({cert.wall_time:.0f}s)",
            flush=True,
        )

    # 5. Paired bootstrap z-scores (cloud and certified frozen Q_{z_bar})
    for cname in logp_cloud:
        if cname != pt_name:
            block["paired_tests"][f"cloud:{pt_name}_vs_{cname}"] = paired_bootstrap_nll_diff(
                logp_cloud[pt_name], logp_cloud[cname]
            )
    for cname in logp_frozen:
        if cname != pt_name:
            block["paired_tests"][f"frozen:{pt_name}_vs_frozen:{cname}"] = paired_bootstrap_nll_diff(
                logp_frozen[pt_name], logp_frozen[cname]
            )
            block["paired_tests"][f"frozen:{pt_name}_vs_cloud:{cname}"] = paired_bootstrap_nll_diff(
                logp_frozen[pt_name], logp_cloud[cname]
            )

    npz_dict = {f"cloud__{k}": v for k, v in logp_cloud.items()}
    npz_dict.update({f"frozen__{k}": v for k, v in logp_frozen.items()})
    np.savez(out_dir / f"per_obs_matched_{block_key}.npz", **npz_dict)
    block["wall_s"] = time.perf_counter() - t0
    return block


def main():
    t_all = time.perf_counter()
    out_dir = Path("results/stempo_m64")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / "stempo_matched_pro_gp.json"

    cal = json.loads((out_dir / "stempo_calibration.json").read_text())
    sig = float(cal["sigma_frozen"])
    mu0 = float(cal["mu0"])
    sign = float(cal["best_sign"])
    raw = load_stempo_raw("data/stempo")

    summary: Dict[str, Any] = {
        "calibration": cal,
        "meta": {},
        "blocks": {},
    }

    def _save():
        summary["elapsed_wall_s"] = time.perf_counter() - t_all
        out_json.write_text(json.dumps(summary, indent=2))

    # =========================================================================
    # SPARSE STEMPO (6 dirs x 8 rots, J = 420, n = 3,360, p/n = 1.22)
    # =========================================================================
    sparse_dirs = (0, 8, 16, 23, 31, 39)
    sp_spec = build_stempo_dataset(
        raw, mode="dynamic", sigma=sig, mu0=mu0, angle_sign=sign, train_dir_idxs=sparse_dirs
    )
    ds_sp = sp_spec.dataset
    nf_sp_mean, nf_sp_p95 = simulate_pit_noise_floor(ds_sp.n_test)

    # Pairing A setup (Sparse Radon-Linear, pure float64)
    m_sp_ls = build_stempo_model(sp_spec, M=64, sigma_prior=0.65, forward_mode="linear_signed", fast_f32_ops=False)
    pc_sp_ls = build_subspace_precond(m_sp_ls, K_max=28, max_rank=256, eig_thresh=0.25, precond_mode="prior")
    gp_rad_sp = fit_gp_radon_linear(m_sp_ls, ds_sp)

    # Pairing B setup (Sparse Sinogram-GP, pure float64)
    gp_sino_sp = fit_gp_sinogram(ds_sp, symmetrize=False)
    sm_sp = build_sinogram_gp_efp_model(ds_sp, gp_sino_sp, sigma=sig, fast_f32_ops=False)

    summary["meta"]["sparse"] = {
        "n_train": ds_sp.n_train,
        "j_train": ds_sp.j_train,
        "p_theta": m_sp_ls.p_theta,
        "sigma_frozen": sig,
        "radon_precond_rank": int(pc_sp_ls.Q.shape[1]),
        "radon_max_eig": float(pc_sp_ls.eigvals.max()),
        "radon_sigma_gp": gp_rad_sp.sigma_gp,
        "sino_amp": gp_sino_sp.amp,
        "sino_ell_a": gp_sino_sp.ell_a,
        "sino_ell_r": gp_sino_sp.ell_r,
        "sino_sigma_gp": gp_sino_sp.sigma_gp,
        "sino_max_eig": float(sm_sp.eigvals.max()),
        "pit_noise_floor_mean": nf_sp_mean,
        "pit_noise_floor_p95": nf_sp_p95,
    }
    _save()

    # Sparse Pairing A: lam = n/64 (52.5), n/16 (210.0), n (3360.0)
    summary["blocks"]["sparse_A_lam_n64"] = run_pairing_a_block(
        "sparse_A_lam_n64", m_sp_ls, pc_sp_ls, gp_rad_sp, ds_sp, sigma=sig,
        lam=ds_sp.n_train / 64.0, lam_label="n/64", kp_list=(64,),
        run_plain_efp=True, efp_T=4000, pt_rungs=16, pt_T=3000, pt_gain_c=0.5,
        cert_rungs=16, cert_adapt=600, cert_keep=1500, z_floor=1e-4, out_dir=out_dir, seed=100,
    )
    _save()

    summary["blocks"]["sparse_A_lam_n16"] = run_pairing_a_block(
        "sparse_A_lam_n16", m_sp_ls, pc_sp_ls, gp_rad_sp, ds_sp, sigma=sig,
        lam=ds_sp.n_train / 16.0, lam_label="n/16", kp_list=(16, 32, 64),
        run_plain_efp=True, efp_T=4000, pt_rungs=16, pt_T=3500, pt_gain_c=0.30,
        cert_rungs=16, cert_adapt=600, cert_keep=1500, z_floor=1e-4, out_dir=out_dir, seed=200,
    )
    _save()

    summary["blocks"]["sparse_A_lam_n"] = run_pairing_a_block(
        "sparse_A_lam_n", m_sp_ls, pc_sp_ls, gp_rad_sp, ds_sp, sigma=sig,
        lam=float(ds_sp.n_train), lam_label="n", kp_list=(32, 64),
        run_plain_efp=False, efp_T=0, pt_rungs=32, pt_T=3500, pt_gain_c=0.25,
        cert_rungs=32, cert_adapt=800, cert_keep=1000, z_floor=1e-4, out_dir=out_dir, seed=300,
    )
    _save()

    # Sparse Pairing B: lam = n/64 (52.5), n/16 (210.0), n (3360.0)
    summary["blocks"]["sparse_B_lam_n64"] = run_pairing_b_block(
        "sparse_B_lam_n64", sm_sp, gp_sino_sp, ds_sp, sigma=sig,
        lam=ds_sp.n_train / 64.0, lam_label="n/64", kp_list=(64,),
        run_plain_efp=True, efp_T=4000, pt_rungs=16, pt_T=3000, pt_gain_c=0.5,
        cert_rungs=16, cert_adapt=600, cert_keep=1500, z_floor=1e-4, out_dir=out_dir, seed=400,
    )
    _save()

    summary["blocks"]["sparse_B_lam_n16"] = run_pairing_b_block(
        "sparse_B_lam_n16", sm_sp, gp_sino_sp, ds_sp, sigma=sig,
        lam=ds_sp.n_train / 16.0, lam_label="n/16", kp_list=(16, 32, 64),
        run_plain_efp=True, efp_T=4000, pt_rungs=16, pt_T=3500, pt_gain_c=0.30,
        cert_rungs=16, cert_adapt=600, cert_keep=1500, z_floor=1e-4, out_dir=out_dir, seed=500,
    )
    _save()

    summary["blocks"]["sparse_B_lam_n"] = run_pairing_b_block(
        "sparse_B_lam_n", sm_sp, gp_sino_sp, ds_sp, sigma=sig,
        lam=float(ds_sp.n_train), lam_label="n", kp_list=(32, 64),
        run_plain_efp=False, efp_T=0, pt_rungs=32, pt_T=3500, pt_gain_c=0.25,
        cert_rungs=32, cert_adapt=800, cert_keep=1000, z_floor=1e-4, out_dir=out_dir, seed=600,
    )
    _save()

    # =========================================================================
    # FULL STEMPO (31 dirs x 8 rots, J = 2,170, n = 17,360)
    # =========================================================================
    fl_spec = build_stempo_dataset(
        raw, mode="dynamic", sigma=sig, mu0=mu0, angle_sign=sign, train_dir_idxs=STEMPO_TRAIN_DIR_IDXS
    )
    ds_fl = fl_spec.dataset
    nf_fl_mean, nf_fl_p95 = simulate_pit_noise_floor(ds_fl.n_test)

    # Pairing A setup (Full Radon-Linear, fast_f32_ops=True)
    m_fl_ls = build_stempo_model(fl_spec, M=64, sigma_prior=0.65, forward_mode="linear_signed", fast_f32_ops=True)
    pc_fl_ls = build_subspace_precond(m_fl_ls, K_max=28, max_rank=256, eig_thresh=0.25, precond_mode="prior")
    gp_rad_fl = fit_gp_radon_linear(m_fl_ls, ds_fl)

    # Pairing B setup (Full Sinogram-GP, fast_f32_ops=True)
    gp_sino_fl = fit_gp_sinogram(ds_fl, symmetrize=False)
    sm_fl = build_sinogram_gp_efp_model(ds_fl, gp_sino_fl, sigma=sig, fast_f32_ops=True)

    # CV-sigma Sinogram-GP model (exact sigma_CV = sigma_gp / 4 ~ 0.0341 matching PrO-GP(CV_sig))
    sig_cv_sino = gp_sino_fl.sigma_gp * 0.25
    sm_fl_cv = build_sinogram_gp_efp_model(ds_fl, gp_sino_fl, sigma=sig_cv_sino, fast_f32_ops=True)

    summary["meta"]["full"] = {
        "n_train": ds_fl.n_train,
        "j_train": ds_fl.j_train,
        "p_theta": m_fl_ls.p_theta,
        "sigma_frozen": sig,
        "sigma_cv_sino": sig_cv_sino,
        "radon_precond_rank": int(pc_fl_ls.Q.shape[1]),
        "radon_max_eig": float(pc_fl_ls.eigvals.max()),
        "radon_sigma_gp": gp_rad_fl.sigma_gp,
        "sino_amp": gp_sino_fl.amp,
        "sino_ell_a": gp_sino_fl.ell_a,
        "sino_ell_r": gp_sino_fl.ell_r,
        "sino_sigma_gp": gp_sino_fl.sigma_gp,
        "sino_max_eig": float(sm_fl.eigvals.max()),
        "sino_cv_max_eig": float(sm_fl_cv.eigvals.max()),
        "pit_noise_floor_mean": nf_fl_mean,
        "pit_noise_floor_p95": nf_fl_p95,
    }
    _save()

    # Full Pairing A: lam = n/32 (542.5), n (17360.0) at frozen sigma = 0.09935
    summary["blocks"]["full_A_lam_n32"] = run_pairing_a_block(
        "full_A_lam_n32", m_fl_ls, pc_fl_ls, gp_rad_fl, ds_fl, sigma=sig,
        lam=ds_fl.n_train / 32.0, lam_label="n/32", kp_list=(32, 64),
        run_plain_efp=True, efp_T=3500, pt_rungs=24, pt_T=3000, pt_gain_c=0.35,
        cert_rungs=24, cert_adapt=600, cert_keep=1200, z_floor=1e-4, out_dir=out_dir, seed=700,
    )
    _save()

    summary["blocks"]["full_A_lam_n"] = run_pairing_a_block(
        "full_A_lam_n", m_fl_ls, pc_fl_ls, gp_rad_fl, ds_fl, sigma=sig,
        lam=float(ds_fl.n_train), lam_label="n", kp_list=(32,),
        run_plain_efp=False, efp_T=0, pt_rungs=32, pt_T=2500, pt_gain_c=0.25,
        cert_rungs=32, cert_adapt=700, cert_keep=800, z_floor=1e-4, out_dir=out_dir, seed=800,
    )
    _save()

    # Full Pairing B (frozen sigma = 0.09935): lam = n/32 (542.5), n (17360.0)
    summary["blocks"]["full_B_lam_n32"] = run_pairing_b_block(
        "full_B_lam_n32", sm_fl, gp_sino_fl, ds_fl, sigma=sig,
        lam=ds_fl.n_train / 32.0, lam_label="n/32", kp_list=(32, 64),
        run_plain_efp=True, efp_T=3500, pt_rungs=24, pt_T=3000, pt_gain_c=0.35,
        cert_rungs=24, cert_adapt=600, cert_keep=1200, z_floor=1e-4, out_dir=out_dir, seed=900,
    )
    _save()

    summary["blocks"]["full_B_lam_n"] = run_pairing_b_block(
        "full_B_lam_n", sm_fl, gp_sino_fl, ds_fl, sigma=sig,
        lam=float(ds_fl.n_train), lam_label="n", kp_list=(32,),
        run_plain_efp=False, efp_T=0, pt_rungs=32, pt_T=2500, pt_gain_c=0.25,
        cert_rungs=32, cert_adapt=700, cert_keep=800, z_floor=1e-4, out_dir=out_dir, seed=1000,
    )
    _save()

    # Full Pairing B (CV-selected sigma_CV = sigma_gp / 4 ~ 0.0341): lam = n/32 and lam = n
    summary["blocks"]["full_B_cvsig_lam_n32"] = run_pairing_b_block(
        "full_B_cvsig_lam_n32", sm_fl_cv, gp_sino_fl, ds_fl, sigma=sig_cv_sino,
        lam=ds_fl.n_train / 32.0, lam_label="n/32 (CV_sig)", kp_list=(32,),
        run_plain_efp=False, efp_T=0, pt_rungs=24, pt_T=3000, pt_gain_c=0.30,
        cert_rungs=24, cert_adapt=600, cert_keep=1200, z_floor=1e-6, out_dir=out_dir, seed=1100,
    )
    _save()

    summary["blocks"]["full_B_cvsig_lam_n"] = run_pairing_b_block(
        "full_B_cvsig_lam_n", sm_fl_cv, gp_sino_fl, ds_fl, sigma=sig_cv_sino,
        lam=float(ds_fl.n_train), lam_label="n (CV_sig)", kp_list=(32,),
        run_plain_efp=False, efp_T=0, pt_rungs=32, pt_T=2500, pt_gain_c=0.25,
        cert_rungs=32, cert_adapt=700, cert_keep=800, z_floor=1e-6, out_dir=out_dir, seed=1200,
    )
    _save()

    print(f"\nALL MATCHED PrO-EFP vs PrO-GP STEMPO BENCHMARKS COMPLETE in {summary['elapsed_wall_s']:.1f}s -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
