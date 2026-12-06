#!/usr/bin/env python3
"""High-T Follow-up for Nonlinear Positive-exp(theta) Real-Data STEMPO (M = 64).

Follows `markdowns/PrO-EFP NRPT follow up.md` Item 2:
- Re-runs adaptive-ladder `PT-EFP` (`NRPT-GHMC`) at high outer horizon `T >= 20,000`
  (default T = 25,000, N_cold = 4, n_inner = 2, gain (2.2, 1.0, 500) -> S_T = 8.65,
  gamma_{0.8T}/4 = 2.68e-5) across ALL 4 regimes:
    * Sparse & Full  x  {lambda = sqrt(n) [R = 16],  lambda = 4*sqrt(n) [R = 24]}
- Runs Two-Start (`Prior` vs. `Bayes`) convergence check on all 4 regimes.
- Certifies frozen Q_{z_bar} via ballistic DEO-NRPT (`4 x cert_rungs, n_inner=4, n_keep=1500`).
- Computes paired block-bootstrap z-scores directly against saved baselines in
  `results/stempo_m64/per_obs_converged_<regime>.npz`.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import time
from typing import Any, Dict, Sequence

import pro_efp.config  # noqa: F401
import numpy as np

from pro_efp.tomography.certify import bregman_d_l, certify_deo_nrpt
from pro_efp.tomography.eval import (
    build_gaussian_match_params,
    evaluate_mixture_predictions,
    paired_bootstrap_nll_diff,
)
from pro_efp.tomography.kernels import (
    run_bayes_inf_ghmc,
    run_pt_efp_ghmc,
)
from pro_efp.tomography.model import build_subspace_precond
from pro_efp.tomography.stempo import (
    STEMPO_TRAIN_DIR_IDXS,
    build_stempo_dataset,
    build_stempo_model,
    load_stempo_raw,
)


def _rm_invariants(T: int, n_cold: int, c: float, beta: float, b: float) -> Dict[str, float]:
    t = np.arange(T, dtype=np.float64)
    g = np.minimum(1.0, c * ((t + b) ** (-beta)))
    g_08 = float(min(1.0, c * ((0.8 * T + b) ** (-beta))))
    t_ramp = max(1, int(0.10 * T))
    return {
        "S_T": float(np.sum(g)),
        "S_post_ramp": float(np.sum(g[t_ramp:])),
        "gamma_0": float(g[0]),
        "gamma_08T": g_08,
        "gamma_08T_over_N": g_08 / float(n_cold),
    }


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


def run_regime_highT(
    regime_key: str,
    model,
    pc,
    ds,
    lam: float,
    lam_label: str,
    n_cold: int,
    pt_rungs: int,
    cert_rungs: int,
    pt_T: int,
    n_inner: int,
    gain_c: float,
    gain_beta: float,
    gain_b: float,
    out_dir: Path,
    seed: int,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    lam_ratio = lam / float(ds.n_train)
    inv = _rm_invariants(pt_T, n_cold, gain_c, gain_beta, gain_b)
    pt_name = f"PT-EFP({n_cold}x{pt_rungs},T={pt_T//1000}k)"
    print(
        f"\n================================================================================\n"
        f"[HIGH-T NONLINEAR STEMPO | {regime_key}] lam={lam_label} ({lam:.2f}, lam/n={lam_ratio:.4f})\n"
        f"  PT({n_cold}x{pt_rungs}, T={pt_T}, ni={n_inner}) | gain=({gain_c},{gain_beta},{gain_b}) "
        f"-> S_T={inv['S_T']:.2f}, g08/N={inv['gamma_08T_over_N']:.2e} | NRPT(4x{cert_rungs})\n"
        f"================================================================================",
        flush=True,
    )

    # Tempered-Bayes draws for Two-Start BayesInit
    r_tb = run_bayes_inf_ghmc(model, pc, lam_scale=lam_ratio, n_chains=8, n_warmup=1200, n_keep=1500, seed=seed + 1)

    pt_kw = dict(
        n_cold=n_cold,
        n_rungs=pt_rungs,
        T=pt_T,
        lam=lam,
        gain_c=gain_c,
        gain_beta=gain_beta,
        gain_b=gain_b,
        l_lf=5,
        gamma_mom=0.0,
        n_inner=n_inner,
        step_jitter=0.15,
        adapt_ladder=True,
        m_draw=1024,
    )
    r_pt = run_pt_efp_ghmc(model, pc, init_mode="prior", seed=seed + 40, **pt_kw)
    ev_pt = evaluate_mixture_predictions(ds.y_test, r_pt.f_test_draws, r_pt.sigma_draws, method=pt_name)
    print(
        f"  [{pt_name:28s}] NLL={ev_pt.nll:+.4f} (bnd={ev_pt.nll_boundary:+.4f}) "
        f"ECE={ev_pt.ece_pit:.4f} HPD90={ev_pt.cov90_hpd_all:.3f}/{ev_pt.cov90_hpd_boundary:.3f} "
        f"d={r_pt.delta_frozen:.3f} acc={r_pt.accept_tail:.2f} sw={r_pt.hop_imh_acc:.2f} "
        f"drift={bregman_d_l(r_pt.z_final, r_pt.z_bar):.2e} ({r_pt.wall_time:.1f}s)",
        flush=True,
    )

    r_pt_by = run_pt_efp_ghmc(model, pc, init_mode="bayes", bayes_init_zetas=r_tb.zeta_draws, seed=seed + 41, **pt_kw)
    ev_pt_by = evaluate_mixture_predictions(ds.y_test, r_pt_by.f_test_draws, r_pt_by.sigma_draws, method=f"{pt_name}-BayesInit")
    dl_pt = bregman_d_l(r_pt.z_bar, r_pt_by.z_bar)
    corr_pt = float(np.corrcoef(r_pt.z_bar.ravel(), r_pt_by.z_bar.ravel())[0, 1])
    print(
        f"    -> Two-Start {pt_name}: D_L={dl_pt:.2e} corr={corr_pt:.5f} "
        f"(prior={ev_pt.nll:+.4f}, bayes={ev_pt_by.nll:+.4f}, wall={r_pt_by.wall_time:.1f}s)",
        flush=True,
    )

    gm_mu, gm_sig = build_gaussian_match_params(r_pt.f_test_draws, r_pt.sigma_draws)
    ev_gm = evaluate_mixture_predictions(ds.y_test, gm_mu, gm_sig, method="EFP-Gaussian-Match")

    cert = certify_deo_nrpt(
        model, pc, r_pt.z_bar, lam=lam, n_ladders=4, n_rungs=cert_rungs,
        n_adapt=600, n_keep=1500, l_lf=5, gamma_mom=0.0, n_inner=4, step_jitter=0.15,
        m_draw=1024, seed=seed + 300, target_name=pt_name,
    )
    ev_c = evaluate_mixture_predictions(ds.y_test, cert.f_test_draws, cert.sigma_draws, method=f"FrozenQz({pt_name})")
    print(
        f"    [DEO-NRPT 4x{cert_rungs}]: G_spl={cert.gap_split:+.3e} (plg={cert.gap_plug:.3e}±{cert.jk_se:.1e}) | "
        f"Rhat={cert.rhat_logq:.3f} R16={cert.max_rhat_16:.3f} ESS={cert.median_ess_16:5.1f} RTs={cert.total_round_trips:3d} "
        f"sw=[{cert.min_swap:.2f},{cert.mean_swap:.2f}] | fNLL={ev_c.nll:+.4f} (bnd={ev_c.nll_boundary:+.4f}, "
        f"ECE={ev_c.ece_pit:.4f}, HPD90={ev_c.cov90_hpd_all:.3f}) ({cert.wall_time:.0f}s)",
        flush=True,
    )

    # Paired bootstrap vs saved converged baselines
    paired_tests: Dict[str, Any] = {}
    paired_tests[f"cloud:{pt_name}_vs_GaussianMatch"] = paired_bootstrap_nll_diff(ev_pt.per_obs_logp, ev_gm.per_obs_logp)
    ref_npz_path = out_dir / f"per_obs_converged_{regime_key}.npz"
    if ref_npz_path.exists():
        ref = np.load(ref_npz_path)
        for other in (
            "Bayes", "Tempered-Bayes", "Bayes-LearnSigma",
            "PrO-GP(Sinogram,matched_sig)", "PrO-GP(Radon,matched_sig)",
            "PS-MCMC-Joint(N=8)", "PS-MCMC-Gibbs(N=8)", "PS-MCMC-Joint(N=32)",
            "EFP-GHMC(N=8)", "PT-EFP(4x16)", "PT-EFP(4x24)",
        ):
            ck = f"cloud__{other}"
            fk = f"frozen__{other}"
            if ck in ref.files:
                paired_tests[f"cloud:{pt_name}_vs_saved_cloud:{other}"] = paired_bootstrap_nll_diff(ev_pt.per_obs_logp, ref[ck])
                paired_tests[f"frozen:{pt_name}_vs_saved_cloud:{other}"] = paired_bootstrap_nll_diff(ev_c.per_obs_logp, ref[ck])
            if fk in ref.files:
                paired_tests[f"frozen:{pt_name}_vs_saved_frozen:{other}"] = paired_bootstrap_nll_diff(ev_c.per_obs_logp, ref[fk])

    np.savez_compressed(
        out_dir / f"per_obs_converged_highT_{regime_key}.npz",
        cloud__pt_prior=ev_pt.per_obs_logp,
        cloud__pt_bayes=ev_pt_by.per_obs_logp,
        cloud__gaussian_match=ev_gm.per_obs_logp,
        frozen__pt_prior=ev_c.per_obs_logp,
        z_bar_prior=r_pt.z_bar,
        z_bar_bayes=r_pt_by.z_bar,
    )

    return {
        "regime_key": regime_key,
        "lam_label": lam_label,
        "lam": lam,
        "lam_ratio": lam_ratio,
        "pt_rungs": pt_rungs,
        "cert_rungs": cert_rungs,
        "rm_invariants": inv,
        "pt_name": pt_name,
        "method": _ev_dict(
            ev_pt,
            {
                "n_cold": n_cold,
                "n_rungs": pt_rungs,
                "T": pt_T,
                "n_inner": n_inner,
                "gain_c": gain_c,
                "gain_beta": gain_beta,
                "gain_b": gain_b,
                "delta": r_pt.delta_frozen,
                "acc": r_pt.accept_tail,
                "pt_swap": r_pt.hop_imh_acc,
                "drift_DL": bregman_d_l(r_pt.z_final, r_pt.z_bar),
                "min_z_bar": float(np.min(r_pt.z_bar)),
                "n_floored_z_bar": int(np.sum(r_pt.z_bar < 1e-4)),
                "wall_s": r_pt.wall_time,
                "grads": r_pt.grad_evals,
            },
        ),
        "gaussian_match": _ev_dict(ev_gm),
        "two_start": {
            "D_L": dl_pt,
            "corr": corr_pt,
            "prior_nll": ev_pt.nll,
            "bayes_nll": ev_pt_by.nll,
            "bayes_nll_boundary": ev_pt_by.nll_boundary,
            "bayes_ece_pit": ev_pt_by.ece_pit,
            "bayes_wall_s": r_pt_by.wall_time,
        },
        "cert": _cert_dict(cert, ev_c),
        "paired_tests": paired_tests,
        "wall_s": time.perf_counter() - t0,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--T", type=int, default=25_000)
    parser.add_argument("--n-cold", type=int, default=4)
    parser.add_argument("--n-inner", type=int, default=2)
    parser.add_argument("--gain-c", type=float, default=2.2)
    parser.add_argument("--gain-beta", type=float, default=1.0)
    parser.add_argument("--gain-b", type=float, default=500.0)
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args()

    t_all = time.perf_counter()
    out_dir = Path("results/stempo_m64")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / "stempo_m64_converged_highT.json"

    cal = json.loads((out_dir / "stempo_calibration.json").read_text())
    sig = float(cal["sigma_frozen"])
    mu0 = float(cal["mu0"])
    sign = float(cal["best_sign"])
    raw = load_stempo_raw("data/stempo")

    if out_json.exists() and not args.no_resume:
        summary: Dict[str, Any] = json.loads(out_json.read_text())
        print(f"[Resume] Loaded {len(summary.get('regimes', {}))} completed regimes from {out_json}", flush=True)
    else:
        summary = {
            "config": {
                "T": args.T,
                "n_cold": args.n_cold,
                "n_inner": args.n_inner,
                "gain_c": args.gain_c,
                "gain_beta": args.gain_beta,
                "gain_b": args.gain_b,
                "rm_invariants": _rm_invariants(args.T, args.n_cold, args.gain_c, args.gain_beta, args.gain_b),
            },
            "calibration": cal,
            "regimes": {},
        }

    def _save():
        summary["elapsed_wall_s"] = time.perf_counter() - t_all
        out_json.write_text(json.dumps(summary, indent=2))

    # PART A: SPARSE STEMPO (pure float64, n = 3,360)
    sparse_dirs = (0, 8, 16, 23, 31, 39)
    sp_spec = build_stempo_dataset(raw, mode="dynamic", sigma=sig, mu0=mu0, angle_sign=sign, train_dir_idxs=sparse_dirs)
    ds_sp = sp_spec.dataset
    m_sp = build_stempo_model(sp_spec, M=64, sigma_prior=0.65, forward_mode="linear", fast_f32_ops=False)
    pc_sp = build_subspace_precond(m_sp, K_max=28, max_rank=256, eig_thresh=0.25, precond_mode="blended")

    for rk, lam_v, lam_lbl, pt_r, cert_r, sd in [
        ("sparse_sqrt_n", math.sqrt(ds_sp.n_train), "sqrt(n)", 16, 16, 100),
        ("sparse_4sqrt_n", 4.0 * math.sqrt(ds_sp.n_train), "4*sqrt(n)", 24, 24, 200),
    ]:
        if rk in summary["regimes"]:
            print(f"[Skip cached] {rk}", flush=True)
            continue
        summary["regimes"][rk] = run_regime_highT(
            rk, m_sp, pc_sp, ds_sp, lam=lam_v, lam_label=lam_lbl,
            n_cold=args.n_cold, pt_rungs=pt_r, cert_rungs=cert_r, pt_T=args.T, n_inner=args.n_inner,
            gain_c=args.gain_c, gain_beta=args.gain_beta, gain_b=args.gain_b, out_dir=out_dir, seed=sd,
        )
        _save()

    # PART B: FULL STEMPO (fast_f32_ops=True, n = 17,360)
    fl_spec = build_stempo_dataset(raw, mode="dynamic", sigma=sig, mu0=mu0, angle_sign=sign, train_dir_idxs=STEMPO_TRAIN_DIR_IDXS)
    ds_fl = fl_spec.dataset
    m_fl = build_stempo_model(fl_spec, M=64, sigma_prior=0.65, forward_mode="linear", fast_f32_ops=True)
    pc_fl = build_subspace_precond(m_fl, K_max=28, max_rank=256, eig_thresh=0.25, precond_mode="blended")

    for rk, lam_v, lam_lbl, pt_r, cert_r, sd in [
        ("full_sqrt_n", math.sqrt(ds_fl.n_train), "sqrt(n)", 16, 16, 300),
        ("full_4sqrt_n", 4.0 * math.sqrt(ds_fl.n_train), "4*sqrt(n)", 24, 32, 400),
    ]:
        if rk in summary["regimes"]:
            print(f"[Skip cached] {rk}", flush=True)
            continue
        summary["regimes"][rk] = run_regime_highT(
            rk, m_fl, pc_fl, ds_fl, lam=lam_v, lam_label=lam_lbl,
            n_cold=args.n_cold, pt_rungs=pt_r, cert_rungs=cert_r, pt_T=args.T, n_inner=args.n_inner,
            gain_c=args.gain_c, gain_beta=args.gain_beta, gain_b=args.gain_b, out_dir=out_dir, seed=sd,
        )
        _save()

    _save()
    print(f"\nHIGH-T NONLINEAR STEMPO COMPLETE in {summary['elapsed_wall_s']:.1f}s -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
