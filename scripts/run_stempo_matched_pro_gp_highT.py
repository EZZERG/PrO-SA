#!/usr/bin/env python3
"""High-T Follow-up for Exact Model-Matched PrO-EFP-PT vs. PrO-GP on Real STEMPO (M = 64).

Follows `markdowns/PrO-EFP NRPT follow up.md` Item 1:
- Do NOT shrink outer dual horizon T to match gradient evaluations.
- Run adaptive-ladder `PrO-EFP-PT` (`NRPT-GHMC`, N_cold=4, n_inner=2, T=25,000 by default)
  satisfying both Robbins-Monro invariants:
    S_T = sum_{t=0}^{T-1} gamma_t in [8, 12]   and   gamma_{0.8T} / N_cold <= 3e-5,
  with Polyak-Ruppert averaging strictly over [2T/3, T).
- Covers all 6 Full STEMPO (n = 17,360) blocks:
    * Sinogram-GP (sigma = 0.09935 & sigma_CV = 0.03409) at lam = n/32 and lam = n
    * Radon-Linear (sigma = 0.09935) at lam = n/32 and lam = n
  plus fast Sparse STEMPO Sinogram-GP blocks (and optional Sparse Radon-Linear).
- Reports native particle-cloud metrics, Two-Start D_L (Prior vs. Bayes), paired
  block-bootstrap z-scores vs. saved PrO-GP / GP-Bayes / prior small-T EFP arrays,
  and certified frozen-Q_{z_bar} DEO-NRPT metrics on all sub-linear lambda blocks.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import time
from typing import Any, Dict, Tuple

import pro_efp.config  # noqa: F401
import numpy as np

from pro_efp.tomography.certify import bregman_d_l, certify_deo_nrpt
from pro_efp.tomography.eval import (
    evaluate_mixture_predictions,
    paired_bootstrap_nll_diff,
)
from pro_efp.tomography.kernels import (
    run_bayes_inf_ghmc,
    run_pt_efp_ghmc,
)
from pro_efp.tomography.model import build_subspace_precond
from pro_efp.tomography.pro_gp import (
    fit_gp_radon_linear,
    fit_gp_sinogram,
)
from pro_efp.tomography.sinogram_efp import (
    SinogramGPModel,
    build_sinogram_gp_efp_model,
    certify_sinogram_deo_nrpt,
    run_sinogram_pt_efp,
)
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


def _paired_vs_saved(
    block_key: str,
    out_dir: Path,
    pt_name: str,
    cloud_logp: np.ndarray,
    frozen_logp: np.ndarray | None,
) -> Dict[str, Any]:
    ref_npz_path = out_dir / f"per_obs_matched_{block_key}.npz"
    tests: Dict[str, Any] = {}
    if not ref_npz_path.exists():
        return tests
    ref = np.load(ref_npz_path)
    for k in ref.files:
        if k.startswith("cloud__"):
            cname = k[len("cloud__"):]
            tests[f"cloud:{pt_name}_vs_saved_cloud:{cname}"] = paired_bootstrap_nll_diff(cloud_logp, ref[k])
            if frozen_logp is not None:
                tests[f"frozen:{pt_name}_vs_saved_cloud:{cname}"] = paired_bootstrap_nll_diff(frozen_logp, ref[k])
        elif k.startswith("frozen__") and frozen_logp is not None:
            cname = k[len("frozen__"):]
            tests[f"frozen:{pt_name}_vs_saved_frozen:{cname}"] = paired_bootstrap_nll_diff(frozen_logp, ref[k])
    return tests


def run_pairing_a_highT(
    block_key: str,
    model_ls,
    pc_ls,
    ds,
    sigma: float,
    lam: float,
    lam_label: str,
    n_cold: int,
    pt_rungs: int,
    pt_T: int,
    n_inner: int,
    gain_c: float,
    gain_beta: float,
    gain_b: float,
    do_cert: bool,
    cert_rungs: int,
    cert_adapt: int,
    cert_keep: int,
    z_floor: float,
    out_dir: Path,
    seed: int,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    lam_ratio = lam / float(ds.n_train)
    inv = _rm_invariants(pt_T, n_cold, gain_c, gain_beta, gain_b)
    pt_name = f"PrO-EFP-PT(Radon,{n_cold}x{pt_rungs},T={pt_T//1000}k)"
    print(
        f"\n================================================================================\n"
        f"[HIGH-T PAIRING A: Radon-Linear | {block_key}] lam={lam_label} ({lam:.2f}) | sig={sigma:.5f}\n"
        f"  PT({n_cold}x{pt_rungs}, T={pt_T}, ni={n_inner}) | gain=({gain_c},{gain_beta},{gain_b}) "
        f"-> S_T={inv['S_T']:.2f}, g08/N={inv['gamma_08T_over_N']:.2e} | cert={do_cert}\n"
        f"================================================================================",
        flush=True,
    )

    # Tempered-Bayes MCMC draws for Two-Start BayesInit
    r_tb = run_bayes_inf_ghmc(
        model_ls, pc_ls, lam_scale=lam_ratio, n_chains=8, n_warmup=1000, n_keep=1200, m_draw=1024, seed=seed + 1
    )

    pt_kw = dict(
        n_cold=n_cold,
        n_rungs=pt_rungs,
        T=pt_T,
        lam=lam,
        gain_c=gain_c,
        gain_beta=gain_beta,
        gain_b=gain_b,
        z_floor=z_floor,
        l_lf=5,
        gamma_mom=0.0,
        n_inner=n_inner,
        step_jitter=0.15,
        adapt_ladder=True,
        m_draw=1024,
    )
    r_pt = run_pt_efp_ghmc(model_ls, pc_ls, init_mode="prior", seed=seed + 40, **pt_kw)
    ev_pt = evaluate_mixture_predictions(ds.y_test, r_pt.f_test_draws, r_pt.sigma_draws, method=pt_name)
    print(
        f"  [{pt_name:34s}] NLL={ev_pt.nll:+.4f} (bnd={ev_pt.nll_boundary:+.4f}) "
        f"ECE={ev_pt.ece_pit:.4f} HPD90={ev_pt.cov90_hpd_all:.3f}/{ev_pt.cov90_hpd_boundary:.3f} "
        f"d={r_pt.delta_frozen:.3f} acc={r_pt.accept_tail:.2f} sw={r_pt.hop_imh_acc:.2f} "
        f"drift={bregman_d_l(r_pt.z_final, r_pt.z_bar):.2e} ({r_pt.wall_time:.1f}s)",
        flush=True,
    )

    r_pt_by = run_pt_efp_ghmc(
        model_ls, pc_ls, init_mode="bayes", bayes_init_zetas=r_tb.zeta_draws, seed=seed + 41, **pt_kw
    )
    ev_pt_by = evaluate_mixture_predictions(ds.y_test, r_pt_by.f_test_draws, r_pt_by.sigma_draws, method=f"{pt_name}-BayesInit")
    dl_2s = bregman_d_l(r_pt.z_bar, r_pt_by.z_bar)
    corr_2s = float(np.corrcoef(r_pt.z_bar.ravel(), r_pt_by.z_bar.ravel())[0, 1])
    print(
        f"    -> Two-Start {pt_name}: D_L={dl_2s:.2e} corr={corr_2s:.5f} "
        f"(prior={ev_pt.nll:+.4f}, bayes={ev_pt_by.nll:+.4f}, wall={r_pt_by.wall_time:.1f}s)",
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
                "n_floored_z_bar": int(np.sum(r_pt.z_bar < z_floor)),
                "wall_s": r_pt.wall_time,
                "grads": r_pt.grad_evals,
            },
        ),
        "two_start": {
            "D_L": dl_2s,
            "corr": corr_2s,
            "prior_nll": ev_pt.nll,
            "bayes_nll": ev_pt_by.nll,
            "bayes_nll_boundary": ev_pt_by.nll_boundary,
            "bayes_ece_pit": ev_pt_by.ece_pit,
            "bayes_wall_s": r_pt_by.wall_time,
        },
        "cert": None,
        "paired_tests": {},
    }

    frozen_logp = None
    if do_cert:
        cert = certify_deo_nrpt(
            model_ls, pc_ls, r_pt.z_bar, lam=lam, z_floor=z_floor,
            n_ladders=4, n_rungs=cert_rungs, n_adapt=cert_adapt, n_keep=cert_keep,
            l_lf=5, gamma_mom=0.0, n_inner=4, step_jitter=0.15, m_draw=1024,
            seed=seed + 200, target_name=pt_name,
        )
        ev_c = evaluate_mixture_predictions(ds.y_test, cert.f_test_draws, cert.sigma_draws, method=f"FrozenQz({pt_name})")
        block["cert"] = _cert_dict(cert, ev_c)
        frozen_logp = ev_c.per_obs_logp
        print(
            f"    [DEO-NRPT 4x{cert_rungs}]: G_spl={cert.gap_split:+.3e} (plg={cert.gap_plug:.3e}±{cert.jk_se:.1e}) | "
            f"Rhat={cert.rhat_logq:.3f} R16={cert.max_rhat_16:.3f} ESS={cert.median_ess_16:5.1f} RTs={cert.total_round_trips:3d} "
            f"sw=[{cert.min_swap:.2f},{cert.mean_swap:.2f}] | fNLL={ev_c.nll:+.4f} (bnd={ev_c.nll_boundary:+.4f}, "
            f"ECE={ev_c.ece_pit:.4f}, HPD90={ev_c.cov90_hpd_all:.3f}) ({cert.wall_time:.0f}s)",
            flush=True,
        )

    block["paired_tests"] = _paired_vs_saved(block_key, out_dir, pt_name, ev_pt.per_obs_logp, frozen_logp)
    npz_payload: Dict[str, np.ndarray] = {
        "cloud__pt_prior": ev_pt.per_obs_logp,
        "cloud__pt_bayes": ev_pt_by.per_obs_logp,
        "z_bar_prior": r_pt.z_bar,
        "z_bar_bayes": r_pt_by.z_bar,
    }
    if frozen_logp is not None:
        npz_payload["frozen__pt_prior"] = frozen_logp
    np.savez_compressed(out_dir / f"per_obs_matched_highT_{block_key}.npz", **npz_payload)
    block["wall_s"] = time.perf_counter() - t0
    return block


def run_pairing_b_highT(
    block_key: str,
    smodel: SinogramGPModel,
    ds,
    sigma: float,
    lam: float,
    lam_label: str,
    n_cold: int,
    pt_rungs: int,
    pt_T: int,
    n_inner: int,
    gain_c: float,
    gain_beta: float,
    gain_b: float,
    do_cert: bool,
    cert_rungs: int,
    cert_adapt: int,
    cert_keep: int,
    z_floor: float,
    out_dir: Path,
    seed: int,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    lam_ratio = lam / float(ds.n_train)
    inv = _rm_invariants(pt_T, n_cold, gain_c, gain_beta, gain_b)
    pt_name = f"PrO-EFP-PT(Sino,{n_cold}x{pt_rungs},T={pt_T//1000}k)"
    print(
        f"\n================================================================================\n"
        f"[HIGH-T PAIRING B: Sinogram-GP | {block_key}] lam={lam_label} ({lam:.2f}) | sig={sigma:.5f} | J={smodel.J}\n"
        f"  PT({n_cold}x{pt_rungs}, T={pt_T}, ni={n_inner}) | gain=({gain_c},{gain_beta},{gain_b}) "
        f"-> S_T={inv['S_T']:.2f}, g08/N={inv['gamma_08T_over_N']:.2e} | cert={do_cert}\n"
        f"================================================================================",
        flush=True,
    )

    tb_zetas = smodel.sample_exact_tempered_bayes(lam_ratio=lam_ratio, n_draws=64, seed=seed + 1)

    pt_kw = dict(
        n_cold=n_cold,
        n_rungs=pt_rungs,
        T=pt_T,
        lam=lam,
        gain_c=gain_c,
        gain_beta=gain_beta,
        gain_b=gain_b,
        z_floor=z_floor,
        l_lf=5,
        gamma_mom=0.0,
        n_inner=n_inner,
        step_jitter=0.15,
        adapt_ladder=True,
        m_draw=1024,
    )
    r_pt = run_sinogram_pt_efp(smodel, init_mode="prior", seed=seed + 40, name=pt_name, **pt_kw)
    ev_pt = evaluate_mixture_predictions(ds.y_test, r_pt.mu_test_draws, r_pt.std_test_draws, method=pt_name)
    print(
        f"  [{pt_name:34s}] NLL={ev_pt.nll:+.4f} (bnd={ev_pt.nll_boundary:+.4f}) "
        f"ECE={ev_pt.ece_pit:.4f} HPD90={ev_pt.cov90_hpd_all:.3f}/{ev_pt.cov90_hpd_boundary:.3f} "
        f"d={r_pt.delta_frozen:.3f} acc={r_pt.accept_tail:.2f} sw={r_pt.pt_swap:.2f} "
        f"drift={bregman_d_l(r_pt.z_final, r_pt.z_bar):.2e} ({r_pt.wall_time:.1f}s)",
        flush=True,
    )

    r_pt_by = run_sinogram_pt_efp(
        smodel, init_mode="bayes", bayes_init_zetas=tb_zetas, seed=seed + 41, name=f"{pt_name}-BayesInit", **pt_kw
    )
    ev_pt_by = evaluate_mixture_predictions(ds.y_test, r_pt_by.mu_test_draws, r_pt_by.std_test_draws, method=f"{pt_name}-BayesInit")
    dl_2s = bregman_d_l(r_pt.z_bar, r_pt_by.z_bar)
    corr_2s = float(np.corrcoef(r_pt.z_bar.ravel(), r_pt_by.z_bar.ravel())[0, 1])
    print(
        f"    -> Two-Start {pt_name}: D_L={dl_2s:.2e} corr={corr_2s:.5f} "
        f"(prior={ev_pt.nll:+.4f}, bayes={ev_pt_by.nll:+.4f}, wall={r_pt_by.wall_time:.1f}s)",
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
                "pt_swap": r_pt.pt_swap,
                "drift_DL": bregman_d_l(r_pt.z_final, r_pt.z_bar),
                "min_z_bar": r_pt.min_z_bar,
                "n_floored_z_bar": r_pt.n_floored_z_bar,
                "wall_s": r_pt.wall_time,
            },
        ),
        "two_start": {
            "D_L": dl_2s,
            "corr": corr_2s,
            "prior_nll": ev_pt.nll,
            "bayes_nll": ev_pt_by.nll,
            "bayes_nll_boundary": ev_pt_by.nll_boundary,
            "bayes_ece_pit": ev_pt_by.ece_pit,
            "bayes_wall_s": r_pt_by.wall_time,
        },
        "cert": None,
        "paired_tests": {},
    }

    frozen_logp = None
    if do_cert:
        cert, mu_c, std_c = certify_sinogram_deo_nrpt(
            smodel, r_pt.z_bar, lam=lam, z_floor=z_floor,
            n_ladders=4, n_rungs=cert_rungs, n_adapt=cert_adapt, n_keep=cert_keep,
            l_lf=5, gamma_mom=0.0, n_inner=4, step_jitter=0.15, m_draw=1024,
            seed=seed + 200, target_name=pt_name,
        )
        ev_c = evaluate_mixture_predictions(ds.y_test, mu_c, std_c, method=f"FrozenQz({pt_name})")
        block["cert"] = _cert_dict(cert, ev_c)
        frozen_logp = ev_c.per_obs_logp
        print(
            f"    [DEO-NRPT Sino 4x{cert_rungs}]: G_spl={cert.gap_split:+.3e} (plg={cert.gap_plug:.3e}±{cert.jk_se:.1e}) | "
            f"Rhat={cert.rhat_logq:.3f} R16={cert.max_rhat_16:.3f} ESS={cert.median_ess_16:5.1f} RTs={cert.total_round_trips:3d} "
            f"sw=[{cert.min_swap:.2f},{cert.mean_swap:.2f}] | fNLL={ev_c.nll:+.4f} (bnd={ev_c.nll_boundary:+.4f}, "
            f"ECE={ev_c.ece_pit:.4f}, HPD90={ev_c.cov90_hpd_all:.3f}) ({cert.wall_time:.0f}s)",
            flush=True,
        )

    block["paired_tests"] = _paired_vs_saved(block_key, out_dir, pt_name, ev_pt.per_obs_logp, frozen_logp)
    npz_payload: Dict[str, np.ndarray] = {
        "cloud__pt_prior": ev_pt.per_obs_logp,
        "cloud__pt_bayes": ev_pt_by.per_obs_logp,
        "z_bar_prior": r_pt.z_bar,
        "z_bar_bayes": r_pt_by.z_bar,
    }
    if frozen_logp is not None:
        npz_payload["frozen__pt_prior"] = frozen_logp
    np.savez_compressed(out_dir / f"per_obs_matched_highT_{block_key}.npz", **npz_payload)
    block["wall_s"] = time.perf_counter() - t0
    return block


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--T", type=int, default=25_000)
    parser.add_argument("--n-cold", type=int, default=4)
    parser.add_argument("--n-inner", type=int, default=2)
    parser.add_argument("--gain-c", type=float, default=2.2)
    parser.add_argument("--gain-beta", type=float, default=1.0)
    parser.add_argument("--gain-b", type=float, default=500.0)
    parser.add_argument("--no-sparse-b", action="store_true")
    parser.add_argument("--include-sparse-a", action="store_true")
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args()

    t_all = time.perf_counter()
    out_dir = Path("results/stempo_m64")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / "stempo_matched_pro_gp_highT.json"

    cal = json.loads((out_dir / "stempo_calibration.json").read_text())
    sig = float(cal["sigma_frozen"])
    mu0 = float(cal["mu0"])
    sign = float(cal["best_sign"])
    raw = load_stempo_raw("data/stempo")

    if out_json.exists() and not args.no_resume:
        summary: Dict[str, Any] = json.loads(out_json.read_text())
        print(f"[Resume] Loaded {len(summary.get('blocks', {}))} completed blocks from {out_json}", flush=True)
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
            "blocks": {},
        }

    def _save():
        summary["elapsed_wall_s"] = time.perf_counter() - t_all
        out_json.write_text(json.dumps(summary, indent=2))

    # =========================================================================
    # PART 1: FULL STEMPO (n = 17,360) — TOP PRIORITY (6 BLOCKS)
    # =========================================================================
    fl_spec = build_stempo_dataset(
        raw, mode="dynamic", sigma=sig, mu0=mu0, angle_sign=sign, train_dir_idxs=STEMPO_TRAIN_DIR_IDXS
    )
    ds_fl = fl_spec.dataset

    gp_sino_fl = fit_gp_sinogram(ds_fl, symmetrize=False)
    sm_fl = build_sinogram_gp_efp_model(ds_fl, gp_sino_fl, sigma=sig, fast_f32_ops=True)
    sig_cv_sino = gp_sino_fl.sigma_gp * 0.25
    sm_fl_cv = build_sinogram_gp_efp_model(ds_fl, gp_sino_fl, sigma=sig_cv_sino, fast_f32_ops=True)

    full_b_specs = [
        ("full_B_lam_n32", sm_fl, sig, ds_fl.n_train / 32.0, "n/32", 24, True, 24, 600, 1200, 1e-4, 900),
        ("full_B_lam_n", sm_fl, sig, float(ds_fl.n_train), "n", 32, False, 32, 0, 0, 1e-4, 1000),
        ("full_B_cvsig_lam_n32", sm_fl_cv, sig_cv_sino, ds_fl.n_train / 32.0, "n/32 (CV_sig)", 24, True, 32, 600, 1500, 1e-6, 1100),
        ("full_B_cvsig_lam_n", sm_fl_cv, sig_cv_sino, float(ds_fl.n_train), "n (CV_sig)", 32, False, 32, 0, 0, 1e-6, 1200),
    ]
    for bk, smod, s_val, lam_v, lam_lbl, pt_r, do_c, c_r, c_ad, c_kp, zf, sd in full_b_specs:
        if bk in summary["blocks"]:
            print(f"[Skip cached] {bk}", flush=True)
            continue
        summary["blocks"][bk] = run_pairing_b_highT(
            bk, smod, ds_fl, sigma=s_val, lam=lam_v, lam_label=lam_lbl,
            n_cold=args.n_cold, pt_rungs=pt_r, pt_T=args.T, n_inner=args.n_inner,
            gain_c=args.gain_c, gain_beta=args.gain_beta, gain_b=args.gain_b,
            do_cert=do_c, cert_rungs=c_r, cert_adapt=c_ad, cert_keep=c_kp,
            z_floor=zf, out_dir=out_dir, seed=sd,
        )
        _save()

    # Full Pairing A (Radon-Linear, 4096D)
    m_fl_ls = build_stempo_model(fl_spec, M=64, sigma_prior=0.65, forward_mode="linear_signed", fast_f32_ops=True)
    pc_fl_ls = build_subspace_precond(m_fl_ls, K_max=28, max_rank=256, eig_thresh=0.25, precond_mode="prior")
    full_a_specs = [
        ("full_A_lam_n32", ds_fl.n_train / 32.0, "n/32", 24, True, 24, 600, 1200, 1e-4, 700),
        ("full_A_lam_n", float(ds_fl.n_train), "n", 32, False, 32, 0, 0, 1e-4, 800),
    ]
    for bk, lam_v, lam_lbl, pt_r, do_c, c_r, c_ad, c_kp, zf, sd in full_a_specs:
        if bk in summary["blocks"]:
            print(f"[Skip cached] {bk}", flush=True)
            continue
        summary["blocks"][bk] = run_pairing_a_highT(
            bk, m_fl_ls, pc_fl_ls, ds_fl, sigma=sig, lam=lam_v, lam_label=lam_lbl,
            n_cold=args.n_cold, pt_rungs=pt_r, pt_T=args.T, n_inner=args.n_inner,
            gain_c=args.gain_c, gain_beta=args.gain_beta, gain_b=args.gain_b,
            do_cert=do_c, cert_rungs=c_r, cert_adapt=c_ad, cert_keep=c_kp,
            z_floor=zf, out_dir=out_dir, seed=sd,
        )
        _save()

    # =========================================================================
    # PART 2: SPARSE STEMPO (n = 3,360) — Fast Sinogram-GP (+ optional Radon-Linear)
    # =========================================================================
    if not args.no_sparse_b or args.include_sparse_a:
        sparse_dirs = (0, 8, 16, 23, 31, 39)
        sp_spec = build_stempo_dataset(
            raw, mode="dynamic", sigma=sig, mu0=mu0, angle_sign=sign, train_dir_idxs=sparse_dirs
        )
        ds_sp = sp_spec.dataset

        if not args.no_sparse_b:
            gp_sino_sp = fit_gp_sinogram(ds_sp, symmetrize=False)
            sm_sp = build_sinogram_gp_efp_model(ds_sp, gp_sino_sp, sigma=sig, fast_f32_ops=False)
            sparse_b_specs = [
                ("sparse_B_lam_n64", ds_sp.n_train / 64.0, "n/64", 16, True, 16, 600, 1500, 1e-4, 400),
                ("sparse_B_lam_n16", ds_sp.n_train / 16.0, "n/16", 16, True, 16, 600, 1500, 1e-4, 500),
                ("sparse_B_lam_n", float(ds_sp.n_train), "n", 32, False, 32, 0, 0, 1e-4, 600),
            ]
            for bk, lam_v, lam_lbl, pt_r, do_c, c_r, c_ad, c_kp, zf, sd in sparse_b_specs:
                if bk in summary["blocks"]:
                    print(f"[Skip cached] {bk}", flush=True)
                    continue
                summary["blocks"][bk] = run_pairing_b_highT(
                    bk, sm_sp, ds_sp, sigma=sig, lam=lam_v, lam_label=lam_lbl,
                    n_cold=args.n_cold, pt_rungs=pt_r, pt_T=args.T, n_inner=args.n_inner,
                    gain_c=args.gain_c, gain_beta=args.gain_beta, gain_b=args.gain_b,
                    do_cert=do_c, cert_rungs=c_r, cert_adapt=c_ad, cert_keep=c_kp,
                    z_floor=zf, out_dir=out_dir, seed=sd,
                )
                _save()

        if args.include_sparse_a:
            m_sp_ls = build_stempo_model(sp_spec, M=64, sigma_prior=0.65, forward_mode="linear_signed", fast_f32_ops=False)
            pc_sp_ls = build_subspace_precond(m_sp_ls, K_max=28, max_rank=256, eig_thresh=0.25, precond_mode="prior")
            sparse_a_specs = [
                ("sparse_A_lam_n64", ds_sp.n_train / 64.0, "n/64", 16, True, 16, 600, 1500, 1e-4, 100),
                ("sparse_A_lam_n16", ds_sp.n_train / 16.0, "n/16", 16, True, 16, 600, 1500, 1e-4, 200),
                ("sparse_A_lam_n", float(ds_sp.n_train), "n", 32, False, 32, 0, 0, 1e-4, 300),
            ]
            for bk, lam_v, lam_lbl, pt_r, do_c, c_r, c_ad, c_kp, zf, sd in sparse_a_specs:
                if bk in summary["blocks"]:
                    print(f"[Skip cached] {bk}", flush=True)
                    continue
                summary["blocks"][bk] = run_pairing_a_highT(
                    bk, m_sp_ls, pc_sp_ls, ds_sp, sigma=sig, lam=lam_v, lam_label=lam_lbl,
                    n_cold=args.n_cold, pt_rungs=pt_r, pt_T=args.T, n_inner=args.n_inner,
                    gain_c=args.gain_c, gain_beta=args.gain_beta, gain_b=args.gain_b,
                    do_cert=do_c, cert_rungs=c_r, cert_adapt=c_ad, cert_keep=c_kp,
                    z_floor=zf, out_dir=out_dir, seed=sd,
                )
                _save()

    _save()
    print(f"\nHIGH-T STEMPO MATCHED VS PRO-GP COMPLETE in {summary['elapsed_wall_s']:.1f}s -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
