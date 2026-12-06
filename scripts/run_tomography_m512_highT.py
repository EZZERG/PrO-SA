#!/usr/bin/env python3
"""High-T Follow-up for Simulated 512x512 Tomography (p_theta = 262,144).

Follows `markdowns/PrO-EFP NRPT follow up.md` Item 3:
- Small-n (S=4, n=1,792, lam=1,792):
    Extend PT-EFP(N_cold=1, R=32) from T=25k to T=80k-100k (gain (2.0, 1.0, 500))
    and certify frozen Q_{z_bar} via ballistic 4x32 DEO-NRPT (n_inner=2).
- Large-n (S=64, n=28,672, lam=1,792):
    Extend EFP-GHMC(N=8), EFP-GHMC(N=32) (previously T=8k-10k, S_T ~ 6 < 7)
    with the upgraded universal kernel (blended precond, l_lf=5, gamma_mom=0.0,
    step_jitter=0.15, post_ramp_adapt=True) and PT-EFP(1x16) (previously T=20k)
    to T=25k-50k and certify frozen Q_{z_bar} via 4x32 DEO-NRPT.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
from typing import Any, Dict

import pro_efp.config  # noqa: F401
import numpy as np

from pro_efp.tomography.certify import bregman_d_l, certify_deo_nrpt
from pro_efp.tomography.eval import evaluate_mixture_predictions
from pro_efp.tomography.kernels import (
    run_efp_ghmc,
    run_pt_efp_ghmc,
)
from pro_efp.tomography.model import build_dataset, build_model, build_subspace_precond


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


def _pack(
    run_id: str,
    label: str,
    kind: str,
    regime: str,
    res,
    ev_c,
    cert,
    ev_f,
    inv: Dict[str, float],
    gain_b: float,
) -> Dict[str, Any]:
    return {
        "run_id": run_id,
        "label": label,
        "kind": kind,
        "M": 512,
        "p_theta": 262144,
        "regime": regime,
        "N_cold": res.N,
        "T": res.T,
        "lam": res.lam,
        "gain_c": res.gain_c,
        "gain_beta": res.gain_beta,
        "gain_b": gain_b,
        "rm_invariants": inv,
        "delta": res.delta_frozen,
        "acc": res.accept_tail,
        "pt_swap": res.hop_imh_acc,
        "drift_DL": bregman_d_l(res.z_final, res.z_bar),
        "min_z_bar": res.min_z_bar,
        "n_floored_z_bar": res.n_floored_z_bar,
        "grad_evals": res.grad_evals,
        "solver_wall_s": res.wall_time,
        "cloud_nll": ev_c.nll,
        "cloud_nll_boundary": ev_c.nll_boundary,
        "cloud_nll_static": ev_c.nll_static,
        "cloud_ece_pit": ev_c.ece_pit,
        "cloud_cov90_central": ev_c.cov90_central_all,
        "cloud_cov90_hpd_all": ev_c.cov90_hpd_all,
        "cloud_cov90_hpd_boundary": ev_c.cov90_hpd_boundary,
        "cloud_tail1_sr": ev_c.tail1_surprise_ratio,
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
        "frozen_nll_static": ev_f.nll_static,
        "frozen_ece_pit": ev_f.ece_pit,
        "frozen_cov90_central": ev_f.cov90_central_all,
        "frozen_cov90_hpd_all": ev_f.cov90_hpd_all,
        "frozen_cov90_hpd_boundary": ev_f.cov90_hpd_boundary,
        "frozen_tail1_sr": ev_f.tail1_surprise_ratio,
    }


def _show(rec: Dict[str, Any]) -> None:
    inv = rec["rm_invariants"]
    print(
        f"  [{rec['label']:38s}] S_T={inv['S_T']:.2f} g08/N={inv['gamma_08T_over_N']:.2e}\n"
        f"     cloud={rec['cloud_nll']:+.4f} (bnd={rec['cloud_nll_boundary']:+.4f}, ECE={rec['cloud_ece_pit']:.4f}) "
        f"d={rec['delta']:.3f} acc={rec['acc']:.2f} sw={rec['pt_swap']:.2f} drift={rec['drift_DL']:.2e} ({rec['solver_wall_s']:.0f}s)\n"
        f"     NRPT(4x32): G_spl={rec['gap_split']:+.3e} (plg={rec['gap_plug']:.3e}±{rec['jk_se']:.1e}) "
        f"Rhat={rec['rhat_logq']:.3f} R16={rec['max_rhat_16']:.3f} ESS={rec['median_ess_16']:5.1f} RTs={rec['rts']:3d} "
        f"sw=[{rec['min_swap']:.2f},{rec['mean_swap']:.2f}] | fNLL={rec['frozen_nll']:+.4f} (ECE={rec['frozen_ece_pit']:.4f}, HPD90={rec['frozen_cov90_hpd_all']:.3f}) ({rec['cert_wall_s']:.0f}s)",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", type=str, default="all", choices=["all", "small_n", "large_n"])
    parser.add_argument("--small-pt-T", type=int, default=100_000)
    parser.add_argument("--small-pt-c", type=float, default=2.0)
    parser.add_argument("--large-efp8-T", type=int, default=40_000)
    parser.add_argument("--large-efp32-T", type=int, default=30_000)
    parser.add_argument("--large-efp32-c", type=float, default=2.0)
    parser.add_argument("--large-pt-T", type=int, default=50_000)
    parser.add_argument("--large-pt-c", type=float, default=2.0)
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args()

    t0 = time.perf_counter()
    out_dir = Path("results/tomography_n1")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / "m512_highT_followup.json"

    if out_json.exists() and not args.no_resume:
        summary: Dict[str, Any] = json.loads(out_json.read_text())
        print(f"[Resume] Loaded existing summary from {out_json}", flush=True)
    else:
        summary = {"m512_small_n": {}, "m512_large_n": {}}

    def _save():
        summary["elapsed_wall_s"] = time.perf_counter() - t0
        out_json.write_text(json.dumps(summary, indent=2))

    # =========================================================================
    # PART A: M = 512 SMALL-n (S=4, n=1,792, lam=1,792)
    # =========================================================================
    if args.only in ("all", "small_n"):
        print("================================================================================", flush=True)
        print(f"M = 512 SMALL-n: PT-EFP(1x32, T={args.small_pt_T}) + Ballistic NRPT(4x32, ni=2)", flush=True)
        print("================================================================================", flush=True)
        run_id = f"pt1x32_T{args.small_pt_T // 1000}k"
        if run_id in summary["m512_small_n"]:
            print(f"[Skip cached] small_n/{run_id}", flush=True)
        else:
            ds_sm = build_dataset(scenario="2A", s_train=4, motion_mode="sinusoidal", sigma=0.020)
            m_sm = build_model(ds_sm, M=512, fast_f32_ops=True)
            pc_sm = build_subspace_precond(m_sm, K_max=28, max_rank=256, eig_thresh=0.25, precond_mode="blended")

            inv = _rm_invariants(args.small_pt_T, 1, args.small_pt_c, 1.0, 500.0)
            lbl = f"PT-EFP(1x32) T={args.small_pt_T // 1000}k ({args.small_pt_c},1.0,500)"
            res = run_pt_efp_ghmc(
                m_sm, pc_sm, n_cold=1, n_rungs=32, T=args.small_pt_T, lam=1792.0,
                gain_c=args.small_pt_c, gain_beta=1.0, gain_b=500.0,
                l_lf=3, gamma_mom=0.0, n_inner=1, step_jitter=0.15, adapt_ladder=True,
                init_mode="prior", seed=610,
            )
            ev_c = evaluate_mixture_predictions(ds_sm.y_test, res.f_test_draws, res.sigma_draws, method=lbl)
            cert = certify_deo_nrpt(
                m_sm, pc_sm, res.z_bar, lam=1792.0, n_ladders=4, n_rungs=32,
                n_adapt=500, n_keep=1000, l_lf=4, gamma_mom=0.0, n_inner=2, step_jitter=0.15,
                seed=710, target_name=lbl,
            )
            ev_f = evaluate_mixture_predictions(ds_sm.y_test, cert.f_test_draws, cert.sigma_draws, method=f"FrozenQz({lbl})")
            rec = _pack(run_id, lbl, "pt", "small_n1792_lam1792", res, ev_c, cert, ev_f, inv, 500.0)
            summary["m512_small_n"][run_id] = rec
            np.savez_compressed(
                out_dir / f"per_obs_m512_highT_small_n_{run_id}.npz",
                cloud=ev_c.per_obs_logp,
                frozen=ev_f.per_obs_logp,
                z_bar=res.z_bar,
            )
            _show(rec)
            _save()

    # =========================================================================
    # PART B: M = 512 LARGE-n (S=64, n=28,672, lam=1,792)
    # =========================================================================
    if args.only in ("all", "large_n"):
        print("\n================================================================================", flush=True)
        print(
            f"M = 512 LARGE-n: EFP(N=8, T={args.large_efp8_T}), EFP(N=32, T={args.large_efp32_T}), "
            f"PT-EFP(1x16, T={args.large_pt_T}) + NRPT(4x32)",
            flush=True,
        )
        print("================================================================================", flush=True)

        large_specs = [
            (
                f"efp8_T{args.large_efp8_T // 1000}k",
                f"EFP-GHMC(N=8) T={args.large_efp8_T // 1000}k (2.0,1.0,500)",
                "efp",
                dict(N=8, T=args.large_efp8_T, gain_c=2.0, gain_beta=1.0, gain_b=500.0, l_lf=5, gamma_mom=0.0, n_inner=1, step_jitter=0.15, post_ramp_adapt=True),
                620,
                720,
            ),
            (
                f"efp32_T{args.large_efp32_T // 1000}k",
                f"EFP-GHMC(N=32) T={args.large_efp32_T // 1000}k ({args.large_efp32_c},1.0,500)",
                "efp",
                dict(N=32, T=args.large_efp32_T, gain_c=args.large_efp32_c, gain_beta=1.0, gain_b=500.0, l_lf=5, gamma_mom=0.0, n_inner=1, step_jitter=0.15, post_ramp_adapt=True),
                621,
                721,
            ),
            (
                f"pt1x16_T{args.large_pt_T // 1000}k",
                f"PT-EFP(1x16) T={args.large_pt_T // 1000}k ({args.large_pt_c},1.0,500)",
                "pt",
                dict(n_cold=1, n_rungs=16, T=args.large_pt_T, gain_c=args.large_pt_c, gain_beta=1.0, gain_b=500.0, l_lf=3, gamma_mom=0.0, n_inner=1, step_jitter=0.15, adapt_ladder=True),
                622,
                722,
            ),
        ]

        need_large = [sp for sp in large_specs if sp[0] not in summary["m512_large_n"]]
        if need_large:
            ds_lg = build_dataset(scenario="2A", s_train=64, motion_mode="sinusoidal", sigma=0.020)
            m_lg = build_model(ds_lg, M=512, fast_f32_ops=True)
            pc_lg = build_subspace_precond(m_lg, K_max=28, max_rank=256, eig_thresh=0.25, precond_mode="blended")

            for run_id, lbl, kind, kw, sd_run, sd_cert in large_specs:
                if run_id in summary["m512_large_n"]:
                    print(f"[Skip cached] large_n/{run_id}", flush=True)
                    continue
                n_c = kw["N"] if kind == "efp" else kw["n_cold"]
                inv = _rm_invariants(kw["T"], n_c, kw["gain_c"], kw["gain_beta"], kw["gain_b"])
                if kind == "efp":
                    res = run_efp_ghmc(m_lg, pc_lg, lam=1792.0, init_mode="prior", seed=sd_run, **kw)
                else:
                    res = run_pt_efp_ghmc(m_lg, pc_lg, lam=1792.0, init_mode="prior", seed=sd_run, **kw)
                ev_c = evaluate_mixture_predictions(ds_lg.y_test, res.f_test_draws, res.sigma_draws, method=lbl)
                cert = certify_deo_nrpt(
                    m_lg, pc_lg, res.z_bar, lam=1792.0, n_ladders=4, n_rungs=32,
                    n_adapt=600, n_keep=1500, l_lf=4, gamma_mom=0.0, n_inner=1, step_jitter=0.15,
                    seed=sd_cert, target_name=lbl,
                )
                ev_f = evaluate_mixture_predictions(ds_lg.y_test, cert.f_test_draws, cert.sigma_draws, method=f"FrozenQz({lbl})")
                rec = _pack(run_id, lbl, kind, "large_n28672_lam1792", res, ev_c, cert, ev_f, inv, kw["gain_b"])
                summary["m512_large_n"][run_id] = rec
                np.savez_compressed(
                    out_dir / f"per_obs_m512_highT_large_n_{run_id}.npz",
                    cloud=ev_c.per_obs_logp,
                    frozen=ev_f.per_obs_logp,
                    z_bar=res.z_bar,
                )
                _show(rec)
                _save()
        else:
            print("[Skip cached] All large_n runs complete", flush=True)

    _save()
    print(f"\nHIGH-T M=512 TOMOGRAPHY COMPLETE in {summary['elapsed_wall_s']:.1f}s -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
