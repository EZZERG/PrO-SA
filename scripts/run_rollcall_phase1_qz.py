#!/usr/bin/env python3
"""Phase 1 Frozen-Q_z Multimodal MCMC Shootout on 106th Senate (bpv=1.0, lambda=n).

Tests 6 distinct MCMC/SMC recipes on the exact same cached frozen z_bar (from Alg 1 N=8
and MFLD N=64) to establish a converged, certified frozen-Q_z evaluator and separate
sampler non-mixing from dual-coordinate error.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict

import pro_efp.config  # noqa: F401
import jax
import jax.numpy as jnp
import numpy as np

from pro_efp.rollcall.baselines import run_or_load_pscl_ideal, select_distinct_ideal1d_draws
from pro_efp.rollcall.data import load_rollcall_dataset
from pro_efp.rollcall.qz_samplers import (
    NRPTv2Config,
    TemperedSMCConfig,
    build_flat_target,
    make_logdensity_fn,
    pack_theta,
    run_qz_ghmc_meads,
    run_qz_mclmc,
    run_qz_nrpt_v2,
    run_qz_nuts,
    run_qz_pcn_or_infmala,
    run_qz_tempered_smc,
)


RESULTS_ROOT = Path("/home/dev/pro_efp/results/rollcall")


def _strip_arrays(d: Dict[str, Any]) -> Dict[str, Any]:
    out = {}
    for k, v in d.items():
        if isinstance(v, np.ndarray):
            continue
        out[k] = v
    return out


def _verify_custom_vjp_and_kernels(ds, log_z_obs: np.ndarray, item_prec: float) -> None:
    """Verify exact analytic custom_vjp against JAX reverse-mode autodiff to < 1e-12."""
    tgt = build_flat_target(ds, log_z_obs, item_prec=item_prec, lam_scale=1.0)
    logd_vjp = make_logdensity_fn(tgt, tau=0.73)

    def logd_ref(theta):
        x = theta[: tgt.I]
        b = theta[tgt.I : tgt.I + tgt.J]
        a = theta[tgt.I + tgt.J :]
        m = x[:, None] * b[None, :] - a[None, :]
        p = jax.scipy.special.ndtr(tgt.s_mat * m)
        psi = jnp.sum(p * tgt.inv_z_mat)
        lpri = -0.5 * jnp.sum(tgt.prior_prec * theta * theta)
        return 0.73 * psi + lpri

    rng = np.random.default_rng(123)
    th = jnp.asarray(rng.normal(size=tgt.dim), dtype=jnp.float64)
    v1, g1 = jax.value_and_grad(logd_vjp)(th)
    v2, g2 = jax.value_and_grad(logd_ref)(th)
    val_err = float(jnp.abs(v1 - v2))
    grad_err = float(jnp.max(jnp.abs(g1 - g2)))
    print(f"[Verify custom_vjp] val_err={val_err:.3e}, max_grad_err={grad_err:.3e}", flush=True)
    assert val_err < 1e-10 and grad_err < 1e-11, f"vjp mismatch: {val_err}, {grad_err}"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--chamber", type=str, default="senate", choices=["senate", "house"])
    parser.add_argument("--bpv", type=float, default=1.0)
    parser.add_argument("--targets", type=str, default="alg1_N8,mfld_N64", help="Comma-separated target slugs")
    parser.add_argument("--out-subdir", type=str, default="phase1_qz_shootout")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--skip-slow", action="store_true", help="Skip NUTS/MCLMC on House-sized targets")
    args = parser.parse_args()

    bpv_tag = "bpv0p04" if abs(args.bpv - 0.04) < 1e-12 else f"bpv{str(args.bpv).replace('.', 'p')}"
    run_dir = RESULTS_ROOT / f"{args.chamber}_{bpv_tag}"
    out_dir = run_dir / args.out_subdir
    out_dir.mkdir(parents=True, exist_ok=True)

    ds = load_rollcall_dataset(chamber=args.chamber, seed=args.seed)
    ideal1d = run_or_load_pscl_ideal(ds, run_dir / "pscl_ideal_1d", d=1, bpv=args.bpv)
    ref_nll = -ideal1d["log_p_true_test"]

    # Load target log_z_obs vectors
    target_map = {}
    for slug in [s.strip() for s in args.targets.split(",") if s.strip()]:
        npz = np.load(run_dir / f"{slug}.npz")
        if "log_z_bar_obs" in npz:
            target_map[slug] = npz["log_z_bar_obs"]
        else:
            target_map[slug] = npz["log_z_obs"]

    first_slug = next(iter(target_map))
    _verify_custom_vjp_and_kernels(ds, target_map[first_slug], item_prec=args.bpv)

    # Prepare clean initializations (distinct IDEAL-1D draws & exact Gaussian prior draws)
    rng = np.random.default_rng(777 + args.seed)
    prior_std = np.concatenate([np.ones(ds.I), np.full(2 * ds.J, 1.0 / np.sqrt(args.bpv))])
    init32_ideal = pack_theta(*select_distinct_ideal1d_draws(ideal1d, n_draws=32, offset=50))
    init32_prior = rng.normal(size=(32, ds.I + 2 * ds.J)) * prior_std[None, :]
    init8_ideal = pack_theta(*select_distinct_ideal1d_draws(ideal1d, n_draws=8, offset=90))
    init8_prior = rng.normal(size=(8, ds.I + 2 * ds.J)) * prior_std[None, :]
    init16_ideal = pack_theta(*select_distinct_ideal1d_draws(ideal1d, n_draws=16, offset=120))

    all_summary: Dict[str, Any] = {
        "chamber": args.chamber,
        "bpv": args.bpv,
        "targets": {},
    }

    for slug, log_z_obs in target_map.items():
        print(f"\n==================== PHASE 1 Q_z SHOOTOUT: {args.chamber} {bpv_tag} / {slug} ====================", flush=True)
        tgt_out: Dict[str, Any] = {}
        t_dir = out_dir / slug
        t_dir.mkdir(parents=True, exist_ok=True)

        def _save_result(key_name: str, res: Dict[str, Any]) -> None:
            tgt_out[key_name] = _strip_arrays(res)
            np.savez(
                t_dir / f"{key_name}.npz",
                mu_hat=res["mu_hat"],
                log_mu_hat=res["log_mu_hat"],
                pi_hat_test=res["pi_hat_test"],
                log_pi_yea_test=res["log_pi_yea_test"],
                log_pi_nay_test=res["log_pi_nay_test"],
                log_p_true_test=res["log_p_true_test"],
            )
            (t_dir / f"{key_name}.json").write_text(json.dumps(tgt_out[key_name], indent=2), encoding="utf-8")

        # 1. Tempered SMC FIRST (automatically maps the exact tau: 0 -> 1 thermodynamic schedule!)
        smc_cfg = TemperedSMCConfig(
            n_replicates=4,
            n_particles=256 if args.chamber == "senate" else 128,
            ess_target_frac=0.75,
            n_hmc_steps=4,
            n_leapfrog=5,
            use_de_hop=True,
            item_prec=args.bpv,
            seed=args.seed,
        )
        res_smc = run_qz_tempered_smc(
            ds, log_z_obs, config=smc_cfg, ref_nll_ideal1d=ref_nll,
            label=f"Tempered-SMC ({slug})",
        )
        _save_result("tempered_smc", res_smc)

        # 2. Upgraded NRPT-v2 (tau_0 = 0.0 exact prior draws + per-rung M_r^{-1} + Syed ladder seeded by SMC schedule!)
        smc_taus = np.asarray(res_smc["tau_schedule_rep0"], dtype=np.float64)
        nrpt_cfg = NRPTv2Config(
            n_replicates=4,
            n_temps=64 if args.chamber == "senate" else 64,
            tau_min=0.0,
            n_leapfrog=6,
            n_adapt_rounds=3,
            n_adapt_steps_per_round=250,
            n_warmup_equil=400,
            n_keep=3_000 if args.chamber == "senate" else 2_000,
            item_prec=args.bpv,
            seed=args.seed,
        )
        res_nrpt = run_qz_nrpt_v2(
            ds, log_z_obs, config=nrpt_cfg, initial_taus=smc_taus, ref_nll_ideal1d=ref_nll,
            label=f"NRPT-v2 ({slug})",
        )
        _save_result("nrpt_v2", res_nrpt)

        # Direct NRPT vs SMC agreement diagnostic!
        dl_smc_nrpt = float(
            np.mean(
                np.expm1(res_smc["log_mu_hat"] - res_nrpt["log_mu_hat"])
                - (res_smc["log_mu_hat"] - res_nrpt["log_mu_hat"])
            )
        )
        rms_pi_diff = float(np.sqrt(np.mean((res_smc["pi_hat_test"] - res_nrpt["pi_hat_test"]) ** 2)))
        print(
            f"[Ground-Truth Agreement {slug}] SMC vs NRPT-v2: "
            f"NLL {res_smc['nll']:.5f} vs {res_nrpt['nll']:.5f} | "
            f"gap {res_smc['gap_plugin']:.3e} vs {res_nrpt['gap_plugin']:.3e} | "
            f"D_L(mu_smc, mu_nrpt)={dl_smc_nrpt:.3e} | RMS(pi_test)={rms_pi_diff:.4f}",
            flush=True,
        )
        tgt_out["smc_vs_nrpt_agreement"] = {
            "dl_mu_smc_nrpt": dl_smc_nrpt,
            "rms_pi_test_diff": rms_pi_diff,
            "nll_diff": float(res_smc["nll"] - res_nrpt["nll"]),
        }

        # Run full single-temperature kernel benchmark on primary target (alg1_N8) and Senate
        if not args.skip_slow and (slug == first_slug or args.chamber == "senate"):
            # 3a. GHMC + MEADS (diagonal, IDEAL-1D init)
            res_meads_id = run_qz_ghmc_meads(
                ds, log_z_obs, init32_ideal, item_prec=args.bpv,
                n_warmup=2_000, n_keep=4_000, thin=2, low_rank_rank=None, use_de_hop=False,
                ref_nll_ideal1d=ref_nll, label=f"GHMC+MEADS-diag (IDEAL init, {slug})", seed=args.seed,
            )
            _save_result("ghmc_meads_diag_ideal", res_meads_id)

            # 3b. GHMC + MEADS (diagonal + DE mode-hopping, Prior init)
            res_meads_pr = run_qz_ghmc_meads(
                ds, log_z_obs, init32_prior, item_prec=args.bpv,
                n_warmup=2_000, n_keep=4_000, thin=2, low_rank_rank=None, use_de_hop=True, de_every=20,
                ref_nll_ideal1d=ref_nll, label=f"GHMC+MEADS+DE (Prior init, {slug})", seed=args.seed + 1,
            )
            _save_result("ghmc_meads_de_prior", res_meads_pr)

            # 3c. GHMC + MEADS-LRD (low-rank rank=16 + diagonal, IDEAL init)
            res_meads_lrd = run_qz_ghmc_meads(
                ds, log_z_obs, init32_ideal, item_prec=args.bpv,
                n_warmup=2_500, n_keep=4_000, thin=2, low_rank_rank=16, use_de_hop=False,
                ref_nll_ideal1d=ref_nll, label=f"GHMC+MEADS-LRD16 ({slug})", seed=args.seed + 2,
            )
            _save_result("ghmc_meads_lrd16", res_meads_lrd)

            # 4a. Pure pCN (gradient-free, K=16)
            res_pcn = run_qz_pcn_or_infmala(
                ds, log_z_obs, init16_ideal, mode="pcn", item_prec=args.bpv,
                n_warmup=2_000, n_keep=6_000, thin=3, use_de_hop=False,
                ref_nll_ideal1d=ref_nll, label=f"pCN ({slug})", seed=args.seed,
            )
            _save_result("pcn", res_pcn)

            # 4b. Preconditioned inf-MALA + DE mode-hopping (K=16)
            res_infm = run_qz_pcn_or_infmala(
                ds, log_z_obs, init16_ideal, mode="inf_mala", item_prec=args.bpv,
                n_warmup=1_500, n_keep=4_000, thin=2, use_de_hop=True, de_every=20,
                ref_nll_ideal1d=ref_nll, label=f"inf-MALA+DE ({slug})", seed=args.seed,
            )
            _save_result("inf_mala_de", res_infm)

            # 5. Window-Adapted NUTS (BlackJAX, K=8, max L=128)
            res_nuts = run_qz_nuts(
                ds, log_z_obs, init8_ideal, item_prec=args.bpv,
                n_warmup=500, n_keep=1_000, max_num_doublings=7,
                ref_nll_ideal1d=ref_nll, label=f"NUTS-window ({slug})", seed=args.seed,
            )
            _save_result("nuts_window", res_nuts)

            # 6. Adapted-Metric MCLMC (BlackJAX MN2, K=8)
            res_mclmc = run_qz_mclmc(
                ds, log_z_obs, init8_ideal, item_prec=args.bpv,
                n_warmup=2_000, n_keep=4_000, thin=2,
                ref_nll_ideal1d=ref_nll, label=f"MCLMC ({slug})", seed=args.seed,
            )
            _save_result("mclmc", res_mclmc)

        all_summary["targets"][slug] = tgt_out
        (out_dir / "phase1_summary.json").write_text(json.dumps(all_summary, indent=2), encoding="utf-8")

    print(f"\nPhase 1 complete! Saved summary to {out_dir / 'phase1_summary.json'}", flush=True)


if __name__ == "__main__":
    main()
