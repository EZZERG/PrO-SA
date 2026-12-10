"""Seed-0 Convergence Diagnostic: T = 20,000 vs T = 40,000 at matched N = 16.

Runs all four PrO solvers on MovieLens-1M Seed 0 with matched N = 16 and NO wall-clock cap
(pure step-count matching: T = 20,000 and T = 40,000) and saves all outputs under
`results/movielens_v2/seed0/matched_N16/` so Seed-0 solver outputs for whichever T is chosen
are immediately reusable for the 5-seed benchmark.
"""

from __future__ import annotations

import os
os.environ["XLA_FLAGS"] = ""

import json
from pathlib import Path
import sys
import time
from typing import Any, Dict

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from pro_efp.movielens import configure_jax_movielens

configure_jax_movielens()

import jax.numpy as jnp
import numpy as np

from pro_efp.movielens.data import load_movielens_1m
from pro_efp.movielens.eval import evaluate_predictions
from pro_efp.movielens.model import OrdinalParams
from pro_efp.movielens.ps_baselines_v2 import (
    MFLDV2Config,
    PSMCMCBipartiteConfig,
    PSMCMCJointConfig,
    run_mfld_v2,
    run_ps_mcmc_bipartite_pig,
    run_ps_mcmc_joint,
)
from pro_efp.movielens.pt_efp import (
    MovieLensEFPGHMCConfig,
    _eval_pred_batch,
    bregman_d_l,
    build_edges_for_prior,
    run_movielens_efp_bipartite_inf_ghmc,
    whiten,
)
from run_movielens_v2_benchmark import clean_ord_eval, fit_or_load_phase0_locked, seed_dir


def _eval_last_iterate(final_bank, ds, prior, va, te) -> Dict[str, Any]:
    fa, fb, fU, fV = final_bank
    bk_th = OrdinalParams(
        a=jnp.asarray(fa, dtype=jnp.float64),
        b=jnp.asarray(fb, dtype=jnp.float64),
        U=jnp.asarray(fU, dtype=jnp.float64),
        V=jnp.asarray(fV, dtype=jnp.float64),
    )
    bk_zeta = whiten(bk_th, prior)
    pv_last, _ = _eval_pred_batch(bk_zeta, va, prior, "ordinal")
    pt_last, _ = _eval_pred_batch(bk_zeta, te, prior, "ordinal")
    P_val_last = np.asarray(pv_last, dtype=jnp.float64)
    P_test_last = np.asarray(pt_last, dtype=jnp.float64)
    ev_v = clean_ord_eval(evaluate_predictions(P_val_last, ds.val_y, ds.val_j, ds.polarizing_movie_mask, ds.consensus_movie_mask))
    ev_t = clean_ord_eval(evaluate_predictions(P_test_last, ds.test_y, ds.test_j, ds.polarizing_movie_mask, ds.consensus_movie_mask))
    return {"P_val_last": P_val_last, "P_test_last": P_test_last, "val_eval": ev_v, "test_eval": ev_t}


def main() -> None:
    t_all = time.perf_counter()
    seed = 0
    ds = load_movielens_1m(seed=seed)
    sdir = seed_dir(seed)
    mdir = sdir / "matched_N16"
    mdir.mkdir(parents=True, exist_ok=True)

    prior, th_map, d_blend, bref, meta = fit_or_load_phase0_locked(ds, seed)
    lam_frac = meta["lam_over_n"]
    _, va, te = build_edges_for_prior(ds, prior)

    z_efp_20k = np.load(sdir / "efp_untemp_N16_outputs.npz")["z_bar"]

    # 1. MFLD (N=16, h=0.10): T=20k and T=40k
    for T in (20_000, 40_000):
        slug = f"mfld_N16_T{T // 1000}k"
        jp = mdir / f"{slug}.json"
        if not jp.exists():
            print(f"\n=== [Seed 0 Conv] {slug} (N=16, h=0.10, T={T}) ===", flush=True)
            mcfg = MFLDV2Config(
                n_particles=16, lam_over_n=lam_frac, h_step=0.10,
                wall_budget_seconds=None, n_iters=T,
                k_gauge=4, z_floor=1e-4, likelihood="ordinal", fast_f32_grad=True,
                particle_block=8, chunk_size=100, log_every=4_000, seed=seed,
            )
            mres = run_mfld_v2(ds, prior, d_blend, mcfg, label=f"{slug}-s0")
            ev_v = clean_ord_eval(evaluate_predictions(mres["P_val"], ds.val_y, ds.val_j, ds.polarizing_movie_mask, ds.consensus_movie_mask))
            ev_t = clean_ord_eval(evaluate_predictions(mres["P_test"], ds.test_y, ds.test_j, ds.polarizing_movie_mask, ds.consensus_movie_mask))
            last_ev = _eval_last_iterate(mres["final_bank"], ds, prior, va, te)
            np.savez_compressed(
                mdir / f"{slug}_probs.npz",
                P_val=mres["P_val"], P_test=mres["P_test"], z_bar=mres["z_bar"],
                P_test_last=last_ev["P_test_last"],
            )
            fa, fb, fU, fV = mres["final_bank"]
            np.savez_compressed(mdir / f"{slug}_final_bank.npz", a=fa, b=fb, U=fU, V=fV)
            dl_20 = bregman_d_l(mres["z_bar"], z_efp_20k, 1e-4)
            rec = {
                "method": f"MFLD (N=16, h=0.10, T={T})", "N": 16, "h_step": mres["h_step"],
                "sweeps": mres["sweeps"], "dl_vs_efp_20k": dl_20,
                "val_eval": ev_v, "test_eval": ev_t,
                "last_iter_val": last_ev["val_eval"], "last_iter_test": last_ev["test_eval"],
                "wall_seconds": mres["wall_seconds"],
            }
            jp.write_text(json.dumps(rec, indent=2))
            print(
                f"  [{slug}] Tail NLL={ev_t['nll']:.5f} | Last NLL={last_ev['test_eval']['nll']:.5f} "
                f">5={last_ev['test_eval']['n_gt_5_nats']} | D_L(vs EFP20k)={dl_20:.3e} | wall={mres['wall_seconds']:.1f}s",
                flush=True,
            )

    # 2. PS-MCMC-Bipartite-PiG (N=16): T=20k and T=40k
    for T in (20_000, 40_000):
        slug = f"ps_bip_N16_T{T // 1000}k"
        jp = mdir / f"{slug}.json"
        if not jp.exists():
            print(f"\n=== [Seed 0 Conv] {slug} (N=16, T={T}) ===", flush=True)
            bcfg = PSMCMCBipartiteConfig(
                n_particles=16, lam_over_n=lam_frac,
                wall_budget_seconds=None, n_iters=T,
                l_lf=3, step_jitter=0.15, k_gauge=4, target_accept=0.65, eps_init=0.70,
                adapt_frac=0.40, adapt_sigma=True, likelihood="ordinal", fast_f32_grad=True,
                chunk_size=50, log_every=4_000, seed=seed,
            )
            bres = run_ps_mcmc_bipartite_pig(ds, prior, d_blend, bcfg, label=f"{slug}-s0")
            ev_v = clean_ord_eval(evaluate_predictions(bres["P_val"], ds.val_y, ds.val_j, ds.polarizing_movie_mask, ds.consensus_movie_mask))
            ev_t = clean_ord_eval(evaluate_predictions(bres["P_test"], ds.test_y, ds.test_j, ds.polarizing_movie_mask, ds.consensus_movie_mask))
            last_ev = _eval_last_iterate(bres["final_bank"], ds, prior, va, te)
            np.savez_compressed(
                mdir / f"{slug}_probs.npz",
                P_val=bres["P_val"], P_test=bres["P_test"], z_bar=bres["z_bar"],
                P_test_last=last_ev["P_test_last"],
            )
            fa, fb, fU, fV = bres["final_bank"]
            np.savez_compressed(mdir / f"{slug}_final_bank.npz", a=fa, b=fb, U=fU, V=fV)
            dl_20 = bregman_d_l(bres["z_bar"], z_efp_20k, 1e-4)
            rec = {
                "method": f"PS-MCMC-Bipartite-PiG (N=16, T={T})", "N": 16, "sweeps": bres["sweeps"],
                "acc_u_tail": bres["acc_u_tail"], "acc_v_tail": bres["acc_v_tail"], "dl_vs_efp_20k": dl_20,
                "val_eval": ev_v, "test_eval": ev_t,
                "last_iter_val": last_ev["val_eval"], "last_iter_test": last_ev["test_eval"],
                "wall_seconds": bres["wall_seconds"],
            }
            jp.write_text(json.dumps(rec, indent=2))
            print(
                f"  [{slug}] Tail NLL={ev_t['nll']:.5f} | Last NLL={last_ev['test_eval']['nll']:.5f} "
                f">5={last_ev['test_eval']['n_gt_5_nats']} | D_L(vs EFP20k)={dl_20:.3e} | wall={bres['wall_seconds']:.1f}s",
                flush=True,
            )

    # 3. PS-MCMC-Joint (N=16): T=20k and T=40k
    for T in (20_000, 40_000):
        slug = f"ps_joint_N16_T{T // 1000}k"
        jp = mdir / f"{slug}.json"
        if not jp.exists():
            print(f"\n=== [Seed 0 Conv] {slug} (N=16, T={T}) ===", flush=True)
            jcfg = PSMCMCJointConfig(
                n_particles=16, lam_over_n=lam_frac,
                wall_budget_seconds=None, n_iters=T,
                l_lf=3, step_jitter=0.15, k_gauge=4, target_accept=0.65, eps_init=0.05,
                adapt_frac=0.40, likelihood="ordinal", fast_f32_grad=True,
                chunk_size=50, log_every=4_000, seed=seed,
            )
            jres = run_ps_mcmc_joint(ds, prior, d_blend, jcfg, label=f"{slug}-s0")
            ev_v = clean_ord_eval(evaluate_predictions(jres["P_val"], ds.val_y, ds.val_j, ds.polarizing_movie_mask, ds.consensus_movie_mask))
            ev_t = clean_ord_eval(evaluate_predictions(jres["P_test"], ds.test_y, ds.test_j, ds.polarizing_movie_mask, ds.consensus_movie_mask))
            last_ev = _eval_last_iterate(jres["final_bank"], ds, prior, va, te)
            np.savez_compressed(
                mdir / f"{slug}_probs.npz",
                P_val=jres["P_val"], P_test=jres["P_test"], z_bar=jres["z_bar"],
                P_test_last=last_ev["P_test_last"],
            )
            fa, fb, fU, fV = jres["final_bank"]
            np.savez_compressed(mdir / f"{slug}_final_bank.npz", a=fa, b=fb, U=fU, V=fV)
            dl_20 = bregman_d_l(jres["z_bar"], z_efp_20k, 1e-4)
            rec = {
                "method": f"PS-MCMC-Joint (N=16, T={T})", "N": 16, "sweeps": jres["sweeps"],
                "acc_tail": jres["acc_tail"], "eps_final": jres["eps_final"], "dl_vs_efp_20k": dl_20,
                "val_eval": ev_v, "test_eval": ev_t,
                "last_iter_val": last_ev["val_eval"], "last_iter_test": last_ev["test_eval"],
                "wall_seconds": jres["wall_seconds"],
            }
            jp.write_text(json.dumps(rec, indent=2))
            print(
                f"  [{slug}] Tail NLL={ev_t['nll']:.5f} | Last NLL={last_ev['test_eval']['nll']:.5f} "
                f">5={last_ev['test_eval']['n_gt_5_nats']} | D_L(vs EFP20k)={dl_20:.3e} | wall={jres['wall_seconds']:.1f}s",
                flush=True,
            )

    # 4. PrO-EFP (N=16): T=40k (compare directly against locked T=20k)
    slug = "efp_N16_T40k"
    jp = mdir / f"{slug}.json"
    if not jp.exists():
        print(f"\n=== [Seed 0 Conv] {slug} (N=16, T=40000, beta=1.0) ===", flush=True)
        cfg40 = MovieLensEFPGHMCConfig(
            n_particles=16, n_iters=40_000, n_inner=1, l_lf=3, step_jitter=0.15, k_gauge=4,
            lam_over_n=lam_frac, gain_c=1.5, gain_beta=1.0, gain_b=500.0,
            likelihood="ordinal", fast_f32_grad=True, particle_block=8,
            pred_stride=5, chunk_size=100, log_every=4_000, init_mode="prior", seed=seed,
        )
        res = run_movielens_efp_bipartite_inf_ghmc(ds, prior, d_blend, cfg40, label="efp_untemp_N16_T40k-s0")
        ev_v = clean_ord_eval(evaluate_predictions(res["P_val"], ds.val_y, ds.val_j, ds.polarizing_movie_mask, ds.consensus_movie_mask))
        ev_t = clean_ord_eval(evaluate_predictions(res["P_test"], ds.test_y, ds.test_j, ds.polarizing_movie_mask, ds.consensus_movie_mask))
        last_ev = _eval_last_iterate(res["final_bank"], ds, prior, va, te)
        np.savez_compressed(
            mdir / f"{slug}_outputs.npz",
            z_bar=res["z_bar"], z_final=res["z_final"], P_val=res["P_val"], P_test=res["P_test"],
            P_test_last=last_ev["P_test_last"],
        )
        fa, fb, fU, fV = res["final_bank"]
        np.savez_compressed(mdir / f"{slug}_final_bank.npz", a=fa, b=fb, U=fU, V=fV)
        dl_20 = bregman_d_l(res["z_bar"], z_efp_20k, 1e-4)
        rec = {k: v for k, v in res.items() if k not in ("z_bar", "z_final", "P_val", "P_test", "final_bank", "final_cold_bank")}
        rec["dl_vs_efp_20k"] = dl_20
        rec["val_eval"] = ev_v
        rec["test_eval"] = ev_t
        rec["last_iter_val"] = last_ev["val_eval"]
        rec["last_iter_test"] = last_ev["test_eval"]
        jp.write_text(json.dumps(rec, indent=2))
        print(
            f"  [{slug}] Tail NLL={ev_t['nll']:.5f} | Last NLL={last_ev['test_eval']['nll']:.5f} "
            f"| drift_DL={res['drift_dl']:.2e} | D_L(40k||20k)={dl_20:.3e} | wall={res['wall_seconds']:.1f}s",
            flush=True,
        )

    # Summary comparison against EFP-40k as ultra-sharp reference z*
    z_efp_40k = np.load(mdir / "efp_N16_T40k_outputs.npz")["z_bar"]
    summary: Dict[str, Any] = {}
    pairs = [
        ("efp_N16", sdir / "efp_untemp_N16_outputs.npz", mdir / "efp_N16_T40k_outputs.npz"),
        ("ps_bip_N16", mdir / "ps_bip_N16_T20k_probs.npz", mdir / "ps_bip_N16_T40k_probs.npz"),
        ("ps_joint_N16", mdir / "ps_joint_N16_T20k_probs.npz", mdir / "ps_joint_N16_T40k_probs.npz"),
        ("mfld_N16", mdir / "mfld_N16_T20k_probs.npz", mdir / "mfld_N16_T40k_probs.npz"),
    ]
    print("\n================ 20k vs 40k CONVERGENCE SUMMARY (Seed 0, N=16) ================", flush=True)
    for name, p20, p40 in pairs:
        z20 = np.load(p20)["z_bar"]
        z40 = np.load(p40)["z_bar"]
        dl_20_40 = bregman_d_l(z20, z40, 1e-4)
        dl_20_ref = bregman_d_l(z20, z_efp_40k, 1e-4)
        dl_40_ref = bregman_d_l(z40, z_efp_40k, 1e-4)
        summary[name] = {
            "dl_20k_vs_40k": dl_20_40,
            "dl_20k_vs_efp40k": dl_20_ref,
            "dl_40k_vs_efp40k": dl_40_ref,
        }
        print(
            f"  {name:14s} | D_L(20k||40k)={dl_20_40:.3e} | D_L(20k||EFP40k)={dl_20_ref:.3e} -> D_L(40k||EFP40k)={dl_40_ref:.3e}",
            flush=True,
        )
    (mdir / "conv_20k_vs_40k_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\n[DONE 20k vs 40k CHECK] total_wall={(time.perf_counter() - t_all) / 60.0:.1f} min", flush=True)


if __name__ == "__main__":
    main()
