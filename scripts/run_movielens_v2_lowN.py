"""Matched Low-N (N in {1, 2, 4}, T = 20,000) Runner for MovieLens-1M PrO-EFP v2.

Runs all four PrO solvers at strictly matched N and T = 20,000 sweeps (no wall-clock cap):
  - PrO-EFP (N, T=20k, beta=1.0)
  - PS-MCMC-Bipartite-PiG (N, T=20k)
  - PS-MCMC-Joint (N, T=20k)
  - MFLD (N, h=0.10, T=20k)

Saves outputs cleanly under `results/movielens_v2/seed{s}/matched_N{N}/`.
"""

from __future__ import annotations

import os
os.environ["XLA_FLAGS"] = ""

import argparse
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


def run_low_n_for_seed(seed: int, n_particles: int, n_iters: int = 20_000, lam_over_n_override: float | None = None) -> None:
    t_seed = time.perf_counter()
    N = int(n_particles)
    t_tag = f"T{n_iters // 1000}k"

    ds = load_movielens_1m(seed=seed)
    sdir = seed_dir(seed)
    prior, th_map, d_blend, bref, meta = fit_or_load_phase0_locked(ds, seed)
    lam_frac = float(lam_over_n_override) if lam_over_n_override is not None else float(meta["lam_over_n"])
    lam_tag = f"lam{lam_frac:.3g}_".replace(".", "p") if lam_over_n_override is not None else ""
    mdir = sdir / f"{lam_tag}matched_N{N}"
    mdir.mkdir(parents=True, exist_ok=True)
    _, va, te = build_edges_for_prior(ds, prior)

    print(f"\n======================================================================", flush=True)
    print(f"=== [MATCHED N={N}, T={n_iters}, lam/n={lam_frac:.5f} SOLVERS] SEED {seed} (XLA_FLAGS={os.environ.get('XLA_FLAGS')!r}) ===", flush=True)
    print(f"======================================================================", flush=True)

    ref_npz = sdir / "efp_untemp_N16_outputs.npz"
    z_ref = np.load(ref_npz)["z_bar"] if (lam_over_n_override is None and ref_npz.exists()) else None

    gain_c = 1.8 if N == 1 else 1.5
    pblk = min(N, 8)

    # 1. PrO-EFP
    efp_slug = f"efp_N{N}_{t_tag}"
    efp_p = mdir / f"{efp_slug}.json"
    if not efp_p.exists():
        print(f"\n--- [Seed {seed}] 1/4: PrO-EFP (N={N}, Prior, T={n_iters}, beta=1.0, lam/n={lam_frac:.4f}) ---", flush=True)
        cfg = MovieLensEFPGHMCConfig(
            n_particles=N, n_iters=n_iters, n_inner=1, l_lf=3, step_jitter=0.15, k_gauge=4,
            lam_over_n=lam_frac, gain_c=gain_c, gain_beta=1.0, gain_b=500.0,
            likelihood="ordinal", fast_f32_grad=True, particle_block=pblk,
            pred_stride=5, chunk_size=100, log_every=5_000, init_mode="prior", seed=seed,
        )
        res = run_movielens_efp_bipartite_inf_ghmc(ds, prior, d_blend, cfg, label=f"{efp_slug}-s{seed}")
        ev_v = clean_ord_eval(evaluate_predictions(res["P_val"], ds.val_y, ds.val_j, ds.polarizing_movie_mask, ds.consensus_movie_mask))
        ev_t = clean_ord_eval(evaluate_predictions(res["P_test"], ds.test_y, ds.test_j, ds.polarizing_movie_mask, ds.consensus_movie_mask))
        last_ev = _eval_last_iterate(res["final_bank"], ds, prior, va, te)
        np.savez_compressed(
            mdir / f"{efp_slug}_outputs.npz",
            z_bar=res["z_bar"], z_final=res["z_final"], P_val=res["P_val"], P_test=res["P_test"],
            P_test_last=last_ev["P_test_last"],
        )
        fa, fb, fU, fV = res["final_bank"]
        np.savez_compressed(mdir / f"{efp_slug}_final_bank.npz", a=fa, b=fb, U=fU, V=fV)
        dl_ref = bregman_d_l(res["z_bar"], z_ref, 1e-4) if z_ref is not None else float(res["drift_dl"])
        rec = {k: v for k, v in res.items() if k not in ("z_bar", "z_final", "P_val", "P_test", "final_bank", "final_cold_bank")}
        rec["dl_vs_efp_ref"] = dl_ref
        if z_ref is not None:
            rec["dl_vs_efp_n16"] = dl_ref
        rec["val_eval"] = ev_v
        rec["test_eval"] = ev_t
        rec["last_iter_val"] = last_ev["val_eval"]
        rec["last_iter_test"] = last_ev["test_eval"]
        efp_p.write_text(json.dumps(rec, indent=2))
        print(
            f"  [PrO-EFP N={N} s{seed}] Tail NLL={ev_t['nll']:.5f} Cov80={ev_t['cov80_all']:.3f}({ev_t['cov80_pol']:.3f}) "
            f"| Last={last_ev['test_eval']['nll']:.5f} | drift_DL={res['drift_dl']:.2e} | wall={res['wall_seconds']:.1f}s",
            flush=True,
        )
    if z_ref is None:
        z_ref = np.load(mdir / f"{efp_slug}_outputs.npz")["z_bar"]

    # 2. PS-MCMC-Bipartite-PiG
    ps_b_slug = f"ps_bip_N{N}_{t_tag}"
    ps_b_p = mdir / f"{ps_b_slug}.json"
    if not ps_b_p.exists():
        print(f"\n--- [Seed {seed}] 2/4: PS-MCMC-Bipartite-PiG (N={N}, T={n_iters}) ---", flush=True)
        bcfg = PSMCMCBipartiteConfig(
            n_particles=N, lam_over_n=lam_frac, wall_budget_seconds=None, n_iters=n_iters,
            l_lf=3, step_jitter=0.15, k_gauge=4, target_accept=0.65, eps_init=0.70,
            adapt_frac=0.40, adapt_sigma=True, likelihood="ordinal", fast_f32_grad=True,
            chunk_size=50, log_every=5_000, seed=seed,
        )
        bres = run_ps_mcmc_bipartite_pig(ds, prior, d_blend, bcfg, label=f"{ps_b_slug}-s{seed}")
        ev_v = clean_ord_eval(evaluate_predictions(bres["P_val"], ds.val_y, ds.val_j, ds.polarizing_movie_mask, ds.consensus_movie_mask))
        ev_t = clean_ord_eval(evaluate_predictions(bres["P_test"], ds.test_y, ds.test_j, ds.polarizing_movie_mask, ds.consensus_movie_mask))
        last_ev = _eval_last_iterate(bres["final_bank"], ds, prior, va, te)
        np.savez_compressed(
            mdir / f"{ps_b_slug}_probs.npz",
            P_val=bres["P_val"], P_test=bres["P_test"], z_bar=bres["z_bar"],
            P_test_last=last_ev["P_test_last"],
        )
        fa, fb, fU, fV = bres["final_bank"]
        np.savez_compressed(mdir / f"{ps_b_slug}_final_bank.npz", a=fa, b=fb, U=fU, V=fV)
        dl_ref = bregman_d_l(bres["z_bar"], z_ref, 1e-4)
        rec = {
            "method": f"PS-MCMC-Bipartite-PiG (N={N}, T={n_iters})", "N": N, "sweeps": bres["sweeps"],
            "acc_u_tail": bres["acc_u_tail"], "acc_v_tail": bres["acc_v_tail"], "dl_vs_efp_n16": dl_ref,
            "val_eval": ev_v, "test_eval": ev_t,
            "last_iter_val": last_ev["val_eval"], "last_iter_test": last_ev["test_eval"],
            "wall_seconds": bres["wall_seconds"],
        }
        ps_b_p.write_text(json.dumps(rec, indent=2))
        print(
            f"  [PS-Bip N={N} s{seed}] Tail NLL={ev_t['nll']:.5f} Cov80={ev_t['cov80_all']:.3f}({ev_t['cov80_pol']:.3f}) "
            f">5={ev_t['n_gt_5_nats']} | Last={last_ev['test_eval']['nll']:.5f} | D_L={dl_ref:.2e} | wall={bres['wall_seconds']:.1f}s",
            flush=True,
        )

    # 3. PS-MCMC-Joint
    ps_j_slug = f"ps_joint_N{N}_{t_tag}"
    ps_j_p = mdir / f"{ps_j_slug}.json"
    if not ps_j_p.exists():
        print(f"\n--- [Seed {seed}] 3/4: PS-MCMC-Joint (N={N}, T={n_iters}) ---", flush=True)
        jcfg = PSMCMCJointConfig(
            n_particles=N, lam_over_n=lam_frac, wall_budget_seconds=None, n_iters=n_iters,
            l_lf=3, step_jitter=0.15, k_gauge=4, target_accept=0.65, eps_init=0.08,
            adapt_frac=0.40, likelihood="ordinal", fast_f32_grad=True,
            chunk_size=50, log_every=5_000, seed=seed,
        )
        jres = run_ps_mcmc_joint(ds, prior, d_blend, jcfg, label=f"{ps_j_slug}-s{seed}")
        ev_v = clean_ord_eval(evaluate_predictions(jres["P_val"], ds.val_y, ds.val_j, ds.polarizing_movie_mask, ds.consensus_movie_mask))
        ev_t = clean_ord_eval(evaluate_predictions(jres["P_test"], ds.test_y, ds.test_j, ds.polarizing_movie_mask, ds.consensus_movie_mask))
        last_ev = _eval_last_iterate(jres["final_bank"], ds, prior, va, te)
        np.savez_compressed(
            mdir / f"{ps_j_slug}_probs.npz",
            P_val=jres["P_val"], P_test=jres["P_test"], z_bar=jres["z_bar"],
            P_test_last=last_ev["P_test_last"],
        )
        fa, fb, fU, fV = jres["final_bank"]
        np.savez_compressed(mdir / f"{ps_j_slug}_final_bank.npz", a=fa, b=fb, U=fU, V=fV)
        dl_ref = bregman_d_l(jres["z_bar"], z_ref, 1e-4)
        rec = {
            "method": f"PS-MCMC-Joint (N={N}, T={n_iters})", "N": N, "sweeps": jres["sweeps"],
            "acc_tail": jres["acc_tail"], "eps_final": jres["eps_final"], "dl_vs_efp_n16": dl_ref,
            "val_eval": ev_v, "test_eval": ev_t,
            "last_iter_val": last_ev["val_eval"], "last_iter_test": last_ev["test_eval"],
            "wall_seconds": jres["wall_seconds"],
        }
        ps_j_p.write_text(json.dumps(rec, indent=2))
        print(
            f"  [PS-Joint N={N} s{seed}] Tail NLL={ev_t['nll']:.5f} Cov80={ev_t['cov80_all']:.3f}({ev_t['cov80_pol']:.3f}) "
            f">5={ev_t['n_gt_5_nats']} | Last={last_ev['test_eval']['nll']:.5f} | D_L={dl_ref:.2e} | wall={jres['wall_seconds']:.1f}s",
            flush=True,
        )

    # 4. MFLD
    mf_slug = f"mfld_N{N}_{t_tag}"
    mf_p = mdir / f"{mf_slug}.json"
    if not mf_p.exists():
        print(f"\n--- [Seed {seed}] 4/4: MFLD (N={N}, h=0.10, T={n_iters}) ---", flush=True)
        mcfg = MFLDV2Config(
            n_particles=N, lam_over_n=lam_frac, h_step=0.10, wall_budget_seconds=None, n_iters=n_iters,
            k_gauge=4, z_floor=1e-4, likelihood="ordinal", fast_f32_grad=True,
            particle_block=pblk, chunk_size=100, log_every=5_000, seed=seed,
        )
        mres = run_mfld_v2(ds, prior, d_blend, mcfg, label=f"{mf_slug}-s{seed}")
        ev_v = clean_ord_eval(evaluate_predictions(mres["P_val"], ds.val_y, ds.val_j, ds.polarizing_movie_mask, ds.consensus_movie_mask))
        ev_t = clean_ord_eval(evaluate_predictions(mres["P_test"], ds.test_y, ds.test_j, ds.polarizing_movie_mask, ds.consensus_movie_mask))
        last_ev = _eval_last_iterate(mres["final_bank"], ds, prior, va, te)
        np.savez_compressed(
            mdir / f"{mf_slug}_probs.npz",
            P_val=mres["P_val"], P_test=mres["P_test"], z_bar=mres["z_bar"],
            P_test_last=last_ev["P_test_last"],
        )
        fa, fb, fU, fV = mres["final_bank"]
        np.savez_compressed(mdir / f"{mf_slug}_final_bank.npz", a=fa, b=fb, U=fU, V=fV)
        dl_ref = bregman_d_l(mres["z_bar"], z_ref, 1e-4)
        rec = {
            "method": f"MFLD (N={N}, h=0.10, T={n_iters})", "N": N, "h_step": mres["h_step"],
            "sweeps": mres["sweeps"], "dl_vs_efp_n16": dl_ref,
            "val_eval": ev_v, "test_eval": ev_t,
            "last_iter_val": last_ev["val_eval"], "last_iter_test": last_ev["test_eval"],
            "wall_seconds": mres["wall_seconds"],
        }
        mf_p.write_text(json.dumps(rec, indent=2))
        print(
            f"  [MFLD N={N} s{seed}] Tail NLL={ev_t['nll']:.5f} Cov80={ev_t['cov80_all']:.3f}({ev_t['cov80_pol']:.3f}) "
            f">5={ev_t['n_gt_5_nats']} | Last={last_ev['test_eval']['nll']:.5f} | D_L={dl_ref:.2e} | wall={mres['wall_seconds']:.1f}s",
            flush=True,
        )

    print(f"\n[N={N} SEED {seed} COMPLETE] wall={(time.perf_counter() - t_seed) / 60.0:.1f} min", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--N", nargs="+", type=int, default=[4])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0])
    ap.add_argument("--n-iters", type=int, default=20_000)
    ap.add_argument("--lam-over-n", type=float, default=None)
    args = ap.parse_args()
    t0 = time.perf_counter()
    for n_val in args.N:
        for s in args.seeds:
            run_low_n_for_seed(s, n_particles=n_val, n_iters=args.n_iters, lam_over_n_override=args.lam_over_n)
    print(f"\n[ALL LOW-N RUNS DONE] total_wall={(time.perf_counter() - t0) / 60.0:.1f} min", flush=True)


if __name__ == "__main__":
    main()
