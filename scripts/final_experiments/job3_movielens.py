#!/usr/bin/env python3
"""Job 3 — MovieLens-1M (dim = 27,882, n_train = 798,742, lambda = sqrt(n*p) ≈ 0.1868n).

Clean, self-contained, per-task atomically saved & resumable entrypoint fulfilling
`markdowns/final_experiments_hopefully.md` (Job 3):

CRITICAL: Sets `XLA_FLAGS=""` BEFORE importing JAX so sparse `segment_sum` ops run at full GPU
speed while strict IEEE `float64` (`jax_enable_x64=True`) is enforced by `configure_jax_movielens()`.

- Seeds: 10 independent 80/10/10 splits (`0..9` default via `--seeds`), **Seed 0 Gate runs first**!
- Model: Rank-2 Ordinal Probit (`sigma_b=0.50, sigma_lat=0.60, sigma_0=0.60`, Phase-0
  train-calibrated cutpoints `tau1, tau4`; `tau2=2.5, tau3=3.5`), `lambda = sqrt(n*p) ≈ 0.186835*n`.
- STRIDE (`a = 2.0, b = 500`):
    * Verified-family kernel (Seed 0): `STRIDE-NRPT` (`Bipartite-PT-EFP`, `N=1, R=128, n_inner=1, L=3, s_it=1, T=20k`).
    * Multi-seed full-batch (`N=1`, Seeds `0..9`): Untempered `STRIDE` (`bipartite inf-GHMC`,
      `N=1, L=3, k_gauge=4`): primary `s_it=1, T=100k` (checkpoint at `T=20k`) + extra `s_it=2`
      curve (`T=50k` matched transitions by default, or `100k` via `--s2-iters 100000`).
    * Minibatch reference (`MB-STRIDE`, Seeds `0..9`): `b=256, h_ep=0.35, use_map_cv=False, gain_a=2.0`,
      at `N=16` and `N=64` (optional `N=1` via `--include-mb-n1`): primary `s_it=1, E_tr=360`
      (checkpoint `180`) + extra `s_it=2, E_tr=240` (checkpoint `120`).
- Baselines (`T = 20k`, capped at `N = 16` + Seed-0 `MFLD N = 64`):
    * Bayes: `Bayes-D2` (sigma_0=0.60), `Tempered-Bayes-D2` (eta=0.25), `Bayes-D2-Flex` (learnt sigma_0),
      `Bayes-D10-Flex` (rank 10, learnt sigma_0).
    * Particle PrO: `PP-MCMC-Bip` (`N=1, 16`), `PP-MCMC-Joint` (`N=1, 16`), `MFLD` (`N=1, 16`,
      plus Seed-0 `MFLD N=64` scaling check).
- Certifier (Bidirectional `SMCv3`: `Bias-Ref, WF=False, L=6, M=16, ess=0.80, k=(2,8,18,22), l_lf=5, K1..K5`):
    * Seed 0 Gate: `STRIDE-NRPT (N=1)`, `STRIDE (N=1, s_it=1, T=100k)` (`z_bar` & `z_final`),
      `STRIDE (N=1, s_it=2)` `z_bar`, `MB-STRIDE (N=16 & N=64; s_it=1 & 2)`,
      `PP-MCMC-Bip (N=16)`, `PP-MCMC-Joint (N=16)`.
    * Gate logic (saved in `seed0_gate_decision.json`, customizable via `--gate-only`, `--gate-decision`,
      `--mb-cert-multi`):
        - If untempered `STRIDE (N=1, T=100k)` tilt trails `1.184-1.187` or `G_JK > 0.008`:
          automatically adds `STRIDE (N=16, T=20k)` (or bumps `T=200k` if `--gate-decision bump_T200k`).
        - If unadjusted `MB-STRIDE (N=64)` tilt degrades under `SMCv3`, keeps `MB-STRIDE` as an
          ensemble-only scalability reference on Seeds `1..9` (skips multi-seed `SMCv3` on `MB-STRIDE`).
- 5-Way Predictive Comparison (Seed 0):
    * `Q_{z_T}` vs `Q_{z_bar}` vs `last-iter (t=T)` vs `short-window (500 steps / 10 epochs)` vs
      `tail ([2T/3, T))` ensembles (NLL, RPS, Brier, ECE_rPIT, Cov80, Cov90).
- Plot-data exports:
    * Online held-out NLL & coverage traces vs iteration AND pure GPU wall-clock (excl. JIT & eval).
    * Final `P_test` `(n_test, 5)` for ALL methods + movie metadata (Blair Witch PMF for Fig. 1c / ML10,
      calibration ML3, user/movie/genre gains ML4-ML7) and `>= 200` thinned posterior/tilt draws
      `(a, b, U, V, mu0, sigma0, tau1..tau4)` in `draws_seed0/` (ML9).
    * Matched-kernel pure-GPU wall-clock timing logs on identical hardware.
"""

from __future__ import annotations

import importlib.metadata
import os
import re

# CRITICAL: Strip --xla_gpu_deterministic_ops=true BEFORE importing JAX so MovieLens sparse
# segment_sum runs at full speed, and apply the jax#38806 FTZ-atomics workaround on affected
# jaxlib releases (0.10.2 <= jaxlib < 0.12.0) where LLVM NVPTX lowers f32 atomicrmw fadd into
# a serialized CAS loop.
def _configure_movielens_xla_flags() -> None:
    tokens = [
        t for t in os.environ.get("XLA_FLAGS", "").split()
        if not t.startswith("--xla_gpu_deterministic_ops")
    ]
    v_parts: tuple[int, ...] = ()
    try:
        m = re.match(r"^(\d+)\.(\d+)\.(\d+)", importlib.metadata.version("jaxlib"))
        if m:
            v_parts = tuple(int(g) for g in m.groups())
    except Exception:
        pass
    ftz_flag = "--xla_backend_extra_options=-nvptx-allow-ftz-atomics"
    if (0, 10, 2) <= v_parts < (0, 12, 0) and ftz_flag not in tokens:
        tokens.append(ftz_flag)
    os.environ["XLA_FLAGS"] = " ".join(tokens)


_configure_movielens_xla_flags()

import argparse  # noqa: E402
import gc  # noqa: E402
import math  # noqa: E402
from pathlib import Path  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from typing import Any, Dict, List, Optional, Sequence, Tuple  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from pro_efp.movielens import configure_jax_movielens  # noqa: E402

configure_jax_movielens()  # enforces strict IEEE float64, highest matmul precision, .jax_cache_ml1m

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.optimize import minimize  # noqa: E402

from final_experiments.common import (  # noqa: E402
    atomic_save_csv,
    atomic_save_json,
    atomic_save_npz,
    detect_hardware_info,
    is_complete,
    load_json,
    log,
    parse_seeds,
)
from pro_efp.movielens.certify_v3 import (  # noqa: E402
    D8Reference,
    SMCv3Config,
    build_bias_reference as build_smc_bias_reference,
    certify_movielens_smc,
)
from pro_efp.movielens.data import MovieLensDataset, load_movielens_1m  # noqa: E402
from pro_efp.movielens.eval import clean_ordinal_eval, evaluate_predictions  # noqa: E402
from pro_efp.movielens.minibatch_stride import MinibatchSTRIDEConfig, run_minibatch_stride  # noqa: E402
from pro_efp.movielens.model import (  # noqa: E402
    OrdinalParams,
    PriorSpec,
    latent_scores,
    log_prior,
    ordinal_logp_and_dlogp_dm,
    sparse_backprop_from_edge_weights,
)
from pro_efp.movielens.ps_baselines_v2 import (  # noqa: E402
    MFLDV2Config,
    PSMCMCBipartiteConfig,
    PSMCMCJointConfig,
    run_mfld_v2,
    run_ps_mcmc_bipartite_pig,
    run_ps_mcmc_joint,
    run_tempered_bayes_ordinal,
)
from pro_efp.movielens.pt_efp import (  # noqa: E402
    BiasReference,
    BipartiteOmega,
    MovieLensEFPGHMCConfig,
    MovieLensPTEFPConfig,
    bregman_d_l,
    build_bias_reference as build_pt_bias_reference,
    build_edges_for_prior,
    build_movielens_blended_precond,
    fit_phase0_map_and_link,
    run_exact_gibbs_baseline,
    run_movielens_efp_bipartite_inf_ghmc,
    run_movielens_pt_efp,
)


LOCKED_RANK = 2
LOCKED_SIGMA_B = 0.50
LOCKED_SIGMA_LAT = 0.60
LOCKED_SIGMA0 = 0.60


def lam_pac_bayes_frac(ds: MovieLensDataset, rank: int = LOCKED_RANK) -> float:
    p_theta = (int(rank) + 1) * (ds.I + ds.J)
    return float(math.sqrt(float(ds.n_train) * float(p_theta)) / float(ds.n_train))


def _eval_clean(ds: MovieLensDataset, P: np.ndarray, split: str = "test") -> Dict[str, Any]:
    if split == "val":
        ev = evaluate_predictions(P, ds.val_y, ds.val_j, ds.polarizing_movie_mask, ds.consensus_movie_mask)
    else:
        ev = evaluate_predictions(P, ds.test_y, ds.test_j, ds.polarizing_movie_mask, ds.consensus_movie_mask)
    return clean_ordinal_eval(ev)


def _save_draws_npz(
    path: Path,
    draws_dict: Dict[str, np.ndarray],
    ds: MovieLensDataset,
    prior: PriorSpec,
) -> None:
    """Save thinned posterior/tilt draws with scalar link parameters required by ML9 plotting."""
    payload: Dict[str, Any] = {
        "a": np.asarray(draws_dict["a"], dtype=np.float32),
        "b": np.asarray(draws_dict["b"], dtype=np.float32),
        "U": np.asarray(draws_dict["U"], dtype=np.float32),
        "V": np.asarray(draws_dict["V"], dtype=np.float32),
        "mu0": np.float64(ds.mu0),
        "sigma0": np.float64(prior.sigma0),
        "tau1": np.float64(prior.tau1),
        "tau2": np.float64(prior.tau2),
        "tau3": np.float64(prior.tau3),
        "tau4": np.float64(prior.tau4),
    }
    for k in ("iter_id", "epoch_id", "particle_id"):
        if k in draws_dict:
            payload[k] = np.asarray(draws_dict[k], dtype=np.int64)
    atomic_save_npz(path, **payload)


# ---------------------------------------------------------------------------
# Phase-0 Train-Calibrated Locked & Flex Priors (Atomically Cached per Seed)
# ---------------------------------------------------------------------------


def fit_or_load_phase0_locked(
    ds: MovieLensDataset,
    seed: int,
    seed_dir: Path,
    *,
    smoke: bool = False,
    lam_over_n: Optional[float] = None,
) -> Tuple[PriorSpec, OrdinalParams, BipartiteOmega, BiasReference, D8Reference, PriorSpec, Dict[str, Any]]:
    """Train-only Phase-0 calibration for locked Rank-2 (`sigma0=0.60`, calibrated `tau1, tau4`)
    plus unconstrained `prior_d2_flex`, blended Fisher `d_blend`, PT `BiasReference`, and SMCv3 `D8Reference`.
    """
    meta_p = seed_dir / "phase0_locked.json"
    arr_p = seed_dir / "phase0_locked_arrays.npz"
    lam_frac = float(lam_over_n) if lam_over_n is not None else lam_pac_bayes_frac(ds, LOCKED_RANK)

    if is_complete([meta_p, arr_p]):
        meta = load_json(meta_p)
        pr_d = meta["prior_locked"]
        prior = PriorSpec(
            rank=pr_d["rank"], sigma_b=pr_d["sigma_b"], sigma_lat=pr_d["sigma_lat"],
            sigma0=pr_d["sigma0"], tau1=pr_d["tau1"], tau2=pr_d["tau2"], tau3=pr_d["tau3"], tau4=pr_d["tau4"],
        )
        pf_d = meta["prior_d2_flex"]
        prior_d2_flex = PriorSpec(
            rank=pf_d["rank"], sigma_b=pf_d["sigma_b"], sigma_lat=pf_d["sigma_lat"],
            sigma0=pf_d["sigma0"], tau1=pf_d["tau1"], tau2=pf_d["tau2"], tau3=pf_d["tau3"], tau4=pf_d["tau4"],
        )
        arr = np.load(arr_p)
        th_map = OrdinalParams(
            a=jnp.asarray(arr["map_a"], dtype=jnp.float64),
            b=jnp.asarray(arr["map_b"], dtype=jnp.float64),
            U=jnp.asarray(arr["map_U"], dtype=jnp.float64),
            V=jnp.asarray(arr["map_V"], dtype=jnp.float64),
        )
        d_blend = BipartiteOmega(
            a=jnp.asarray(arr["da"], dtype=jnp.float64),
            b=jnp.asarray(arr["db"], dtype=jnp.float64),
            u=jnp.asarray(arr["du"], dtype=jnp.float64),
            v=jnp.asarray(arr["dv"], dtype=jnp.float64),
        )
        pt_bref = build_pt_bias_reference(th_map, d_blend, prior, lam_over_n=lam_frac, s_mult=2.0, s_min=0.20, s_max=1.0)
        smc_ref = build_smc_bias_reference(
            th_map, d_blend, prior, lam_over_n=lam_frac,
            s_mult=1.35, s_min=0.15, s_max=1.00, eps_def=0.0, sigma_def=1.25,
        )
        return prior, th_map, d_blend, pt_bref, smc_ref, prior_d2_flex, meta

    log(f"  [Phase-0 seed={seed}] Fitting train-only calibrated cutpoints (tau1, tau4) and locked sigma0=0.60 MAP...")
    t0 = time.perf_counter()
    I, J, D = ds.I, ds.J, LOCKED_RANK
    maxiter_p0 = 40 if smoke else 400
    maxiter_refit = 30 if smoke else 300

    p0_flex = fit_phase0_map_and_link(
        ds, rank=D, sigma_b=LOCKED_SIGMA_B, sigma_lat=LOCKED_SIGMA_LAT,
        likelihood="ordinal", calibrate_link=True, sigma0_init=0.80,
        seed=seed, maxiter=maxiter_p0,
    )
    prior_d2_flex = p0_flex["prior"]
    prior = PriorSpec(
        rank=D, sigma_b=LOCKED_SIGMA_B, sigma_lat=LOCKED_SIGMA_LAT,
        sigma0=LOCKED_SIGMA0, tau1=float(prior_d2_flex.tau1), tau4=float(prior_d2_flex.tau4),
    )

    tr, _, _ = build_edges_for_prior(ds, prior)
    o1, o2, o3, o4 = I, I + J, I + J + I * D, I + J + (I + J) * D
    inv_n = 1.0 / float(tr.n)

    @jax.jit
    def _obj_and_grad(v: jnp.ndarray):
        th = OrdinalParams(a=v[:o1], b=v[o1:o2], U=v[o2:o3].reshape(I, D), V=v[o3:o4].reshape(J, D))
        m = latent_scores(th, tr)
        lp, dlp = ordinal_logp_and_dlogp_dm(m, tr, sigma0=prior.sigma0)
        lpost = jnp.sum(lp) + log_prior(th, prior)
        g = sparse_backprop_from_edge_weights(dlp, th, tr, prior)
        gv = jnp.concatenate([g.a, g.b, g.U.ravel(), g.V.ravel()])
        return -lpost * inv_n, -gv * inv_n

    th0 = p0_flex["theta_map"]
    x0 = np.concatenate([
        np.asarray(th0.a, dtype=np.float64), np.asarray(th0.b, dtype=np.float64),
        np.asarray(th0.U, dtype=np.float64).ravel(), np.asarray(th0.V, dtype=np.float64).ravel(),
    ])

    def _fg(x: np.ndarray):
        val, g = _obj_and_grad(jnp.asarray(x, dtype=jnp.float64))
        return float(val), np.asarray(g, dtype=np.float64)

    opt = minimize(_fg, x0, jac=True, method="L-BFGS-B", options={"maxiter": maxiter_refit, "ftol": 1e-11})
    xf = np.asarray(opt.x, dtype=np.float64)
    th_map = OrdinalParams(
        a=jnp.asarray(xf[:o1], dtype=jnp.float64),
        b=jnp.asarray(xf[o1:o2], dtype=jnp.float64),
        U=jnp.asarray(xf[o2:o3].reshape(I, D), dtype=jnp.float64),
        V=jnp.asarray(xf[o3:o4].reshape(J, D), dtype=jnp.float64),
    )

    d_blend = build_movielens_blended_precond(
        th_map, tr, prior, likelihood="ordinal", n_prior_mc=(8 if smoke else 32), seed=seed,
    )
    pt_bref = build_pt_bias_reference(th_map, d_blend, prior, lam_over_n=lam_frac, s_mult=2.0, s_min=0.20, s_max=1.0)
    smc_ref = build_smc_bias_reference(
        th_map, d_blend, prior, lam_over_n=lam_frac,
        s_mult=1.35, s_min=0.15, s_max=1.00, eps_def=0.0, sigma_def=1.25,
    )

    def _pr_dict(pr: PriorSpec) -> Dict[str, Any]:
        return {
            "rank": int(pr.rank), "sigma_b": float(pr.sigma_b), "sigma_lat": float(pr.sigma_lat),
            "sigma0": float(pr.sigma0), "tau1": float(pr.tau1), "tau2": float(pr.tau2),
            "tau3": float(pr.tau3), "tau4": float(pr.tau4),
        }

    meta = {
        "seed": int(seed), "I": int(I), "J": int(J), "n_train": int(ds.n_train),
        "n_val": int(ds.n_val), "n_test": int(ds.n_test), "p_theta": int((D + 1) * (I + J)),
        "lam_over_n": float(lam_frac), "lam_abs": float(lam_frac * ds.n_train),
        "prior_locked": _pr_dict(prior),
        "prior_d2_flex": _pr_dict(prior_d2_flex),
        "lbfgs_nit": int(opt.nit), "lbfgs_success": bool(opt.success),
        "wall_seconds": float(time.perf_counter() - t0),
    }
    atomic_save_npz(
        arr_p,
        map_a=np.asarray(th_map.a, dtype=np.float64),
        map_b=np.asarray(th_map.b, dtype=np.float64),
        map_U=np.asarray(th_map.U, dtype=np.float64),
        map_V=np.asarray(th_map.V, dtype=np.float64),
        da=np.asarray(d_blend.a, dtype=np.float64),
        db=np.asarray(d_blend.b, dtype=np.float64),
        du=np.asarray(d_blend.u, dtype=np.float64),
        dv=np.asarray(d_blend.v, dtype=np.float64),
    )
    atomic_save_json(meta_p, meta)
    return prior, th_map, d_blend, pt_bref, smc_ref, prior_d2_flex, meta


def fit_or_load_phase0_d10_flex(ds: MovieLensDataset, seed: int, seed_dir: Path, *, smoke: bool = False) -> PriorSpec:
    p = seed_dir / "phase0_d10_flex.json"
    if p.exists():
        d = load_json(p)
        return PriorSpec(
            rank=d["rank"], sigma_b=d["sigma_b"], sigma_lat=d["sigma_lat"],
            sigma0=d["sigma0"], tau1=d["tau1"], tau2=d["tau2"], tau3=d["tau3"], tau4=d["tau4"],
        )
    log(f"  [Phase-0 D10-Flex seed={seed}] Fitting rank-10 train-calibrated link...")
    p0 = fit_phase0_map_and_link(
        ds, rank=10, sigma_b=LOCKED_SIGMA_B, sigma_lat=LOCKED_SIGMA_LAT,
        likelihood="ordinal", calibrate_link=True, sigma0_init=0.80,
        seed=seed, maxiter=(30 if smoke else 400),
    )
    pr = p0["prior"]
    atomic_save_json(p, {
        "rank": int(pr.rank), "sigma_b": float(pr.sigma_b), "sigma_lat": float(pr.sigma_lat),
        "sigma0": float(pr.sigma0), "tau1": float(pr.tau1), "tau2": float(pr.tau2),
        "tau3": float(pr.tau3), "tau4": float(pr.tau4),
    })
    return pr


# ---------------------------------------------------------------------------
# Unified Bidirectional SMCv3 Certification Helper
# ---------------------------------------------------------------------------


def make_smc_cfg(lam_frac: float, seed: int, *, smoke: bool, n_save_draws: int = 0) -> SMCv3Config:
    if smoke:
        return SMCv3Config(
            n_populations=2, n_particles=8, ess_target=0.50,
            k_rejuv=1, k_rejuv_lo=1, k_rejuv_mid=1, k_rejuv_hi=1, k_rejuv_top=1,
            tau_mid=0.45, tau_hi=0.60, tau_top=0.90,
            do_k4=True, k4_sig=0.006, do_k5=True, k5_stride=2, isir_stride=2,
            waste_free=False, run_sandwich=True, freeze_schedule_after_pop0=True,
            n_adapt_cold=2, n_equil_cold=2, n_keep_cold=4, cold_thin=2, pred_stride=2,
            l_lf=2, step_jitter=0.15, isir_mode="hybrid", isir_max_3d_cap=256,
            isir_n_cand=16, isir_k_chunk=8, target_accept=0.65, eps_init=0.70,
            lam_over_n=lam_frac, z_floor=1e-4, fast_f32_grad=True,
            particle_chunk=8, n_save_draws=n_save_draws, seed=seed,
        )
    return SMCv3Config(
        n_populations=6, n_particles=16, ess_target=0.80,
        k_rejuv=2, k_rejuv_lo=2, k_rejuv_mid=8, k_rejuv_hi=18, k_rejuv_top=22,
        tau_mid=0.45, tau_hi=0.60, tau_top=0.90,
        do_k4=True, k4_sig=0.006, do_k5=True, k5_stride=2, isir_stride=4,
        waste_free=False, run_sandwich=True, freeze_schedule_after_pop0=True,
        n_adapt_cold=20, n_equil_cold=60, n_keep_cold=120, cold_thin=2, pred_stride=8,
        l_lf=5, step_jitter=0.15, isir_mode="hybrid", isir_max_3d_cap=256,
        isir_n_cand=32, isir_k_chunk=8, target_accept=0.65, eps_init=0.70,
        lam_over_n=lam_frac, z_floor=1e-4, fast_f32_grad=True,
        particle_chunk=8, n_save_draws=n_save_draws, seed=seed,
    )


def run_or_load_smc_cert(
    ds: MovieLensDataset,
    prior: PriorSpec,
    d_blend: BipartiteOmega,
    smc_ref: D8Reference,
    lam_frac: float,
    seed: int,
    seed_dir: Path,
    draws_dir: Path,
    *,
    cert_key: str,
    src_stem: str,
    z_field: str,
    cert_seed_offset: int,
    smoke: bool,
    save_draws: bool = False,
) -> Optional[Dict[str, Any]]:
    cert_json = seed_dir / f"cert_{cert_key}.json"
    cert_npz = seed_dir / f"cert_{cert_key}_arrays.npz"
    if is_complete([cert_json, cert_npz]):
        log(f"  [Skip SMCv3] {cert_key} (seed={seed}) already complete.")
        return load_json(cert_json)

    src_arr_p = seed_dir / f"{src_stem}_arrays.npz"
    if not src_arr_p.exists():
        log(f"  [Warn SMCv3] Source {src_arr_p.name} missing — cannot certify {cert_key}.")
        return None
    src_z = np.load(src_arr_p)
    z_vec = np.asarray(src_z[z_field], dtype=np.float64)
    src_meta = load_json(seed_dir / f"{src_stem}_meta.json") if (seed_dir / f"{src_stem}_meta.json").exists() else {}

    init_bank_theta = None
    if all(k in src_z.files for k in ("fb_a", "fb_b", "fb_U", "fb_V")):
        init_bank_theta = OrdinalParams(
            a=jnp.asarray(src_z["fb_a"], dtype=jnp.float64),
            b=jnp.asarray(src_z["fb_b"], dtype=jnp.float64),
            U=jnp.asarray(src_z["fb_U"], dtype=jnp.float64),
            V=jnp.asarray(src_z["fb_V"], dtype=jnp.float64),
        )

    n_save = (16 if smoke else 240) if save_draws else 0
    smc_cfg = make_smc_cfg(lam_frac, seed * 100 + cert_seed_offset, smoke=smoke, n_save_draws=n_save)
    log(f"  [Cert SMCv3] {cert_key} (seed={seed}, L={smc_cfg.n_populations}xM={smc_cfg.n_particles}, WF=False, sandwich=True)...")
    res = certify_movielens_smc(
        ds=ds, prior=prior, d_blend=d_blend, z_bar=z_vec,
        config=smc_cfg, ref=smc_ref, init_bank_theta=init_bank_theta,
        label=f"SMCv3[{cert_key}|s{seed}]",
    )

    test_ev = _eval_clean(ds, res["P_test"], split="test")
    val_ev = _eval_clean(ds, res["P_val"], split="val")

    c_meta = {
        "cert_key": cert_key, "source_slug": src_stem, "z_field": z_field,
        "seed": int(seed), "method": src_meta.get("method", src_stem),
        "N": src_meta.get("N"), "T": src_meta.get("T"), "s_it": src_meta.get("s_it"),
        "ens_test_nll": src_meta.get("test_nll"),
        "test_nll": float(res["test_nll"]), "val_nll": float(res["val_nll"]),
        "test_nll_z_weighted": float(res["test_nll_z_weighted"]),
        "val_nll_z_weighted": float(res["val_nll_z_weighted"]),
        "panel_A_test_nll": float(res.get("panel_A_test_nll", float("nan"))),
        "panel_B_test_nll": float(res.get("panel_B_test_nll", float("nan"))),
        "test_eval": test_ev, "val_eval": val_ev,
        "gap_jk": float(res["gap_jk"]), "gap_jk_se": float(res["gap_jk_se"]),
        "gap_plug": float(res["gap_plug"]), "gap_delta": float(res["gap_delta"]),
        "gap_split": float(res["gap_split"]), "gap_quad": float(res["gap_quad"]),
        "gap_z_weighted": float(res["gap_z_weighted"]),
        "gap_z_jk": float(res["gap_z_jk"]), "gap_z_jk_se": float(res["gap_z_jk_se"]),
        "mean_logZ": float(res["mean_logZ"]), "sd_logZ": float(res["sd_logZ"]),
        "logZ_unbiased": float(res["logZ_unbiased"]),
        "logZ_per_pop": res.get("logZ_per_pop"),
        "n_tempering_stages_mean": res.get("n_tempering_stages_mean"),
        "acc_u_cold": res.get("acc_u_cold"), "acc_v_cold": res.get("acc_v_cold"),
        "isir_jump_u": res.get("isir_jump_u"), "isir_jump_v": res.get("isir_jump_v"),
        "ess_Z": float(res["ess_Z"]), "ess_Z_ratio": float(res["ess_Z_ratio"]),
        "max_w_Z": float(res["max_w_Z"]),
        "sandwich_gap_nats": float(res.get("sandwich_gap_nats", float("nan"))),
        "sandwich_gap_per_lambda": float(res.get("sandwich_gap_per_lambda", float("nan"))),
        "sandwich_deciles": res.get("sandwich_deciles"),
        "dual_obj_per_lambda": float(res["dual_obj_per_lambda"]),
        "dual_obj_lb": float(res.get("dual_obj_lb", float("nan"))),
        "dual_obj_ub": float(res.get("dual_obj_ub", float("nan"))),
        "primal_obj_per_lambda": float(res["primal_obj_per_lambda"]),
        "primal_obj_z_weighted_per_lambda": float(res["primal_obj_z_weighted_per_lambda"]),
        "rhat_logq": float(res["rhat_logq"]), "ess_logq": float(res["ess_logq"]),
        "rhat_psi": float(res["rhat_psi"]),
        "max_rhat_probe32": float(res["max_rhat_probe32"]),
        "max_rhat_surprise32": float(res["max_rhat_surprise32"]),
        "certified_no_dagger": bool(res["certified_no_dagger"]),
        "cross_init_rhat_logq": res.get("cross_init_rhat_logq"),
        "cross_init_dl_smc_to_bank": res.get("cross_init_dl_smc_to_bank"),
        "cross_init_test_tv": res.get("cross_init_test_tv"),
        "cross_init_bank_test_nll": res.get("cross_init_bank_test_nll"),
        "wall_seconds": float(res["wall_seconds"]),
    }
    atomic_save_npz(
        cert_npz,
        P_val=np.asarray(res["P_val"], dtype=np.float32),
        P_test=np.asarray(res["P_test"], dtype=np.float32),
        P_val_z_weighted=np.asarray(res["P_val_z_weighted"], dtype=np.float32),
        P_test_z_weighted=np.asarray(res["P_test_z_weighted"], dtype=np.float32),
        mu_hat=np.asarray(res["mu_hat"], dtype=np.float64),
        mu_z_weighted=np.asarray(res["mu_z_weighted"], dtype=np.float64),
    )
    if save_draws and res.get("saved_draws") is not None:
        _save_draws_npz(draws_dir / f"draws_qz_{cert_key}.npz", res["saved_draws"], ds, prior)
    atomic_save_json(cert_json, c_meta)
    del res
    gc.collect()
    return c_meta


# ---------------------------------------------------------------------------
# Per-Seed Runner + Seed-0 Gate Evaluation
# ---------------------------------------------------------------------------


def _save_solver_ml(
    seed_dir: Path,
    slug: str,
    meta: Dict[str, Any],
    arrays: Dict[str, Any],
    trace: Optional[List[Dict[str, Any]]] = None,
) -> None:
    atomic_save_npz(seed_dir / f"{slug}_arrays.npz", **arrays)
    if trace is not None:
        atomic_save_json(seed_dir / f"{slug}_trace.json", trace)
    atomic_save_json(seed_dir / f"{slug}_meta.json", meta)


def _run_fullbatch_stride(
    ds: MovieLensDataset,
    prior: PriorSpec,
    d_blend: BipartiteOmega,
    lam_frac: float,
    seed: int,
    seed_dir: Path,
    draws_dir: Path,
    *,
    N: int,
    T: int,
    s_it: int,
    slug: str,
    ckpt_steps: Tuple[int, ...],
    t_ramp: int,
    t_adapt: int,
    short_win: int,
    chunk_sz: int,
    smoke: bool,
    save_draws: bool,
) -> None:
    if is_complete([seed_dir / f"{slug}_meta.json", seed_dir / f"{slug}_arrays.npz"]):
        log(f"  [Skip] {slug} (seed={seed}) already complete.")
        return
    log(f"  [Fit] {slug} (N={N}, T={T}, s_it={s_it}, ckpts={ckpt_steps}, seed={seed})...")
    cfg = MovieLensEFPGHMCConfig(
        n_particles=N, n_iters=T, n_inner=s_it, l_lf=3, step_jitter=0.15, k_gauge=4,
        target_accept=0.65, eps_init=0.70, adapt_sigma=True,
        lam_over_n=lam_frac, lam_ramp_start=0.20,
        t_ramp_steps=t_ramp, t_adapt_steps=t_adapt,
        short_window=short_win, checkpoint_steps=ckpt_steps,
        record_online_trace=True,
        n_save_tail_draws=((16 if smoke else 256) if save_draws else 0),
        z_floor=1e-4, z0_n_prior_draws=(8 if smoke else 64),
        gain_c=2.0, gain_beta=1.0, gain_b=500.0,
        likelihood="ordinal", fast_f32_grad=True, use_barrier=False,
        particle_block=min(N, 8), pred_stride=(2 if smoke else 5),
        chunk_size=chunk_sz, log_every=max(chunk_sz, T // 10), init_mode="prior", seed=seed,
    )
    res = run_movielens_efp_bipartite_inf_ghmc(ds, prior, d_blend, cfg, label=f"{slug}-s{seed}")
    te_tail = _eval_clean(ds, res["P_test"], "test")
    va_tail = _eval_clean(ds, res["P_val"], "val")
    te_short = _eval_clean(ds, res["P_test_short"], "test")
    te_last = _eval_clean(ds, res["P_test_last"], "test")

    meta: Dict[str, Any] = {
        "slug": slug, "kind": "stride", "method": f"STRIDE (N={N}, s_it={s_it})",
        "N": int(N), "T": int(T), "s_it": int(s_it), "seed": int(seed),
        "lam_over_n": float(lam_frac), "gain_a": 2.0, "gain_b": 500.0,
        "val_nll": float(va_tail["nll"]), "test_nll": float(te_tail["nll"]),
        "short_test_nll": float(te_short["nll"]), "last_test_nll": float(te_last["nll"]),
        "val_eval": va_tail, "test_eval": te_tail,
        "test_eval_short": te_short, "test_eval_last": te_last,
        "acc_u_tail": float(res["acc_u_tail"]), "acc_v_tail": float(res["acc_v_tail"]),
        "drift_dl": float(res["drift_dl"]), "min_z_bar": float(res["min_z_bar"]),
        "n_floored_zbar": int(res["n_floored_zbar"]),
        "wall_seconds": float(res["wall_seconds"]),
        "gpu_wall_seconds": float(res["gpu_wall_seconds"]),
        "jit_seconds": float(res["jit_seconds"]),
        "checkpoints_summary": {},
    }
    fb_a, fb_b, fb_U, fb_V = res["final_bank"]
    arrs: Dict[str, Any] = {
        "z_bar": res["z_bar"], "z_final": res["z_final"],
        "P_val": np.asarray(res["P_val"], dtype=np.float32),
        "P_test": np.asarray(res["P_test"], dtype=np.float32),
        "P_test_short": np.asarray(res["P_test_short"], dtype=np.float32),
        "P_test_last": np.asarray(res["P_test_last"], dtype=np.float64),
        "fb_a": fb_a, "fb_b": fb_b, "fb_U": fb_U, "fb_V": fb_V,
    }
    for c_st, cd in (res.get("checkpoints") or {}).items():
        c_tag = f"T{c_st // 1000}k" if not smoke else f"T{c_st}"
        c_slug = f"{slug}_ckpt_{c_tag}"
        te_c = _eval_clean(ds, cd["P_test"], "test")
        meta["checkpoints_summary"][str(c_st)] = {
            "step": int(c_st), "gpu_wall_seconds": float(cd["gpu_wall_seconds"]),
            "test_nll": float(te_c["nll"]), "cov80_all": float(te_c["cov80_all"]),
            "cov90_all": float(te_c["cov90_all"]), "drift_dl": float(cd["drift_dl"]),
        }
        cfa, cfb, cfU, cfV = cd["final_bank"]
        atomic_save_npz(
            seed_dir / f"{c_slug}_arrays.npz",
            z_bar=cd["z_bar"], z_final=cd["z_final"],
            P_val=np.asarray(cd["P_val"], dtype=np.float32),
            P_test=np.asarray(cd["P_test"], dtype=np.float32),
            P_test_short=np.asarray(cd["P_test_short"], dtype=np.float32),
            P_test_last=np.asarray(cd["P_test_last"], dtype=np.float64),
            fb_a=cfa, fb_b=cfb, fb_U=cfU, fb_V=cfV,
        )
        atomic_save_json(seed_dir / f"{c_slug}_meta.json", {
            "slug": c_slug, "kind": "stride_ckpt", "method": f"STRIDE (N={N}, s_it={s_it}, ckpt={c_tag})",
            "N": int(N), "T": int(c_st), "s_it": int(s_it), "seed": int(seed),
            "lam_over_n": float(lam_frac), "test_nll": float(te_c["nll"]), "test_eval": te_c,
            "gpu_wall_seconds": float(cd["gpu_wall_seconds"]), "wall_seconds": float(cd["wall_seconds"]),
        })

    if save_draws and res.get("saved_draws") is not None:
        _save_draws_npz(draws_dir / f"draws_{slug}.npz", res["saved_draws"], ds, prior)
    _save_solver_ml(seed_dir, slug, meta, arrs, trace=res["online_trace"])
    del res
    gc.collect()


def evaluate_seed0_gate(
    out_dir: Path,
    seed0_dir: Path,
    *,
    smoke: bool,
    gate_override: str,
    mb_cert_override: str,
    s2_iters: int,
) -> Dict[str, Any]:
    """Evaluate Job 3 Seed-0 Gate rules from `markdowns/final_experiments_hopefully.md`."""
    gate_path = out_dir / "seed0_gate_decision.json"
    s1_slug = f"stride_N1_s1_T{60 if smoke else '100k'}"
    s2_slug = f"stride_N1_s2_T{40 if smoke else f'{s2_iters // 1000}k'}"
    mb64_s1_slug = f"mb_stride_N{8 if smoke else 64}_s1_E{2 if smoke else 360}"
    mb64_s2_slug = f"mb_stride_N{8 if smoke else 64}_s2_E{2 if smoke else 240}"

    c_s1 = load_json(seed0_dir / f"cert_{s1_slug}_zbar.json") if (seed0_dir / f"cert_{s1_slug}_zbar.json").exists() else None
    c_s2 = load_json(seed0_dir / f"cert_{s2_slug}_zbar.json") if (seed0_dir / f"cert_{s2_slug}_zbar.json").exists() else None
    c_mb1 = load_json(seed0_dir / f"cert_{mb64_s1_slug}_zbar.json") if (seed0_dir / f"cert_{mb64_s1_slug}_zbar.json").exists() else None
    c_mb2 = load_json(seed0_dir / f"cert_{mb64_s2_slug}_zbar.json") if (seed0_dir / f"cert_{mb64_s2_slug}_zbar.json").exists() else None

    s1_nll = float(c_s1["test_nll"]) if c_s1 else float("nan")
    s1_gap = float(c_s1["gap_jk"]) if c_s1 else float("nan")
    s2_nll = float(c_s2["test_nll"]) if c_s2 else float("nan")
    s2_gap = float(c_s2["gap_jk"]) if c_s2 else float("nan")

    # Rule 1: Untempered STRIDE (N=1, T=100k) tilt vs 1.184-1.187 & G_JK <= 0.008
    n1_ok = (math.isfinite(s1_nll) and s1_nll <= 1.187) and (math.isfinite(s1_gap) and s1_gap <= 0.008)
    if gate_override == "default":
        stride_action = "pass_N1_T100k"
    elif gate_override == "bump_T200k":
        stride_action = "bump_T200k"
    elif gate_override == "add_N16":
        stride_action = "add_N16"
    else:  # auto
        if smoke:
            stride_action = "pass_N1_T100k"
        else:
            stride_action = "pass_N1_T100k" if n1_ok else "add_N16"

    # Rule 2: MB-STRIDE (N=64) frozen tilt under SMCv3
    mb_cands = [(mb64_s1_slug, c_mb1), (mb64_s2_slug, c_mb2)]
    mb_valid = [(sl, c) for sl, c in mb_cands if c is not None and math.isfinite(float(c["test_nll"]))]
    best_mb_slug, best_mb_cert = min(mb_valid, key=lambda x: float(x[1]["test_nll"])) if mb_valid else (None, None)
    best_stride_nll = min([x for x in (s1_nll, s2_nll) if math.isfinite(x)], default=1.187)

    if best_mb_cert is not None:
        mb_nll = float(best_mb_cert["test_nll"])
        mb_ens = float(best_mb_cert.get("ens_test_nll") or mb_nll)
        mb_gap = float(best_mb_cert["gap_jk"])
        mb_passes = (mb_nll <= max(1.190, best_stride_nll + 0.004)) and (mb_nll <= mb_ens + 0.008) and (mb_gap <= 0.015)
    else:
        mb_nll = mb_ens = mb_gap = float("nan")
        mb_passes = False

    if mb_cert_override == "yes":
        cert_mb_multi = True
    elif mb_cert_override == "no":
        cert_mb_multi = False
    else:
        cert_mb_multi = bool(mb_passes)

    decision = {
        "smoke": smoke,
        "gate_override": gate_override,
        "mb_cert_override": mb_cert_override,
        "stride_N1_s1_cert_test_nll": s1_nll,
        "stride_N1_s1_cert_gap_jk": s1_gap,
        "stride_N1_s2_cert_test_nll": s2_nll,
        "stride_N1_s2_cert_gap_jk": s2_gap,
        "stride_N1_passed_threshold": bool(n1_ok),
        "stride_multiseed_action": stride_action,
        "best_mb_N64_slug": best_mb_slug,
        "best_mb_N64_cert_test_nll": mb_nll,
        "best_mb_N64_ens_test_nll": mb_ens,
        "best_mb_N64_cert_gap_jk": mb_gap,
        "mb_stride_tilt_passed_gate": bool(mb_passes),
        "cert_mb_multiseed": bool(cert_mb_multi),
    }
    atomic_save_json(gate_path, decision)
    log(
        f"=== [SEED-0 GATE DECISION] STRIDE N=1 s1: NLL={s1_nll:.5f}, G_JK={s1_gap:.4e} -> action={stride_action} | "
        f"MB-STRIDE best ({best_mb_slug}): tilt NLL={mb_nll:.5f} vs ens={mb_ens:.5f}, G_JK={mb_gap:.4e} -> "
        f"cert_mb_multiseed={cert_mb_multi} ==="
    )
    return decision


def run_movielens_seed(
    seed: int,
    out_dir: Path,
    *,
    smoke: bool,
    stage: str,
    s2_iters: int,
    include_mb_n1: bool,
    gate_decision: Optional[Dict[str, Any]] = None,
    lam_over_n: Optional[float] = None,
) -> None:
    """Run all fits and SMCv3 certifications for one MovieLens-1M seed (atomic per-task save & resume)."""
    t_seed = time.perf_counter()
    seed_dir = out_dir / f"seed{seed}"
    draws_dir = out_dir / "draws_seed0"
    seed_dir.mkdir(parents=True, exist_ok=True)
    if seed == 0:
        draws_dir.mkdir(parents=True, exist_ok=True)

    ds = load_movielens_1m(seed=seed)
    lam_frac = float(lam_over_n) if lam_over_n is not None else lam_pac_bayes_frac(ds, LOCKED_RANK)
    prior, th_map, d_blend, pt_bref, smc_ref, prior_d2_flex, _ = fit_or_load_phase0_locked(
        ds, seed, seed_dir, smoke=smoke, lam_over_n=lam_frac
    )
    is_s0 = (seed == 0)

    # Hyperparameters (Production vs --smoke)
    if smoke:
        T_base = 40
        T_nrpt = 40
        nrpt_rungs, nrpt_rblk, nrpt_chunk = 8, 4, 10
        T_s1 = 60
        s1_ckpts = (20,)
        T_s2 = 40
        s1_chunk, s2_chunk, base_chunk = 20, 20, 20
        t_ramp_fb, t_adapt_fb = 20, 40
        short_win = 20
        mb_Ns = ([1, 4, 8] if include_mb_n1 else [4, 8])
        mb_E1, mb_E1_ck = 2, 1
        mb_E2, mb_E2_ck = 2, 1
        mb_subchunks = 2
        mb_short_ep = 1
        n_hi = 4
        n_mfld_scale = 8
        gibbs_chains, gibbs_burn, gibbs_sw, gibbs_thin = 2, 4, 8, 2
        tb_chains, tb_burn, tb_keep, tb_thin = 2, 4, 6, 1
    else:
        T_base = 20_000
        T_nrpt = 20_000
        nrpt_rungs, nrpt_rblk, nrpt_chunk = 128, 8, 50
        stride_action = (gate_decision or {}).get("stride_multiseed_action", "pass_N1_T100k")
        T_s1 = 200_000 if (not is_s0 and stride_action == "bump_T200k") else 100_000
        s1_ckpts = (20_000,)
        T_s2 = int(s2_iters)
        s1_chunk, s2_chunk, base_chunk = 100, 50, 50
        t_ramp_fb, t_adapt_fb = 2_000, 8_000
        short_win = 500
        mb_Ns = ([1, 16, 64] if include_mb_n1 else [16, 64])
        mb_E1, mb_E1_ck = 360, 180
        mb_E2, mb_E2_ck = 240, 120
        mb_subchunks = 12
        mb_short_ep = 10
        n_hi = 16
        n_mfld_scale = 64
        gibbs_chains, gibbs_burn, gibbs_sw, gibbs_thin = 4, 800, 1_600, 4
        tb_chains, tb_burn, tb_keep, tb_thin = 4, 400, 500, 2

    log(f"\n=== [MovieLens-1M | seed={seed}] I={ds.I}, J={ds.J}, n_tr={ds.n_train}, lam/n={lam_frac:.6f} ===")

    # =========================================================================
    # STAGE A: FITS (Bayes Baselines, STRIDE-NRPT, Full-Batch STRIDE, MB-STRIDE, Particle PrO)
    # =========================================================================
    if stage in ("all", "fit"):
        # ---- A1. Bayes Baselines: Bayes-D2, Tempered-Bayes-D2 (eta=0.25), Bayes-D2-Flex, Bayes-D10-Flex ----
        # 1) Bayes-D2 (sigma_0 = 0.60)
        for b_slug, b_label, b_prior, sw_extra in [
            ("baseline_bayes_D2_same", "Bayes-D2 (sigma0=0.60)", prior, 0),
            ("baseline_bayes_D2_flex", "Bayes-D2-Flex (learnt sigma0)", prior_d2_flex, 0),
        ]:
            if not is_complete([seed_dir / f"{b_slug}_meta.json", seed_dir / f"{b_slug}_arrays.npz"]):
                log(f"  [Fit] {b_label} (seed={seed})...")
                res = run_exact_gibbs_baseline(
                    ds, b_prior, likelihood="ordinal",
                    n_chains=gibbs_chains, n_burnin=gibbs_burn, n_sweeps=gibbs_sw + sw_extra,
                    thin=gibbs_thin, edge_chunks=8,
                    save_n_draws=((8 if smoke else 256) if is_s0 else 16),
                    seed=seed, label=f"{b_label}-s{seed}",
                )
                te_ev = _eval_clean(ds, res["P_test"], "test")
                va_ev = _eval_clean(ds, res["P_val"], "val")
                meta = {
                    "slug": b_slug, "kind": "bayes", "method": b_label, "N": None, "T": None, "seed": int(seed),
                    "rank": int(b_prior.rank), "sigma0": float(b_prior.sigma0),
                    "val_nll": va_ev["nll"], "test_nll": te_ev["nll"],
                    "val_eval": va_ev, "test_eval": te_ev,
                    "wall_seconds": float(res["wall_seconds"]), "gpu_wall_seconds": float(res["wall_seconds"]),
                }
                _save_solver_ml(
                    seed_dir, b_slug, meta,
                    {"P_val": np.asarray(res["P_val"], dtype=np.float32), "P_test": np.asarray(res["P_test"], dtype=np.float32)},
                )
                if is_s0 and res.get("saved_draws"):
                    sd_l = res["saved_draws"]
                    _save_draws_npz(
                        draws_dir / f"draws_{b_slug}.npz",
                        {
                            "a": np.stack([x[0] for x in sd_l], axis=0),
                            "b": np.stack([x[1] for x in sd_l], axis=0),
                            "U": np.stack([x[2] for x in sd_l], axis=0),
                            "V": np.stack([x[3] for x in sd_l], axis=0),
                        },
                        ds, b_prior,
                    )
                del res
                gc.collect()

        # 2) Bayes-D10-Flex (rank 10, learnt sigma_0)
        b10_slug = "baseline_bayes_D10_flex"
        if not is_complete([seed_dir / f"{b10_slug}_meta.json", seed_dir / f"{b10_slug}_arrays.npz"]):
            prior_d10_flex = fit_or_load_phase0_d10_flex(ds, seed, seed_dir, smoke=smoke)
            log(f"  [Fit] Bayes-D10-Flex (seed={seed})...")
            res = run_exact_gibbs_baseline(
                ds, prior_d10_flex, likelihood="ordinal",
                n_chains=gibbs_chains, n_burnin=(4 if smoke else 1_000), n_sweeps=(8 if smoke else 2_000),
                thin=gibbs_thin, edge_chunks=8,
                save_n_draws=((8 if smoke else 256) if is_s0 else 16),
                seed=seed, label=f"Bayes-D10-Flex-s{seed}",
            )
            te_ev = _eval_clean(ds, res["P_test"], "test")
            va_ev = _eval_clean(ds, res["P_val"], "val")
            meta = {
                "slug": b10_slug, "kind": "bayes", "method": "Bayes-D10-Flex (learnt sigma0)", "N": None, "T": None, "seed": int(seed),
                "rank": 10, "sigma0": float(prior_d10_flex.sigma0),
                "val_nll": va_ev["nll"], "test_nll": te_ev["nll"],
                "val_eval": va_ev, "test_eval": te_ev,
                "wall_seconds": float(res["wall_seconds"]), "gpu_wall_seconds": float(res["wall_seconds"]),
            }
            _save_solver_ml(
                seed_dir, b10_slug, meta,
                {"P_val": np.asarray(res["P_val"], dtype=np.float32), "P_test": np.asarray(res["P_test"], dtype=np.float32)},
            )
            if is_s0 and res.get("saved_draws"):
                sd_l = res["saved_draws"]
                _save_draws_npz(
                    draws_dir / f"draws_{b10_slug}.npz",
                    {
                        "a": np.stack([x[0] for x in sd_l], axis=0),
                        "b": np.stack([x[1] for x in sd_l], axis=0),
                        "U": np.stack([x[2] for x in sd_l], axis=0),
                        "V": np.stack([x[3] for x in sd_l], axis=0),
                    },
                    ds, prior_d10_flex,
                )
            del res
            gc.collect()

        # 3) Tempered-Bayes-D2 (eta = 0.25)
        tb_slug = "baseline_tempered_bayes_D2"
        if not is_complete([seed_dir / f"{tb_slug}_meta.json", seed_dir / f"{tb_slug}_arrays.npz"]):
            log(f"  [Fit] Tempered-Bayes-D2 (eta=0.25, seed={seed})...")
            res = run_tempered_bayes_ordinal(
                ds, prior, d_blend, eta_grid=(0.25,),
                n_chains=tb_chains, n_burnin=tb_burn, n_keep=tb_keep, thin=tb_thin,
                seed=seed, label=f"Tempered-Bayes-D2-s{seed}",
            )
            te_ev = _eval_clean(ds, res["P_test"], "test")
            va_ev = _eval_clean(ds, res["P_val"], "val")
            tb_g0 = res["grid"][0] if res.get("grid") else {}
            meta = {
                "slug": tb_slug, "kind": "bayes", "method": "Tempered-Bayes-D2 (eta=0.25)",
                "N": None, "T": None, "eta": 0.25, "seed": int(seed),
                "val_nll": va_ev["nll"], "test_nll": te_ev["nll"],
                "val_eval": va_ev, "test_eval": te_ev,
                "acc_u": float(tb_g0.get("acc_u", float("nan"))),
                "acc_v": float(tb_g0.get("acc_v", float("nan"))),
                "wall_seconds": float(res["wall_seconds"]), "gpu_wall_seconds": float(res["wall_seconds"]),
            }
            _save_solver_ml(
                seed_dir, tb_slug, meta,
                {"P_val": np.asarray(res["P_val"], dtype=np.float32), "P_test": np.asarray(res["P_test"], dtype=np.float32)},
            )
            del res
            gc.collect()

        # ---- A2. STRIDE-NRPT (Seed 0 Verified-Family Kernel: Bipartite-PT-EFP, N=1, R=128, L=3, T=20k) ----
        if is_s0:
            nrpt_slug = f"stride_nrpt_N1_T{T_nrpt}" if smoke else "stride_nrpt_N1_T20k"
            if not is_complete([seed_dir / f"{nrpt_slug}_meta.json", seed_dir / f"{nrpt_slug}_arrays.npz"]):
                log(f"  [Fit] {nrpt_slug} (R={nrpt_rungs}, n_inner=1, L=3, T={T_nrpt}, seed=0)...")
                pt_cfg = MovieLensPTEFPConfig(
                    n_cold=1, n_rungs=nrpt_rungs, n_iters=T_nrpt, n_inner=1, l_lf=3,
                    step_jitter=0.15, k_gauge=4, target_accept=0.65, eps_init=0.70,
                    adapt_ladder=True, n_ladder_rounds=(2 if smoke else 5), adapt_sigma=True,
                    lam_over_n=lam_frac, lam_ramp_start=0.20, lam_ramp_frac=0.10, adapt_frac=0.40,
                    short_window=short_win, record_online_trace=True,
                    n_save_tail_draws=(16 if smoke else 256),
                    z_floor=1e-4, z0_n_prior_draws=(8 if smoke else 64),
                    gain_c=2.0, gain_beta=1.0, gain_b=500.0,
                    likelihood="ordinal", fast_f32_grad=True, use_barrier=False,
                    rung_block=nrpt_rblk, pred_stride=(2 if smoke else 5),
                    chunk_size=nrpt_chunk, log_every=max(nrpt_chunk, T_nrpt // 10),
                    init_mode="prior", seed=0,
                )
                res = run_movielens_pt_efp(
                    ds, prior, d_blend, pt_cfg, bias_ref=pt_bref, cache_phi=False, label=f"{nrpt_slug}-s0"
                )
                te_tail = _eval_clean(ds, res["P_test"], "test")
                va_tail = _eval_clean(ds, res["P_val"], "val")
                te_short = _eval_clean(ds, res["P_test_short"], "test")
                te_last = _eval_clean(ds, res["P_test_last"], "test")
                fb_a, fb_b, fb_U, fb_V = res["final_cold_bank"]
                meta = {
                    "slug": nrpt_slug, "kind": "stride_nrpt", "method": "STRIDE-NRPT (N=1)",
                    "N": 1, "R": int(nrpt_rungs), "T": int(T_nrpt), "s_it": 1, "seed": 0,
                    "lam_over_n": float(lam_frac), "gain_a": 2.0, "gain_b": 500.0,
                    "val_nll": va_tail["nll"], "test_nll": te_tail["nll"],
                    "short_test_nll": te_short["nll"], "last_test_nll": te_last["nll"],
                    "val_eval": va_tail, "test_eval": te_tail,
                    "test_eval_short": te_short, "test_eval_last": te_last,
                    "acc_u_tail": float(res["acc_u_tail"]), "acc_v_tail": float(res["acc_v_tail"]),
                    "min_swap_tail": float(res["min_swap_tail"]), "mean_swap_tail": float(res["mean_swap_tail"]),
                    "round_trips_tail": int(res["round_trips_tail"]), "drift_dl": float(res["drift_dl"]),
                    "taus_frozen": res.get("taus_frozen"),
                    "wall_seconds": float(res["wall_seconds"]),
                    "gpu_wall_seconds": float(res["gpu_wall_seconds"]),
                    "jit_seconds": float(res["jit_seconds"]),
                }
                arrs = {
                    "z_bar": res["z_bar"], "z_final": res["z_final"],
                    "taus_frozen": np.asarray(res.get("taus_frozen", []), dtype=np.float64),
                    "P_val": np.asarray(res["P_val"], dtype=np.float32),
                    "P_test": np.asarray(res["P_test"], dtype=np.float32),
                    "P_test_short": np.asarray(res["P_test_short"], dtype=np.float32),
                    "P_test_last": np.asarray(res["P_test_last"], dtype=np.float64),
                    "fb_a": fb_a, "fb_b": fb_b, "fb_U": fb_U, "fb_V": fb_V,
                }
                if res.get("saved_draws") is not None:
                    _save_draws_npz(draws_dir / f"draws_{nrpt_slug}.npz", res["saved_draws"], ds, prior)
                _save_solver_ml(seed_dir, nrpt_slug, meta, arrs, trace=res["online_trace"])
                del res
                gc.collect()

        # ---- A3. Full-Batch Untempered STRIDE (N=1, s_it=1 T=100k [ckpt 20k] & s_it=2 T=50k/100k) ----
        s1_slug = f"stride_N1_s1_T{T_s1}" if smoke else f"stride_N1_s1_T{T_s1 // 1000}k"
        _run_fullbatch_stride(
            ds, prior, d_blend, lam_frac, seed, seed_dir, draws_dir,
            N=1, T=T_s1, s_it=1, slug=s1_slug, ckpt_steps=s1_ckpts,
            t_ramp=t_ramp_fb, t_adapt=t_adapt_fb, short_win=short_win,
            chunk_sz=s1_chunk, smoke=smoke, save_draws=is_s0,
        )
        s2_slug = f"stride_N1_s2_T{T_s2}" if smoke else f"stride_N1_s2_T{T_s2 // 1000}k"
        _run_fullbatch_stride(
            ds, prior, d_blend, lam_frac, seed, seed_dir, draws_dir,
            N=1, T=T_s2, s_it=2, slug=s2_slug, ckpt_steps=(),
            t_ramp=t_ramp_fb, t_adapt=t_adapt_fb, short_win=short_win,
            chunk_sz=s2_chunk, smoke=smoke, save_draws=is_s0,
        )

        # Gate fallback: include STRIDE (N=16, T=20k) if gate_decision requests add_N16
        if (gate_decision or {}).get("stride_multiseed_action") == "add_N16":
            s16_slug = f"stride_N{n_hi}_s1_T{T_base}" if smoke else f"stride_N{n_hi}_s1_T{T_base // 1000}k"
            _run_fullbatch_stride(
                ds, prior, d_blend, lam_frac, seed, seed_dir, draws_dir,
                N=n_hi, T=T_base, s_it=1, slug=s16_slug, ckpt_steps=(),
                t_ramp=t_ramp_fb, t_adapt=t_adapt_fb, short_win=short_win,
                chunk_sz=s1_chunk, smoke=smoke, save_draws=is_s0,
            )

        # ---- A4. Minibatch STRIDE (`MB-STRIDE`, b=256, h_ep=0.35, use_map_cv=False, gain_a=2.0) ----
        mb_milestones_s1 = (1, 2) if smoke else (1, 2, 4, 8, 12, 16, 24, 32, 45, 60, 80, 100, 120, 150, 180, 210, 240, 300, 360)
        mb_milestones_s2 = (1, 2) if smoke else (1, 2, 4, 8, 12, 16, 24, 32, 45, 60, 80, 100, 120, 150, 180, 210, 240)
        for N_mb in mb_Ns:
            for sit_mb, E_mb, E_ck, miles in [
                (1, mb_E1, mb_E1_ck, mb_milestones_s1),
                (2, mb_E2, mb_E2_ck, mb_milestones_s2),
            ]:
                mb_slug = f"mb_stride_N{N_mb}_s{sit_mb}_E{E_mb}"
                if is_complete([seed_dir / f"{mb_slug}_meta.json", seed_dir / f"{mb_slug}_arrays.npz"]):
                    log(f"  [Skip] {mb_slug} (seed={seed}) already complete.")
                    continue
                log(f"  [Fit] {mb_slug} (N={N_mb}, s_it={sit_mb}, E={E_mb}, ckpt={E_ck}, seed={seed})...")
                mb_cfg = MinibatchSTRIDEConfig(
                    n_particles=N_mb, lam_over_n=lam_frac, batch_ker=256, batch_tr=256,
                    s_it=sit_mb, n_epochs=E_mb, ramp_epochs=(0.5 if smoke else 10.0), lam_ramp_start=0.20,
                    gain_a=2.0, gain_b_ep=8.0, h_ep=0.35, c_tame=20.0,
                    z_floor=1e-3, z0_n_prior_draws=(8 if smoke else 64),
                    n_subchunks_per_epoch=mb_subchunks, do_gauge=True,
                    use_map_cv=False, shared_batch_ablation=False,
                    independent_particle_batches=True, fast_f32_particles=True,
                    eval_milestones=miles, short_window_epochs=mb_short_ep,
                    checkpoint_epoch=E_ck,
                    n_save_tail_draws=((16 if smoke else 256) if (is_s0 and N_mb == mb_Ns[-1]) else 0),
                    seed=seed,
                )
                res = run_minibatch_stride(ds, prior, d_blend, mb_cfg, label=f"{mb_slug}-s{seed}")
                te_short = _eval_clean(ds, res["P_test_short"], "test")
                te_last = _eval_clean(ds, res["P_test_last"], "test")
                fb_a, fb_b, fb_U, fb_V = res["final_bank"]
                meta = {
                    "slug": mb_slug, "kind": "mb_stride", "method": f"MB-STRIDE (N={N_mb}, s_it={sit_mb})",
                    "N": int(N_mb), "T": int(res["config"]["T_outer"]), "E_tr": int(E_mb),
                    "s_it": int(sit_mb), "seed": int(seed), "lam_over_n": float(lam_frac),
                    "gain_a": 2.0, "gain_b_ep": 8.0, "h_ep": 0.35, "use_map_cv": False,
                    "total_data_passes": float(res["total_data_passes"]),
                    "val_nll": float(res["val_nll"]), "test_nll": float(res["test_nll"]),
                    "short_test_nll": float(te_short["nll"]), "last_test_nll": float(te_last["nll"]),
                    "val_eval": res["val_eval"], "test_eval": res["test_eval"],
                    "test_eval_short": te_short, "test_eval_last": te_last,
                    "drift_dl": float(res["drift_dl"]), "min_z_bar": float(res["min_z_bar"]),
                    "n_floored_zbar": int(res["n_floored_zbar"]),
                    "wall_seconds": float(res["wall_seconds"]),
                    "gpu_wall_seconds": float(res["wall_seconds"]),
                    "jit_seconds": float(res["jit_seconds"]),
                }
                arrs = {
                    "z_bar": res["z_bar"], "z_final": res["z_final"],
                    "P_val": np.asarray(res["P_val"], dtype=np.float32),
                    "P_test": np.asarray(res["P_test"], dtype=np.float32),
                    "P_test_short": np.asarray(res["P_test_short"], dtype=np.float32),
                    "P_test_last": np.asarray(res["P_test_last"], dtype=np.float64),
                    "fb_a": fb_a, "fb_b": fb_b, "fb_U": fb_U, "fb_V": fb_V,
                }
                if res.get("checkpoint") is not None:
                    cd = res["checkpoint"]
                    c_slug = f"mb_stride_N{N_mb}_s{sit_mb}_E{cd['epoch']}_ckpt"
                    meta["checkpoint_summary"] = {
                        "epoch": int(cd["epoch"]), "wall_seconds": float(cd["wall_seconds"]),
                        "test_nll": float(cd["test_nll"]), "val_nll": float(cd["val_nll"]),
                        "cov80_all": float(cd["test_eval"]["cov80_all"]),
                        "cov90_all": float(cd["test_eval"]["cov90_all"]),
                        "drift_dl": float(cd["drift_dl"]),
                    }
                    cfa, cfb, cfU, cfV = cd["final_bank"]
                    atomic_save_npz(
                        seed_dir / f"{c_slug}_arrays.npz",
                        z_bar=cd["z_bar"], z_final=cd["z_final"],
                        P_val=np.asarray(cd["P_val"], dtype=np.float32),
                        P_test=np.asarray(cd["P_test"], dtype=np.float32),
                        P_test_short=np.asarray(cd["P_test_short"], dtype=np.float32),
                        P_test_last=np.asarray(cd["P_test_last"], dtype=np.float64),
                        fb_a=cfa, fb_b=cfb, fb_U=cfU, fb_V=cfV,
                    )
                    atomic_save_json(seed_dir / f"{c_slug}_meta.json", {
                        "slug": c_slug, "kind": "mb_stride_ckpt",
                        "method": f"MB-STRIDE (N={N_mb}, s_it={sit_mb}, ckpt=E{cd['epoch']})",
                        "N": int(N_mb), "T": int(cd["step"]), "E_tr": int(cd["epoch"]),
                        "s_it": int(sit_mb), "seed": int(seed), "lam_over_n": float(lam_frac),
                        "val_nll": float(cd["val_nll"]), "test_nll": float(cd["test_nll"]),
                        "val_eval": cd["val_eval"], "test_eval": cd["test_eval"],
                        "drift_dl": float(cd["drift_dl"]),
                        "gpu_wall_seconds": float(cd["wall_seconds"]), "wall_seconds": float(cd["wall_seconds"]),
                    })
                if res.get("saved_draws") is not None:
                    _save_draws_npz(draws_dir / f"draws_{mb_slug}.npz", res["saved_draws"], ds, prior)
                _save_solver_ml(seed_dir, mb_slug, meta, arrs, trace=res["trace"])
                del res
                gc.collect()

        # ---- A5. Particle PrO Baselines (`T = 20k`, no N=1): PP-MCMC-Bip (N=16), PP-MCMC-Joint (N=16), MFLD (N=16 + s0 N=64) ----
        for N_p in (n_hi,):
            # PP-MCMC-Bip
            slug_pb = f"pp_bip_N{N_p}_T{T_base}" if smoke else f"pp_bip_N{N_p}_T20k"
            if not is_complete([seed_dir / f"{slug_pb}_meta.json", seed_dir / f"{slug_pb}_arrays.npz"]):
                log(f"  [Fit] {slug_pb} (seed={seed})...")
                bcfg = PSMCMCBipartiteConfig(
                    n_particles=N_p, lam_over_n=lam_frac, n_iters=T_base, wall_budget_seconds=None,
                    l_lf=3, step_jitter=0.15, k_gauge=4, target_accept=0.65, eps_init=0.70,
                    adapt_frac=0.40, adapt_sigma=True, likelihood="ordinal", fast_f32_grad=True,
                    pred_stride=5, chunk_size=base_chunk, log_every=max(base_chunk, T_base // 5),
                    short_window=short_win, record_online_trace=True, seed=seed,
                )
                res = run_ps_mcmc_bipartite_pig(ds, prior, d_blend, bcfg, label=f"{slug_pb}-s{seed}")
                te_ev = _eval_clean(ds, res["P_test"], "test")
                va_ev = _eval_clean(ds, res["P_val"], "val")
                te_sh = _eval_clean(ds, res["P_test_short"], "test")
                te_ls = _eval_clean(ds, res["P_test_last"], "test")
                fb_a, fb_b, fb_U, fb_V = res["final_bank"]
                meta = {
                    "slug": slug_pb, "kind": "pp_bip", "method": f"PP-MCMC (Block, N={N_p})",
                    "N": int(N_p), "T": int(T_base), "seed": int(seed), "lam_over_n": float(lam_frac),
                    "val_nll": va_ev["nll"], "test_nll": te_ev["nll"],
                    "short_test_nll": te_sh["nll"], "last_test_nll": te_ls["nll"],
                    "val_eval": va_ev, "test_eval": te_ev, "test_eval_short": te_sh, "test_eval_last": te_ls,
                    "acc_u_tail": float(res["acc_u_tail"]), "acc_v_tail": float(res["acc_v_tail"]),
                    "wall_seconds": float(res["wall_seconds"]), "gpu_wall_seconds": float(res["gpu_wall_seconds"]),
                }
                arrs = {
                    "z_bar": res["z_bar"],
                    "P_val": np.asarray(res["P_val"], dtype=np.float32),
                    "P_test": np.asarray(res["P_test"], dtype=np.float32),
                    "P_test_short": np.asarray(res["P_test_short"], dtype=np.float32),
                    "P_test_last": np.asarray(res["P_test_last"], dtype=np.float64),
                    "fb_a": fb_a, "fb_b": fb_b, "fb_U": fb_U, "fb_V": fb_V,
                }
                _save_solver_ml(seed_dir, slug_pb, meta, arrs, trace=res["online_trace"])
                del res
                gc.collect()

            # PP-MCMC-Joint
            slug_pj = f"pp_joint_N{N_p}_T{T_base}" if smoke else f"pp_joint_N{N_p}_T20k"
            if not is_complete([seed_dir / f"{slug_pj}_meta.json", seed_dir / f"{slug_pj}_arrays.npz"]):
                log(f"  [Fit] {slug_pj} (seed={seed})...")
                jcfg = PSMCMCJointConfig(
                    n_particles=N_p, lam_over_n=lam_frac, n_iters=T_base, wall_budget_seconds=None,
                    l_lf=3, step_jitter=0.15, k_gauge=4, target_accept=0.65,
                    eps_init=(0.05 if N_p >= 16 else 0.08), adapt_frac=0.40,
                    likelihood="ordinal", fast_f32_grad=True,
                    chunk_size=base_chunk, log_every=max(base_chunk, T_base // 5),
                    short_window=short_win, record_online_trace=True, seed=seed,
                )
                res = run_ps_mcmc_joint(ds, prior, d_blend, jcfg, label=f"{slug_pj}-s{seed}")
                te_ev = _eval_clean(ds, res["P_test"], "test")
                va_ev = _eval_clean(ds, res["P_val"], "val")
                te_sh = _eval_clean(ds, res["P_test_short"], "test")
                te_ls = _eval_clean(ds, res["P_test_last"], "test")
                fb_a, fb_b, fb_U, fb_V = res["final_bank"]
                meta = {
                    "slug": slug_pj, "kind": "pp_joint", "method": f"PP-MCMC (Joint, N={N_p})",
                    "N": int(N_p), "T": int(T_base), "seed": int(seed), "lam_over_n": float(lam_frac),
                    "val_nll": va_ev["nll"], "test_nll": te_ev["nll"],
                    "short_test_nll": te_sh["nll"], "last_test_nll": te_ls["nll"],
                    "val_eval": va_ev, "test_eval": te_ev, "test_eval_short": te_sh, "test_eval_last": te_ls,
                    "acc_tail": float(res["acc_tail"]), "eps_final": float(res["eps_final"]),
                    "wall_seconds": float(res["wall_seconds"]), "gpu_wall_seconds": float(res["gpu_wall_seconds"]),
                }
                arrs = {
                    "z_bar": res["z_bar"],
                    "P_val": np.asarray(res["P_val"], dtype=np.float32),
                    "P_test": np.asarray(res["P_test"], dtype=np.float32),
                    "P_test_short": np.asarray(res["P_test_short"], dtype=np.float32),
                    "P_test_last": np.asarray(res["P_test_last"], dtype=np.float64),
                    "fb_a": fb_a, "fb_b": fb_b, "fb_U": fb_U, "fb_V": fb_V,
                }
                _save_solver_ml(seed_dir, slug_pj, meta, arrs, trace=res["online_trace"])
                del res
                gc.collect()

        # MFLD (N=16 + Seed-0 N=64 scaling check; no N=1)
        mfld_Ns = [n_hi] + ([n_mfld_scale] if is_s0 else [])
        for N_m in mfld_Ns:
            slug_mf = f"mfld_N{N_m}_T{T_base}" if smoke else f"mfld_N{N_m}_T20k"
            if not is_complete([seed_dir / f"{slug_mf}_meta.json", seed_dir / f"{slug_mf}_arrays.npz"]):
                log(f"  [Fit] {slug_mf} (seed={seed})...")
                mcfg = MFLDV2Config(
                    n_particles=N_m, lam_over_n=lam_frac, h_step=0.10, wall_budget_seconds=None, n_iters=T_base,
                    k_gauge=4, z_floor=1e-4, likelihood="ordinal", fast_f32_grad=True,
                    particle_block=min(N_m, 8), chunk_size=(base_chunk if smoke else 100),
                    log_every=max(base_chunk, T_base // 5),
                    short_window=short_win, record_online_trace=True, seed=seed,
                )
                res = run_mfld_v2(ds, prior, d_blend, mcfg, label=f"{slug_mf}-s{seed}")
                if res.get("diverged"):
                    log(f"  [Warn] {slug_mf} diverged even after halving h.")
                    atomic_save_json(seed_dir / f"{slug_mf}_meta.json", {"slug": slug_mf, "diverged": True, "seed": int(seed)})
                    continue
                te_ev = _eval_clean(ds, res["P_test"], "test")
                va_ev = _eval_clean(ds, res["P_val"], "val")
                te_sh = _eval_clean(ds, res["P_test_short"], "test")
                te_ls = _eval_clean(ds, res["P_test_last"], "test")
                fb_a, fb_b, fb_U, fb_V = res["final_bank"]
                meta = {
                    "slug": slug_mf, "kind": "mfld", "method": f"MFLD (N={N_m})",
                    "N": int(N_m), "T": int(T_base), "seed": int(seed), "lam_over_n": float(lam_frac),
                    "h_step": float(res["h_step"]),
                    "val_nll": va_ev["nll"], "test_nll": te_ev["nll"],
                    "short_test_nll": te_sh["nll"], "last_test_nll": te_ls["nll"],
                    "val_eval": va_ev, "test_eval": te_ev, "test_eval_short": te_sh, "test_eval_last": te_ls,
                    "wall_seconds": float(res["wall_seconds"]), "gpu_wall_seconds": float(res["gpu_wall_seconds"]),
                }
                arrs = {
                    "z_bar": res["z_bar"],
                    "P_val": np.asarray(res["P_val"], dtype=np.float32),
                    "P_test": np.asarray(res["P_test"], dtype=np.float32),
                    "P_test_short": np.asarray(res["P_test_short"], dtype=np.float32),
                    "P_test_last": np.asarray(res["P_test_last"], dtype=np.float64),
                    "fb_a": fb_a, "fb_b": fb_b, "fb_U": fb_U, "fb_V": fb_V,
                }
                _save_solver_ml(seed_dir, slug_mf, meta, arrs, trace=res["online_trace"])
                del res
                gc.collect()

    # =========================================================================
    # STAGE B: BIDIRECTIONAL SMCv3 POST-HOC CERTIFICATION
    # =========================================================================
    if stage in ("all", "cert"):
        s1_slug = f"stride_N1_s1_T{T_s1}" if smoke else f"stride_N1_s1_T{T_s1 // 1000}k"
        s2_slug = f"stride_N1_s2_T{T_s2}" if smoke else f"stride_N1_s2_T{T_s2 // 1000}k"
        pb16_slug = f"pp_bip_N{n_hi}_T{T_base}" if smoke else "pp_bip_N16_T20k"
        pj16_slug = f"pp_joint_N{n_hi}_T{T_base}" if smoke else "pp_joint_N16_T20k"
        nrpt_slug = f"stride_nrpt_N1_T{T_nrpt}" if smoke else "stride_nrpt_N1_T20k"

        # (cert_key, src_stem, z_field, save_draws)
        cert_list: List[Tuple[str, str, str, bool]] = []
        if is_s0:
            # Seed-0 Gate certifications
            cert_list.append((f"{nrpt_slug}_zbar", nrpt_slug, "z_bar", True))
            cert_list.append((f"{s1_slug}_zbar", s1_slug, "z_bar", True))
            cert_list.append((f"{s1_slug}_zfinal", s1_slug, "z_final", False))
            cert_list.append((f"{s2_slug}_zbar", s2_slug, "z_bar", True))
            for N_mb in ([4, 8] if smoke else [16, 64]):
                for sit_mb, E_mb in ((1, mb_E1), (2, mb_E2)):
                    msl = f"mb_stride_N{N_mb}_s{sit_mb}_E{E_mb}"
                    save_mb_dr = (N_mb == (8 if smoke else 64))
                    cert_list.append((f"{msl}_zbar", msl, "z_bar", save_mb_dr))
            cert_list.append((f"{pb16_slug}_zbar", pb16_slug, "z_bar", True))
            cert_list.append((f"{pj16_slug}_zbar", pj16_slug, "z_bar", False))
        else:
            # Multi-seed certifications (Seeds 1..9) guided by Seed-0 Gate
            cert_list.append((f"{s1_slug}_zbar", s1_slug, "z_bar", False))
            cert_list.append((f"{s2_slug}_zbar", s2_slug, "z_bar", False))
            if (gate_decision or {}).get("stride_multiseed_action") == "add_N16":
                s16_slug = f"stride_N{n_hi}_s1_T{T_base}" if smoke else f"stride_N{n_hi}_s1_T{T_base // 1000}k"
                cert_list.append((f"{s16_slug}_zbar", s16_slug, "z_bar", False))
            cert_list.append((f"{pb16_slug}_zbar", pb16_slug, "z_bar", False))
            cert_list.append((f"{pj16_slug}_zbar", pj16_slug, "z_bar", False))
            if (gate_decision or {}).get("cert_mb_multiseed", False):
                best_mb = (gate_decision or {}).get("best_mb_N64_slug")
                if best_mb:
                    cert_list.append((f"{best_mb}_zbar", best_mb, "z_bar", False))

        for c_i, (ckey, stem, zf, sd_flag) in enumerate(cert_list):
            run_or_load_smc_cert(
                ds, prior, d_blend, smc_ref, lam_frac, seed, seed_dir, draws_dir,
                cert_key=ckey, src_stem=stem, z_field=zf,
                cert_seed_offset=10 + c_i, smoke=smoke, save_draws=sd_flag,
            )

    log(f"=== [MovieLens-1M | seed={seed}] DONE in {time.perf_counter() - t_seed:.1f}s ===")


# ---------------------------------------------------------------------------
# Aggregation & Plot-Data Exports (Table 2, Fig 1c Blair Witch, Fig 2c, Fig 3c, ML1-ML10, RT1d)
# ---------------------------------------------------------------------------


def aggregate_movielens_exports(out_dir: Path, seeds: List[int], smoke: bool) -> None:
    log("\n=== [MovieLens-1M] Aggregating multi-seed CSVs, traces, SMCv3 certs, 5-way & Seed-0 PMF archive ===")
    per_seed_rows: List[Dict[str, Any]] = []
    cert_rows: List[Dict[str, Any]] = []
    certs_json: Dict[str, Any] = {"certifier": "SMCv3-Bidirectional", "seeds": {}}
    traces_all: Dict[str, Any] = {"seeds": {}}
    traces_n1: Dict[str, Any] = {"N": 1, "seeds": {}}
    traces_n16: Dict[str, Any] = {"N": 4 if smoke else 16, "seeds": {}}
    traces_mb: Dict[str, Any] = {"seeds": {}}

    for s in seeds:
        sdir = out_dir / f"seed{s}"
        if not sdir.exists():
            continue
        certs_json["seeds"][str(s)] = {}
        traces_all["seeds"][str(s)] = {"seed": int(s), "solvers": {}}
        traces_n1["seeds"][str(s)] = {"seed": int(s), "solvers": {}}
        traces_n16["seeds"][str(s)] = {"seed": int(s), "solvers": {}}
        traces_mb["seeds"][str(s)] = {"seed": int(s), "solvers": {}}

        for mp in sorted(sdir.glob("*_meta.json")):
            sm = load_json(mp)
            if sm.get("diverged"):
                continue
            slug = sm["slug"]
            te_ev = sm.get("test_eval") or {}
            per_seed_rows.append({
                "seed": int(s), "method": sm["method"], "raw_slug": slug, "kind": sm.get("kind"),
                "N": sm.get("N"), "T": sm.get("T"), "s_it": sm.get("s_it"),
                "lam_over_n": sm.get("lam_over_n"),
                "tail_nll": sm.get("test_nll"),
                "short_nll": sm.get("short_test_nll", float("nan")),
                "last_nll": sm.get("last_test_nll", float("nan")),
                "val_nll": sm.get("val_nll"),
                "rps": te_ev.get("rps", float("nan")),
                "brier": te_ev.get("brier", float("nan")),
                "acc": te_ev.get("acc", float("nan")),
                "cov80_all": te_ev.get("cov80_all", float("nan")),
                "cov80_pol": te_ev.get("cov80_pol", float("nan")),
                "cov80_con": te_ev.get("cov80_con", float("nan")),
                "cov90_all": te_ev.get("cov90_all", float("nan")),
                "cov90_pol": te_ev.get("cov90_pol", float("nan")),
                "cov90_con": te_ev.get("cov90_con", float("nan")),
                "ece_rpit": te_ev.get("ece_rpit", float("nan")),
                "drift_dl": sm.get("drift_dl", float("nan")),
                "wall_seconds": sm.get("wall_seconds", float("nan")),
                "gpu_wall_seconds": sm.get("gpu_wall_seconds", sm.get("wall_seconds", float("nan"))),
                "source": "job3_movielens",
            })
            tr_p = sdir / f"{slug}_trace.json"
            if tr_p.exists():
                t_obj = {
                    "slug": slug, "method": sm["method"], "kind": sm.get("kind"),
                    "N": sm.get("N"), "T": sm.get("T"), "s_it": sm.get("s_it"),
                    "wall_seconds": sm.get("gpu_wall_seconds", sm.get("wall_seconds")),
                    "trace": load_json(tr_p),
                }
                traces_all["seeds"][str(s)]["solvers"][slug] = t_obj
                if sm.get("kind") == "mb_stride":
                    traces_mb["seeds"][str(s)]["solvers"][slug] = t_obj
                elif sm.get("N") == 1:
                    traces_n1["seeds"][str(s)]["solvers"][slug] = t_obj
                elif sm.get("N") == (4 if smoke else 16):
                    traces_n16["seeds"][str(s)]["solvers"][slug] = t_obj

        for cp in sorted(sdir.glob("cert_*.json")):
            cm = load_json(cp)
            certs_json["seeds"][str(s)][cm["cert_key"]] = cm
            te_c = cm.get("test_eval") or {}
            cert_rows.append({
                "seed": int(s), "cert_key": cm["cert_key"], "source_slug": cm["source_slug"],
                "z_field": cm["z_field"], "method": cm["method"], "N": cm.get("N"), "T": cm.get("T"),
                "s_it": cm.get("s_it"), "ens_test_nll": cm.get("ens_test_nll"),
                "test_nll": cm["test_nll"], "test_nll_z_weighted": cm["test_nll_z_weighted"],
                "cov80_all": te_c.get("cov80_all"), "cov90_all": te_c.get("cov90_all"),
                "ece_rpit": te_c.get("ece_rpit"),
                "gap_jk": cm["gap_jk"], "gap_jk_se": cm["gap_jk_se"], "gap_plug": cm["gap_plug"],
                "gap_z_jk": cm["gap_z_jk"], "sandwich_gap_nats": cm["sandwich_gap_nats"],
                "sandwich_gap_per_lambda": cm["sandwich_gap_per_lambda"],
                "dual_obj_lb": cm["dual_obj_lb"], "dual_obj_ub": cm["dual_obj_ub"],
                "primal_obj_per_lambda": cm["primal_obj_per_lambda"],
                "rhat_logq": cm["rhat_logq"], "ess_logq": cm["ess_logq"],
                "max_rhat_probe32": cm["max_rhat_probe32"], "max_rhat_surprise32": cm["max_rhat_surprise32"],
                "certified_no_dagger": cm["certified_no_dagger"], "wall_seconds": cm["wall_seconds"],
            })

    df_ps = pd.DataFrame(per_seed_rows)
    atomic_save_csv(out_dir / "movielens_per_seed.csv", df_ps)
    if cert_rows:
        atomic_save_csv(out_dir / "movielens_certs.csv", pd.DataFrame(cert_rows))
    atomic_save_json(out_dir / "movielens_certs.json", certs_json)
    atomic_save_json(out_dir / "movielens_online_traces.json", traces_all)
    atomic_save_json(out_dir / "movielens_traces_N1.json", traces_n1)
    atomic_save_json(out_dir / "movielens_traces_N16.json", traces_n16)
    atomic_save_json(out_dir / "movielens_mb_traces.json", traces_mb)

    # Multi-seed summary CSV + matched-kernel runtime JSON
    if len(df_ps):
        num_cols = ["tail_nll", "short_nll", "last_nll", "rps", "brier", "cov80_all", "cov80_pol", "cov80_con",
                    "cov90_all", "cov90_pol", "cov90_con", "ece_rpit", "drift_dl", "wall_seconds", "gpu_wall_seconds"]
        sum_rows = []
        rt_rows = []
        for slug, grp in df_ps.groupby("raw_slug", sort=False):
            r: Dict[str, Any] = {
                "raw_slug": slug, "method": grp["method"].iloc[0], "kind": grp["kind"].iloc[0],
                "N": grp["N"].iloc[0], "T": grp["T"].iloc[0], "s_it": grp["s_it"].iloc[0],
                "n_seeds": int(len(grp)),
            }
            for col in num_cols:
                vals = pd.to_numeric(grp[col], errors="coerce").dropna().to_numpy(dtype=np.float64)
                r[f"{col}_mean"] = float(np.mean(vals)) if len(vals) else float("nan")
                r[f"{col}_sd"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
            sum_rows.append(r)
            s0_hit = grp[grp["seed"] == seeds[0]]
            rt_rows.append({
                "raw_slug": slug, "method": r["method"], "N": r["N"], "T": r["T"], "s_it": r["s_it"],
                "gpu_wall_seed0_s": float(s0_hit["gpu_wall_seconds"].iloc[0]) if len(s0_hit) else float("nan"),
                "gpu_wall_mean_s": r["gpu_wall_seconds_mean"], "gpu_wall_sd_s": r["gpu_wall_seconds_sd"],
                "nll_mean": r["tail_nll_mean"], "nll_sd": r["tail_nll_sd"],
            })
        atomic_save_csv(out_dir / "movielens_summary.csv", pd.DataFrame(sum_rows))
        atomic_save_json(
            out_dir / "runtime" / "movielens_timings.json",
            {"hardware": detect_hardware_info(), "records": rt_rows},
        )

    # Seed-0 Selective-Uncertainty / Blair Witch PMF Archive + 5-Way Comparison Table
    s0_dir = out_dir / "seed0"
    if s0_dir.exists() and (s0_dir / "phase0_locked.json").exists():
        ds0 = load_movielens_1m(seed=0)
        su_arrays: Dict[str, Any] = {
            "test_i": np.asarray(ds0.test_i, dtype=np.int32),
            "test_j": np.asarray(ds0.test_j, dtype=np.int32),
            "test_y": np.asarray(ds0.test_y, dtype=np.int8),
            "movie_sd": np.sqrt(np.maximum(np.asarray(ds0.movie_emp_var, dtype=np.float64), 0.0)),
            "movie_mean": np.asarray(ds0.movie_emp_mean, dtype=np.float64),
            "movie_cnt": np.asarray(ds0.movie_train_count, dtype=np.int32),
            "user_cnt": np.asarray(ds0.user_train_count, dtype=np.int32),
            "polarizing_movie_mask": np.asarray(ds0.polarizing_movie_mask, dtype=bool),
            "consensus_movie_mask": np.asarray(ds0.consensus_movie_mask, dtype=bool),
            "movie_titles": np.array(ds0.movie_titles, dtype=object),
            "movie_genres": np.array(ds0.movie_genres, dtype=object),
        }
        # Map canonical slugs to plot-friendly keys AND preserve raw slug keys
        for ap in sorted(s0_dir.glob("*_arrays.npz")):
            if ap.name in ("phase0_locked_arrays.npz",):
                continue
            z = np.load(ap)
            if "P_test" not in z.files:
                continue
            stem = ap.name[: -len("_arrays.npz")]
            su_arrays[f"P_{stem}"] = np.asarray(z["P_test"], dtype=np.float32)
            if "P_test_short" in z.files:
                su_arrays[f"P_{stem}_short"] = np.asarray(z["P_test_short"], dtype=np.float32)
            if "P_test_last" in z.files:
                su_arrays[f"P_{stem}_last"] = np.asarray(z["P_test_last"], dtype=np.float64)
        # Convenient legacy aliases expected by ML1-ML10 (Blair Witch Fig 1c, etc.)
        alias_map = {
            "P_baseline_bayes_D2_same": "P_bayes_d2",
            "P_baseline_bayes_D2_flex": "P_bayes_d2_flex",
            "P_baseline_bayes_D10_flex": "P_bayes_d10_flex",
            "P_baseline_tempered_bayes_D2": "P_tempered_bayes_d2",
        }
        for src_k, dst_k in alias_map.items():
            if src_k in su_arrays:
                su_arrays[dst_k] = su_arrays[src_k]
        atomic_save_npz(out_dir / "movielens_seed0_selective_uncert.npz", **su_arrays)

        # Build 5-way comparison CSV/JSON on Seed 0
        fiveway_rows: List[Dict[str, Any]] = []
        for mp in sorted(s0_dir.glob("*_meta.json")):
            sm = load_json(mp)
            slug = sm["slug"]
            if sm.get("kind") not in ("stride", "stride_nrpt", "mb_stride", "pp_bip"):
                continue
            for est_lbl, ev_k in [
                ("ens_last_iter", "test_eval_last"),
                ("ens_short_window", "test_eval_short"),
                ("ens_tail_last_third", "test_eval"),
            ]:
                ev = sm.get(ev_k)
                if ev:
                    fiveway_rows.append({
                        "solver": slug, "estimator": est_lbl,
                        "nll": ev["nll"], "rps": ev["rps"], "brier": ev["brier"],
                        "ece_rpit": ev["ece_rpit"],
                        "cov80_all": ev["cov80_all"], "cov80_pol": ev["cov80_pol"], "cov80_con": ev["cov80_con"],
                        "cov90_all": ev["cov90_all"], "cov90_pol": ev["cov90_pol"], "cov90_con": ev["cov90_con"],
                        "gap_jk": float("nan"),
                    })
            for est_lbl, c_sfx in [("Q_z_bar", "zbar"), ("Q_z_final", "zfinal")]:
                cp = s0_dir / f"cert_{slug}_{c_sfx}.json"
                if cp.exists():
                    cm = load_json(cp)
                    ev = cm["test_eval"]
                    fiveway_rows.append({
                        "solver": slug, "estimator": est_lbl,
                        "nll": ev["nll"], "rps": ev["rps"], "brier": ev["brier"],
                        "ece_rpit": ev["ece_rpit"],
                        "cov80_all": ev["cov80_all"], "cov80_pol": ev["cov80_pol"], "cov80_con": ev["cov80_con"],
                        "cov90_all": ev["cov90_all"], "cov90_pol": ev["cov90_pol"], "cov90_con": ev["cov90_con"],
                        "gap_jk": float(cm["gap_jk"]),
                    })
        if fiveway_rows:
            atomic_save_csv(out_dir / "movielens_five_way_seed0.csv", pd.DataFrame(fiveway_rows))
            atomic_save_json(out_dir / "movielens_five_way_seed0.json", fiveway_rows)


def main(argv: Sequence[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Job 3 — MovieLens-1M (Final Paper Suite)")
    p.add_argument("--seeds", type=str, default=None, help="Seed range, e.g. '0..9' (default '0..9', or '0' under --smoke)")
    p.add_argument("--out-dir", type=str, default=None, help="Isolated output directory")
    p.add_argument("--smoke", action="store_true", help="Low-T end-to-end smoke test (real MovieLens-1M data, tiny T/epochs)")
    p.add_argument("--stage", choices=["all", "fit", "cert"], default="all", help="Run fits, certs, or both (default: all)")
    p.add_argument("--gate-only", action="store_true", help="Run ONLY Seed 0 (fit + SMCv3 Gate) and exit so you can inspect results before Seeds 1..9")
    p.add_argument("--gate-decision", choices=["auto", "default", "bump_T200k", "add_N16"], default="auto",
                   help="Override Seed-0 Gate decision for full-batch STRIDE on Seeds 1..9 (default: auto)")
    p.add_argument("--mb-cert-multi", choices=["auto", "yes", "no"], default="auto",
                   help="Whether to run SMCv3 on MB-STRIDE (N=64) across Seeds 1..9 (default: auto from Seed-0 Gate)")
    p.add_argument("--s2-iters", type=int, default=50_000, help="Iterations T for full-batch STRIDE s_it=2 (default: 50000 matched transitions; or 100000)")
    p.add_argument("--include-mb-n1", action="store_true", help="Also run optional MB-STRIDE at N=1")
    p.add_argument("--lam-over-n", type=float, default=None, help="Override lambda/n (default: PAC-Bayes sqrt(n*p)/n; pass 1.0 for lambda=n)")
    args = p.parse_args(argv)

    smoke = bool(args.smoke)
    seeds = parse_seeds(args.seeds if args.seeds is not None else ("0" if (smoke or args.gate_only) else "0..9"))
    if args.gate_only:
        seeds = [0]
    # Always execute Seed 0 FIRST if present so the Seed-0 Gate informs Seeds 1..9
    if 0 in seeds and seeds[0] != 0:
        seeds = [0] + [s for s in seeds if s != 0]

    out_dir = Path(args.out_dir) if args.out_dir else (REPO_ROOT / "results" / "final_suite" / ("job3_movielens_smoke" if smoke else "job3_movielens"))
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    log(
        f"=== Job 3 (MovieLens-1M) START | smoke={smoke} | stage={args.stage} | gate_only={args.gate_only} | "
        f"lam_over_n={args.lam_over_n if args.lam_over_n is not None else 'pac_bayes'} | "
        f"seeds={seeds} | XLA_FLAGS='{os.environ.get('XLA_FLAGS', '')}' | out_dir={out_dir} ==="
    )
    atomic_save_json(
        out_dir / "job_meta.json",
        {
            "job": "job3_movielens", "smoke": smoke, "stage": args.stage,
            "gate_only": bool(args.gate_only), "gate_decision_arg": args.gate_decision,
            "mb_cert_multi_arg": args.mb_cert_multi, "s2_iters": int(args.s2_iters),
            "include_mb_n1": bool(args.include_mb_n1), "lam_over_n_arg": args.lam_over_n,
            "seeds": seeds,
            "hardware": detect_hardware_info(),
        },
    )

    gate_path = out_dir / "seed0_gate_decision.json"
    gate_decision: Optional[Dict[str, Any]] = load_json(gate_path) if gate_path.exists() else None

    for s in seeds:
        run_movielens_seed(
            s, out_dir, smoke=smoke, stage=args.stage,
            s2_iters=args.s2_iters, include_mb_n1=bool(args.include_mb_n1),
            gate_decision=gate_decision, lam_over_n=args.lam_over_n,
        )
        if s == 0 and args.stage in ("all", "cert"):
            gate_decision = evaluate_seed0_gate(
                out_dir, out_dir / "seed0", smoke=smoke,
                gate_override=args.gate_decision, mb_cert_override=args.mb_cert_multi,
                s2_iters=args.s2_iters,
            )
            # If Gate triggered add_N16 on Seed 0, also run & certify STRIDE N=16 on Seed 0 immediately!
            if gate_decision.get("stride_multiseed_action") == "add_N16" and args.stage == "all":
                run_movielens_seed(
                    0, out_dir, smoke=smoke, stage="fit",
                    s2_iters=args.s2_iters, include_mb_n1=bool(args.include_mb_n1),
                    gate_decision=gate_decision, lam_over_n=args.lam_over_n,
                )
                ds0 = load_movielens_1m(seed=0)
                lam_f = float(args.lam_over_n) if args.lam_over_n is not None else lam_pac_bayes_frac(ds0, LOCKED_RANK)
                pr0, _, db0, _, smc_r0, _, _ = fit_or_load_phase0_locked(ds0, 0, out_dir / "seed0", smoke=smoke, lam_over_n=lam_f)
                s16_slug = f"stride_N{4 if smoke else 16}_s1_T{40 if smoke else '20k'}"
                run_or_load_smc_cert(
                    ds0, pr0, db0, smc_r0, lam_f, 0, out_dir / "seed0", out_dir / "draws_seed0",
                    cert_key=f"{s16_slug}_zbar", src_stem=s16_slug, z_field="z_bar",
                    cert_seed_offset=99, smoke=smoke, save_draws=True,
                )

    aggregate_movielens_exports(out_dir, seeds, smoke=smoke)
    log(f"=== Job 3 (MovieLens-1M) COMPLETE in {time.perf_counter() - t0:.1f}s | outputs in {out_dir} ===")


if __name__ == "__main__":
    main()
