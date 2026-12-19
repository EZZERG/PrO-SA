#!/usr/bin/env python3
"""Seed-0 Speed Benchmark, Thermodynamic Barrier Probe, & Pilot Certification Runner for MovieLens-1M Certifier v3.

Stages (`--stage`):
  bench        : Microbenchmark CSR-fused K1 / K1+K3 / K1+K2+K3 vs old COO bipartite_inf_ghmc_step on full MovieLens-1M.
  probe        : Build D_8-symmetrized Pi_ref (MAP vs cold pilot) and run NRPT-v3 barrier probes at lam=sqrt(np) & lam=n.
  pilot_pac    : Head-to-head NRPT-v3 vs Waste-Free SMC on Seed-0 `efp_untemp_N16` (lam = sqrt(n*p)).
  pilot_lam1   : Head-to-head NRPT-v3 vs Waste-Free SMC on Seed-0 `STRIDE (N=16)` (lam = n), with final_bank two-start audit.
  certify_lam1 : Certify selected targets at lam = n (default: stride_N16,stride_N1,pp_bip_N16,mfld_N16) using chosen arch.
"""

from __future__ import annotations

import os
os.environ.setdefault("XLA_FLAGS", "")

import argparse
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Dict, Optional, Tuple

import numpy as np

ROOT = Path("/home/dev/pro_efp")
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from pro_efp.movielens import configure_jax_movielens

configure_jax_movielens()

import jax
import jax.numpy as jnp
import jax.random as jr

from pro_efp.movielens.certify_v3 import (
    D8Reference,
    NRPTv3Config,
    SMCv3Config,
    build_bias_reference,
    build_d8_reference_from_map,
    certify_movielens_nrpt_v3,
    certify_movielens_smc,
    d8_conditional_base,
    fit_d8_reference_pilot,
    omega_from_d_blend_v3,
    probe_movielens_nrpt_v3_barrier,
)
from pro_efp.movielens.certify_v3_fast import (
    build_sorted_bipartite_data,
    fast_bipartite_inf_ghmc_step,
    fast_composite_v3_transition,
    fast_eval_psi_and_phi_u,
)
from pro_efp.movielens.data import load_movielens_1m
from pro_efp.movielens.model import OrdinalParams
from pro_efp.movielens.pt_efp import (
    _eval_psi_and_phi_zeta,
    bipartite_inf_ghmc_step,
    build_edges_for_prior,
    omega_from_d_blend,
    sample_std_normal_params,
)
from run_movielens_v2_benchmark import fit_or_load_phase0_locked, lam_pac_bayes_frac, seed_dir


OUT_DIR = ROOT / "results" / "paper_plots" / "movielens" / "cert_v3"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def _json_default(obj: Any) -> Any:
    if isinstance(obj, (np.floating, np.float32, np.float64)):
        return float(obj)
    if isinstance(obj, (np.integer, np.int32, np.int64)):
        return int(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(f"Not JSON serializable: {type(obj)}")


def _save_cert_result(res: Dict[str, Any], stem: str, z_bar: np.ndarray) -> Path:
    """Save JSON metadata (without large arrays) + npz arrays (mu_hat, mu_z_weighted, z_bar, P_val, P_test)."""
    arr_keys = ("mu_hat", "mu_pops", "mu_z_weighted", "P_val", "P_test")
    npz_path = OUT_DIR / f"{stem}_arrays.npz"
    save_kw = dict(
        z_bar=np.asarray(z_bar, dtype=np.float64),
        mu_hat=np.asarray(res["mu_hat"], dtype=np.float64),
        P_val=np.asarray(res["P_val"], dtype=np.float64),
        P_test=np.asarray(res["P_test"], dtype=np.float64),
    )
    if "mu_z_weighted" in res:
        save_kw["mu_z_weighted"] = np.asarray(res["mu_z_weighted"], dtype=np.float64)
    np.savez_compressed(npz_path, **save_kw)
    meta = {k: v for k, v in res.items() if k not in arr_keys}
    meta["arrays_npz"] = str(npz_path.relative_to(ROOT))
    json_path = OUT_DIR / f"{stem}.json"
    json_path.write_text(json.dumps(meta, indent=2, default=_json_default), encoding="utf-8")
    print(f"  [SAVED] {json_path} (+ {npz_path.name})", flush=True)
    return json_path


def _load_lam1_target(seed: int, slug: str) -> Tuple[np.ndarray, Optional[OrdinalParams]]:
    sdir = seed_dir(seed)
    mapping = {
        "stride_N16": ("lam1_matched_N16/efp_N16_T20k_outputs.npz", "lam1_matched_N16/efp_N16_T20k_final_bank.npz"),
        "stride_N4":  ("lam1_matched_N4/efp_N4_T20k_outputs.npz",   "lam1_matched_N4/efp_N4_T20k_final_bank.npz"),
        "stride_N1":  ("lam1_matched_N1/efp_N1_T20k_outputs.npz",   "lam1_matched_N1/efp_N1_T20k_final_bank.npz"),
        "pp_bip_N16": ("lam1_matched_N16/ps_bip_N16_T20k_probs.npz","lam1_matched_N16/ps_bip_N16_T20k_final_bank.npz"),
        "pp_joint_N16": ("lam1_matched_N16/ps_joint_N16_T20k_probs.npz", "lam1_matched_N16/ps_joint_N16_T20k_final_bank.npz"),
        "mfld_N16":   ("lam1_matched_N16/mfld_N16_T20k_probs.npz",  "lam1_matched_N16/mfld_N16_T20k_final_bank.npz"),
    }
    if slug not in mapping:
        raise ValueError(f"Unknown lam1 slug: {slug}")
    z_rel, b_rel = mapping[slug]
    z_bar = np.asarray(np.load(sdir / z_rel)["z_bar"], dtype=np.float64)
    bp = sdir / b_rel
    bank = None
    if bp.exists():
        fb = np.load(bp)
        bank = OrdinalParams(
            a=jnp.asarray(fb["a"], dtype=jnp.float64),
            b=jnp.asarray(fb["b"], dtype=jnp.float64),
            U=jnp.asarray(fb["U"], dtype=jnp.float64),
            V=jnp.asarray(fb["V"], dtype=jnp.float64),
        )
    return z_bar, bank


def stage_bench(seed: int = 0) -> None:
    """Microbenchmark old COO vs fast sorted-edge exact v3 K1, K1+K3, and K1+K2(DA i-SIR)+K3 on full MovieLens-1M."""
    ds = load_movielens_1m(seed=seed)
    prior, th_map, d_blend, _, _ = fit_or_load_phase0_locked(ds, seed)
    z_bar, _ = _load_lam1_target(seed, "stride_N16")
    tr, _, _ = build_edges_for_prior(ds, prior)
    w_e = 1.0 / np.maximum(z_bar, 1e-4)
    inv_z = jnp.asarray(w_e, dtype=jnp.float64)
    t_sbd = time.perf_counter()
    sbd = build_sorted_bipartite_data(tr, w_e, max_3d_deg=256)
    print(
        f"[SortedBipartite Build] {time.perf_counter()-t_sbd:.2f}s | n={sbd.n} | "
        f"light_u={sbd.n_lu_nodes}/{sbd.I} ({sbd.lu_local_i.shape[0]} edges), "
        f"light_v={sbd.n_lv_nodes}/{sbd.J} ({sbd.lv_local_j.shape[0]} edges)",
        flush=True,
    )
    ref_map = build_d8_reference_from_map(th_map, d_blend, prior, lam_over_n=1.0)

    K = 8
    I, J, D = ds.I, ds.J, prior.rank
    z0 = sample_std_normal_params(jr.key(123), I, J, D, prefix=(K,))
    _, phi0 = jax.jit(lambda z: jax.vmap(lambda z1: fast_eval_psi_and_phi_u(z1, sbd, prior))(z))(z0)
    jax.block_until_ready(phi0)
    om1 = jax.tree_util.tree_map(lambda x: x[0], omega_from_d_blend(d_blend, jnp.array([1.0]), 1.0))
    base1 = d8_conditional_base(jnp.float64(1.0), jnp.int32(16), None, I, J, D)
    eu = jnp.full((I,), 0.70, dtype=jnp.float64)
    ev = jnp.full((J,), 0.70, dtype=jnp.float64)
    tau1 = jnp.float64(1.0)
    n_reps = 10

    results = {}

    def _bench(name: str, fn, init_state):
        t_c = time.perf_counter()
        out = fn(init_state, jr.key(1))
        jax.block_until_ready(out)
        comp_s = time.perf_counter() - t_c
        t0 = time.perf_counter()
        st = init_state
        for i in range(n_reps):
            st = fn(st, jr.key(100 + i))
        jax.block_until_ready(st)
        dt = time.perf_counter() - t0
        ms_per_rep = 1000.0 * dt / float(n_reps * K)
        print(f"  {name:38s}: {ms_per_rep:6.3f} ms / (sweep·replica)  [compile={comp_s:.1f}s]", flush=True)
        results[name] = {"ms_per_sweep_replica": ms_per_rep, "compile_s": comp_s}
        return ms_per_rep

    # 1. Old COO (cached phi_u via _eval once outside)
    _, m_init, p_init = jax.jit(lambda z: jax.vmap(lambda z1: _eval_psi_and_phi_zeta(z1, inv_z, tr, prior, "ordinal"))(z))(z0)
    jax.block_until_ready(p_init)
    for f32 in [False, True]:
        @jax.jit
        def _coo(st, k, _f32=f32):
            zk, mk, pk = st
            ks = jr.split(k, K)
            def one(z1, m1, p1, k1):
                zn, mn, pn, *_ = bipartite_inf_ghmc_step(
                    z1, m1, p1, inv_z, tau1, om1, eu, ev, tr, prior, k1,
                    likelihood="ordinal", l_lf=3, step_jitter=0.15, fast_f32_grad=_f32,
                )
                return zn, mn, pn
            return jax.vmap(one)(zk, mk, pk, ks)
        _bench(f"COO_K1_cached (f32_grad={f32})", _coo, (z0, m_init, p_init))

    # 2. Fast sorted-edge K1 (f32_grad=False & True)
    for f32 in [False, True]:
        @jax.jit
        def _fast_k1(st, k, _f32=f32):
            zk, pk = st
            ks = jr.split(k, K)
            def one(z1, p1, k1):
                zn, pn, *_ = fast_bipartite_inf_ghmc_step(
                    z1, p1, sbd, prior, tau1, base1, om1, eu, ev, k1,
                    l_lf=3, step_jitter=0.15, fast_f32_grad=_f32,
                )
                return zn, pn
            return jax.vmap(one)(zk, pk, ks)
        _bench(f"FastSorted_K1 (f32_grad={f32})", _fast_k1, (z0, phi0))

    # 3. Fast K1 + K3
    @jax.jit
    def _fast_k1_k3(st, k):
        zk, pk = st
        ks = jr.split(k, K)
        def one(z1, p1, k1):
            zn, pn, *_ = fast_composite_v3_transition(
                z1, p1, sbd, prior, tau1, om1, eu, ev, k1,
                ref=ref_map, l_lf=3, step_jitter=0.15, fast_f32_grad=True,
                do_isir=False, do_k3=True,
            )
            return zn, pn
        return jax.vmap(one)(zk, pk, ks)
    _bench("FastSorted_K1+K3 (f32_grad=True)", _fast_k1_k3, (z0, phi0))

    # 4. Fast K1 + DA i-SIR (K2) + K3 variants
    for mode, nc in [("1d", 32), ("hybrid", 32), ("hybrid", 16)]:
        @jax.jit
        def _fast_full(st, k, _m=mode, _nc=nc):
            zk, pk = st
            ks = jr.split(k, K)
            def one(z1, p1, k1):
                zn, pn, *_ = fast_composite_v3_transition(
                    z1, p1, sbd, prior, tau1, om1, eu, ev, k1,
                    ref=ref_map, l_lf=3, step_jitter=0.15, fast_f32_grad=True,
                    do_isir=True, isir_mode=_m, isir_n_cand=_nc, isir_k_chunk=8, do_k3=True,
                )
                return zn, pn
            return jax.vmap(one)(zk, pk, ks)
        _bench(f"FastSorted_K1+K2({mode},K={nc})+K3", _fast_full, (z0, phi0))

    coo_f32 = results["COO_K1_cached (f32_grad=True)"]["ms_per_sweep_replica"]
    fast_f32 = results["FastSorted_K1 (f32_grad=True)"]["ms_per_sweep_replica"]
    print(f"\n  K1 (f32_grad=True): {coo_f32:.3f} -> {fast_f32:.3f} ms ({coo_f32 / fast_f32:.2f}x)", flush=True)
    out_p = OUT_DIR / f"speed_bench_s{seed}.json"
    out_p.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"  [SAVED] {out_p}", flush=True)


def stage_probe(seed: int = 0) -> None:
    """Compare D_8 Pi_ref (MAP vs cold pilot) barrier Lambda on Seed-0 lam=sqrt(np) AND lam=n."""
    ds = load_movielens_1m(seed=seed)
    prior, th_map, d_blend, _, _ = fit_or_load_phase0_locked(ds, seed)
    lam_pac = lam_pac_bayes_frac(ds)
    sdir = seed_dir(seed)

    z_pac = np.asarray(np.load(sdir / "efp_untemp_N16_outputs.npz")["z_bar"], dtype=np.float64)
    z_lam1, _ = _load_lam1_target(seed, "stride_N16")

    probes: Dict[str, Any] = {}

    # 1. lam = sqrt(n*p) with Jeffreys-optimal single-gauge pilot D8 ref
    print("\n--- Probe 1: Seed-0 efp_untemp_N16 (lam = sqrt(n*p) = 0.1868n) ---", flush=True)
    ref_pac = fit_d8_reference_pilot(
        ds, prior, th_map, d_blend, z_pac, lam_over_n=lam_pac, seed=seed,
    )
    probes["pac_d8_pilot_tau0"] = probe_movielens_nrpt_v3_barrier(
        ds, prior, d_blend, z_pac, ref_pac,
        lam_over_n=lam_pac, tau_min=0.0, n_rungs=32, n_ladders=2,
        n_adapt_rounds=3, sweeps_per_round=25, n_eval_sweeps=40,
        n_inner=2, isir_mode="hybrid", fast_f32_grad=True, replica_chunk=8, seed=seed,
        label="Probe-PAC-D8Pilot-tau0",
    )

    # 2. lam = n with Jeffreys-optimal single-gauge pilot D8 ref at tau_min = 0.0 AND tau_min = 0.20 fallback
    print("\n--- Probe 2: Seed-0 STRIDE N=16 (lam = n = 1.0n) ---", flush=True)
    ref_lam1 = fit_d8_reference_pilot(
        ds, prior, th_map, d_blend, z_lam1, lam_over_n=1.0, seed=seed,
    )
    probes["lam1_d8_pilot_tau0"] = probe_movielens_nrpt_v3_barrier(
        ds, prior, d_blend, z_lam1, ref_lam1,
        lam_over_n=1.0, tau_min=0.0, n_rungs=32, n_ladders=2,
        n_adapt_rounds=3, sweeps_per_round=25, n_eval_sweeps=40,
        n_inner=2, isir_mode="hybrid", fast_f32_grad=True, replica_chunk=8, seed=seed,
        label="Probe-Lam1-D8Pilot-tau0",
    )
    probes["lam1_d8_pilot_tau020"] = probe_movielens_nrpt_v3_barrier(
        ds, prior, d_blend, z_lam1, ref_lam1,
        lam_over_n=1.0, tau_min=0.20, n_rungs=32, n_ladders=2,
        n_adapt_rounds=3, sweeps_per_round=25, n_eval_sweeps=40,
        n_inner=2, isir_mode="hybrid", fast_f32_grad=True, replica_chunk=8, seed=seed,
        label="Probe-Lam1-D8Pilot-tau020",
    )

    out_p = OUT_DIR / f"barrier_probes_s{seed}.json"
    out_p.write_text(json.dumps(probes, indent=2, default=_json_default), encoding="utf-8")
    print(f"\n[SAVED] {out_p}", flush=True)


def _load_pac_target(seed: int, slug: str) -> np.ndarray:
    sdir = seed_dir(seed)
    mapping = {
        "efp_untemp_N16": "efp_untemp_N16_outputs.npz",
        "efp_untemp_N1": "efp_untemp_N1_outputs.npz",
        "pt_efp_N1_prior": "pt_efp_N1_prior_outputs.npz",
        "baseline_ps_mcmc_bipartite_N16": "baseline_ps_mcmc_bipartite_N16_probs.npz",
        "baseline_ps_mcmc_joint_N16": "baseline_ps_mcmc_joint_N16_probs.npz",
        "baseline_mfld_N64": "baseline_mfld_N64_probs.npz",
        "baseline_mfld_N16": "baseline_mfld_N16_probs.npz",
        "matched_ps_bip_N16": "matched_N16/ps_bip_N16_T20k_probs.npz",
        "matched_ps_joint_N16": "matched_N16/ps_joint_N16_T20k_probs.npz",
        "matched_mfld_N16": "matched_N16/mfld_N16_T20k_probs.npz",
    }
    rel = mapping.get(slug)
    if rel is None:
        raise ValueError(f"Unknown PAC slug: {slug}. Choices: {sorted(mapping)}")
    return np.asarray(np.load(sdir / rel)["z_bar"], dtype=np.float64)


def stage_pilot_pac(
    seed: int = 0,
    slug: str = "efp_untemp_N16",
    nrpt_ladders: int = 4,
    nrpt_rungs: int = 96,
    nrpt_tau_min: float = 0.48,
    nrpt_inner: int = 1,
    nrpt_isir_stride: int = 2,
    nrpt_keep: int = 700,
    smc_pops: int = 9,
    smc_particles: int = 16,
    smc_ess: float = 0.65,
    smc_krejuv: int = 2,
    smc_k_lo: Optional[int] = 3,
    smc_k_mid: Optional[int] = 10,
    smc_k_hi: Optional[int] = 18,
    smc_k_top: Optional[int] = 22,
    smc_tau_mid: float = 0.45,
    smc_tau_hi: float = 0.60,
    smc_tau_top: float = 0.90,
    smc_llf: int = 5,
    smc_do_k4: bool = True,
    smc_do_k5: bool = True,
    smc_waste_free: bool = True,
    smc_run_sandwich: bool = True,
    smc_cold_equil: int = 60,
    smc_cold_keep: int = 120,
    smc_tag: str = "",
    ref_type: str = "bias",
    arch: str = "both",
) -> None:
    """Certify Seed-`seed` target `slug` at lam = sqrt(n*p) = 0.1868n with Exact Bidirectional Waste-Free SMC."""
    from pro_efp.movielens.certify_v3 import _find_qz_map_newton
    from pro_efp.movielens.pt_efp import unwhiten, whiten

    ds = load_movielens_1m(seed=seed)
    prior, th_map, d_blend, _, _ = fit_or_load_phase0_locked(ds, seed)
    lam_pac = lam_pac_bayes_frac(ds)
    z_pac = _load_pac_target(seed, slug)

    if ref_type == "bias":
        ref_pac = build_bias_reference(th_map, d_blend, prior, lam_over_n=lam_pac)
        print(f"  [BiasRef] lam/n={lam_pac:.4f} slug={slug} | mean(s_a,s_b)=({float(ref_pac.s_a.mean()):.3f},{float(ref_pac.s_b.mean()):.3f}), U,V ~ N(0,I)", flush=True)
    else:
        ref_pac = fit_d8_reference_pilot(ds, prior, th_map, d_blend, z_pac, lam_over_n=lam_pac, seed=seed)
    rsuf = "" if ref_type == "d8" else f"_{ref_type}"
    tsuf = f"_t{int(round(100*nrpt_tau_min)):02d}" if nrpt_tau_min > 0 else ""
    tagsuf = f"_{smc_tag}" if smc_tag else ""
    short_slug = "efpN16" if slug == "efp_untemp_N16" else slug

    if arch in ("both", "smc"):
        res_smc = certify_movielens_smc(
            ds, prior, d_blend, z_pac,
            SMCv3Config(
                n_populations=smc_pops, n_particles=smc_particles, ess_target=smc_ess, k_rejuv=smc_krejuv,
                k_rejuv_lo=smc_k_lo, k_rejuv_mid=smc_k_mid, k_rejuv_hi=smc_k_hi, k_rejuv_top=smc_k_top,
                tau_mid=smc_tau_mid, tau_hi=smc_tau_hi, tau_top=smc_tau_top,
                do_k4=smc_do_k4, do_k5=smc_do_k5, waste_free=smc_waste_free, run_sandwich=smc_run_sandwich,
                freeze_schedule_after_pop0=True,
                n_adapt_cold=20, n_equil_cold=smc_cold_equil, n_keep_cold=smc_cold_keep, cold_thin=2, pred_stride=8,
                l_lf=smc_llf, step_jitter=0.15, isir_mode="hybrid", isir_max_3d_cap=256,
                isir_n_cand=32, isir_k_chunk=8, lam_over_n=lam_pac,
                fast_f32_grad=True, particle_chunk=8, seed=seed,
            ),
            ref=ref_pac, label=f"SMCv3-{ref_type}{tagsuf}-PAC-{short_slug}-s{seed}",
        )
        _save_cert_result(res_smc, f"pilot_pac_smc{rsuf}{tagsuf}_{short_slug}_s{seed}", z_pac)

    if arch in ("both", "nrpt"):
        tr, _, _ = build_edges_for_prior(ds, prior)
        sbd_pac = build_sorted_bipartite_data(tr, lam_pac / np.maximum(z_pac, 1e-4), max_3d_deg=256)
        z_qmap = jax.jit(lambda z: _find_qz_map_newton(z, sbd_pac, prior, 40))(whiten(th_map, prior))
        th_qmap = unwhiten(z_qmap, prior)
        bank_qmap = jax.tree_util.tree_map(lambda a: a[None, ...], th_qmap)
        res_nrpt = certify_movielens_nrpt_v3(
            ds, prior, d_blend, z_pac,
            NRPTv3Config(
                n_ladders=nrpt_ladders, n_rungs=nrpt_rungs, tau_min=nrpt_tau_min,
                n_adapt_rounds=3, sweeps_per_adapt_round=40,
                n_equil_sweeps=80, n_keep=nrpt_keep, n_inner=nrpt_inner,
                l_lf=3, step_jitter=0.15, isir_mode="hybrid", isir_max_3d_cap=256,
                isir_n_cand=16, isir_k_chunk=8, isir_stride=nrpt_isir_stride, lam_over_n=lam_pac,
                fast_f32_grad=True, replica_chunk=8, pred_stride=4, chunk_size=50, seed=seed,
            ),
            ref=ref_pac, init_bank_theta=bank_qmap, label=f"NRPTv3-{ref_type}{tsuf}-PAC-{short_slug}-s{seed}",
        )
        _save_cert_result(res_nrpt, f"pilot_pac_nrpt{rsuf}{tsuf}_{short_slug}_s{seed}", z_pac)


def stage_pilot_lam1(
    seed: int = 0,
    slug: str = "stride_N16",
    nrpt_ladders: int = 4,
    nrpt_rungs: int = 144,
    nrpt_tau_min: float = 0.50,
    nrpt_inner: int = 1,
    nrpt_isir_stride: int = 2,
    nrpt_keep: int = 600,
    smc_pops: int = 8,
    smc_particles: int = 16,
    smc_ess: float = 0.65,
    smc_krejuv: int = 3,
    smc_k_lo: Optional[int] = 3,
    smc_k_mid: Optional[int] = 6,
    smc_k_hi: Optional[int] = 20,
    smc_k_top: Optional[int] = 14,
    smc_tau_mid: float = 0.10,
    smc_tau_hi: float = 0.65,
    smc_tau_top: float = 0.92,
    smc_llf: int = 5,
    smc_do_k4: bool = True,
    smc_do_k5: bool = True,
    smc_run_sandwich: bool = True,
    smc_cold_equil: int = 60,
    smc_cold_keep: int = 120,
    smc_tag: str = "",
    smc_bank_audit: bool = True,
    ref_type: str = "bias",
    arch: str = "both",
) -> None:
    """Head-to-head NRPT-v3 vs Exact Bidirectional SMC on Seed-0 lam = n!"""
    ds = load_movielens_1m(seed=seed)
    prior, th_map, d_blend, _, _ = fit_or_load_phase0_locked(ds, seed)
    z_bar, bank = _load_lam1_target(seed, slug)

    if ref_type == "bias":
        ref_lam1 = build_bias_reference(th_map, d_blend, prior, lam_over_n=1.0)
        print(f"  [BiasRef] lam/n=1.0000 | mean(s_a,s_b)=({float(ref_lam1.s_a.mean()):.3f},{float(ref_lam1.s_b.mean()):.3f}), U,V ~ N(0,I)", flush=True)
    else:
        ref_lam1 = fit_d8_reference_pilot(ds, prior, th_map, d_blend, z_bar, lam_over_n=1.0, seed=seed)
    rsuf = "" if ref_type == "d8" else f"_{ref_type}"
    tsuf = f"_t{int(round(100*nrpt_tau_min)):02d}" if nrpt_tau_min > 0 else ""
    tagsuf = f"_{smc_tag}" if smc_tag else ""

    if arch in ("both", "smc"):
        res_smc = certify_movielens_smc(
            ds, prior, d_blend, z_bar,
            SMCv3Config(
                n_populations=smc_pops, n_particles=smc_particles, ess_target=smc_ess, k_rejuv=smc_krejuv,
                k_rejuv_lo=smc_k_lo, k_rejuv_mid=smc_k_mid, k_rejuv_hi=smc_k_hi, k_rejuv_top=smc_k_top,
                tau_mid=smc_tau_mid, tau_hi=smc_tau_hi, tau_top=smc_tau_top,
                do_k4=smc_do_k4, do_k5=smc_do_k5, run_sandwich=smc_run_sandwich,
                freeze_schedule_after_pop0=True,
                n_adapt_cold=20, n_equil_cold=smc_cold_equil, n_keep_cold=smc_cold_keep, cold_thin=2, pred_stride=8,
                l_lf=smc_llf, step_jitter=0.15, isir_mode="hybrid", isir_max_3d_cap=256,
                isir_n_cand=32, isir_k_chunk=8, lam_over_n=1.0,
                fast_f32_grad=True, particle_chunk=8, seed=seed,
            ),
            ref=ref_lam1, init_bank_theta=(bank if smc_bank_audit else None),
            label=f"SMCv3-{ref_type}{tagsuf}-Lam1-{slug}-s{seed}",
        )
        _save_cert_result(res_smc, f"pilot_lam1_smc{rsuf}{tagsuf}_{slug}_s{seed}", z_bar)

    if arch in ("both", "nrpt"):
        res_nrpt = certify_movielens_nrpt_v3(
            ds, prior, d_blend, z_bar,
            NRPTv3Config(
                n_ladders=nrpt_ladders, n_rungs=nrpt_rungs, tau_min=nrpt_tau_min,
                n_adapt_rounds=3, sweeps_per_adapt_round=40,
                n_equil_sweeps=80, n_keep=nrpt_keep, n_inner=nrpt_inner,
                l_lf=3, step_jitter=0.15, isir_mode="hybrid", isir_max_3d_cap=256,
                isir_n_cand=16, isir_k_chunk=8, isir_stride=nrpt_isir_stride, lam_over_n=1.0,
                fast_f32_grad=True, replica_chunk=8, pred_stride=4, chunk_size=50, seed=seed,
            ),
            ref=ref_lam1, init_bank_theta=bank, label=f"NRPTv3-{ref_type}{tsuf}-Lam1-{slug}-s{seed}",
        )
        _save_cert_result(res_nrpt, f"pilot_lam1_nrpt{rsuf}{tsuf}_{slug}_s{seed}", z_bar)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", required=True, choices=["bench", "probe", "pilot_pac", "certify_pac", "pilot_lam1", "certify_lam1"])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--slug", type=str, default="efp_untemp_N16")
    parser.add_argument("--targets", type=str, default="efp_untemp_N16,baseline_mfld_N64,baseline_ps_mcmc_bipartite_N16")
    parser.add_argument("--arch", type=str, default="both", choices=["both", "nrpt", "smc"])
    parser.add_argument("--ref-type", type=str, default="bias", choices=["bias", "d8"])
    parser.add_argument("--nrpt-ladders", type=int, default=4)
    parser.add_argument("--nrpt-rungs", type=int, default=96)
    parser.add_argument("--nrpt-tau-min", type=float, default=0.48)
    parser.add_argument("--nrpt-inner", type=int, default=1)
    parser.add_argument("--nrpt-isir-stride", type=int, default=2)
    parser.add_argument("--nrpt-keep", type=int, default=700)
    parser.add_argument("--smc-pops", type=int, default=9)
    parser.add_argument("--smc-particles", type=int, default=16)
    parser.add_argument("--smc-ess", type=float, default=0.65)
    parser.add_argument("--smc-krejuv", type=int, default=3)
    parser.add_argument("--smc-k-lo", type=int, default=None)
    parser.add_argument("--smc-k-mid", type=int, default=None)
    parser.add_argument("--smc-k-hi", type=int, default=None)
    parser.add_argument("--smc-k-top", type=int, default=None)
    parser.add_argument("--smc-tau-mid", type=float, default=None)
    parser.add_argument("--smc-tau-hi", type=float, default=None)
    parser.add_argument("--smc-tau-top", type=float, default=None)
    parser.add_argument("--smc-llf", type=int, default=5)
    parser.add_argument("--smc-no-k4", action="store_true")
    parser.add_argument("--smc-no-k5", action="store_true")
    parser.add_argument("--smc-no-waste-free", action="store_true")
    parser.add_argument("--smc-no-sandwich", action="store_true")
    parser.add_argument("--smc-no-bank-audit", action="store_true")
    parser.add_argument("--smc-cold-equil", type=int, default=60)
    parser.add_argument("--smc-cold-keep", type=int, default=120)
    parser.add_argument("--smc-tag", type=str, default="")
    args = parser.parse_args()

    if args.stage == "bench":
        stage_bench(seed=args.seed)
    elif args.stage == "probe":
        stage_probe(seed=args.seed)
    elif args.stage in ("pilot_pac", "certify_pac"):
        slugs = [args.slug] if args.stage == "pilot_pac" else [s.strip() for s in args.targets.split(",") if s.strip()]
        for sl in slugs:
            stage_pilot_pac(
                seed=args.seed, slug=sl, nrpt_ladders=args.nrpt_ladders, nrpt_rungs=args.nrpt_rungs,
                nrpt_tau_min=args.nrpt_tau_min, nrpt_inner=args.nrpt_inner,
                nrpt_isir_stride=args.nrpt_isir_stride, nrpt_keep=args.nrpt_keep,
                smc_pops=args.smc_pops, smc_particles=args.smc_particles, smc_ess=args.smc_ess,
                smc_krejuv=args.smc_krejuv,
                smc_k_lo=(3 if args.smc_k_lo is None else args.smc_k_lo),
                smc_k_mid=(10 if args.smc_k_mid is None else args.smc_k_mid),
                smc_k_hi=(18 if args.smc_k_hi is None else args.smc_k_hi),
                smc_k_top=(22 if args.smc_k_top is None else args.smc_k_top),
                smc_tau_mid=(0.45 if args.smc_tau_mid is None else args.smc_tau_mid),
                smc_tau_hi=(0.60 if args.smc_tau_hi is None else args.smc_tau_hi),
                smc_tau_top=(0.90 if args.smc_tau_top is None else args.smc_tau_top),
                smc_llf=args.smc_llf, smc_do_k4=(not args.smc_no_k4), smc_do_k5=(not args.smc_no_k5),
                smc_waste_free=(not args.smc_no_waste_free),
                smc_run_sandwich=(not args.smc_no_sandwich),
                smc_cold_equil=args.smc_cold_equil, smc_cold_keep=args.smc_cold_keep,
                smc_tag=args.smc_tag, ref_type=args.ref_type, arch=args.arch,
            )
    elif args.stage in ("pilot_lam1", "certify_lam1"):
        slugs = [args.slug] if args.stage == "pilot_lam1" else [s.strip() for s in args.targets.split(",") if s.strip()]
        for sl in slugs:
            stage_pilot_lam1(
                seed=args.seed, slug=sl, nrpt_ladders=args.nrpt_ladders, nrpt_rungs=args.nrpt_rungs,
                nrpt_tau_min=args.nrpt_tau_min, nrpt_inner=args.nrpt_inner,
                nrpt_isir_stride=args.nrpt_isir_stride, nrpt_keep=args.nrpt_keep,
                smc_pops=args.smc_pops, smc_particles=args.smc_particles, smc_ess=args.smc_ess,
                smc_krejuv=args.smc_krejuv,
                smc_k_lo=(3 if args.smc_k_lo is None else args.smc_k_lo),
                smc_k_mid=(6 if args.smc_k_mid is None else args.smc_k_mid),
                smc_k_hi=(20 if args.smc_k_hi is None else args.smc_k_hi),
                smc_k_top=(14 if args.smc_k_top is None else args.smc_k_top),
                smc_tau_mid=(0.10 if args.smc_tau_mid is None else args.smc_tau_mid),
                smc_tau_hi=(0.65 if args.smc_tau_hi is None else args.smc_tau_hi),
                smc_tau_top=(0.92 if args.smc_tau_top is None else args.smc_tau_top),
                smc_llf=args.smc_llf, smc_do_k4=(not args.smc_no_k4), smc_do_k5=(not args.smc_no_k5),
                smc_run_sandwich=(not args.smc_no_sandwich), smc_bank_audit=(not args.smc_no_bank_audit),
                smc_cold_equil=args.smc_cold_equil, smc_cold_keep=args.smc_cold_keep,
                smc_tag=args.smc_tag, ref_type=args.ref_type, arch=args.arch,
            )


if __name__ == "__main__":
    main()
