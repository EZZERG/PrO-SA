#!/usr/bin/env python3
"""Seed-0 Full-Epoch Tilt-Competitiveness Push for MovieLens-1M (lam = sqrt(n*p) = 0.1868n).

Stages (`--stage`):
  bench        : 15-second speed & FP32-vs-FP64 RB precision audit on full MovieLens-1M.
  attempt1     : Pure Algorithm 1 STRIDE-v3 (K1..K5 + RB K5/K2b + UV metric adapt + Ruppert-Polyak sublinear alpha_t).
  attempt2     : Phase-D Frozen-Dual Damped Woodbury-Newton Polish (starting from attempt1, old efp_untemp_N16, or MB-STRIDE).
  certify      : Exact Bidirectional Std SMCv3 certification on a saved candidate z_bar npz.
  polyak_mix   : Zero-extra-cost Exact Bidirectional Std SMCv3 evaluation of Polyak-averaged tilt mixture
                 Q_bar_tilt = (1/L) sum_{l=1}^L Q_{z_subblock[l]}.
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
from typing import Any, Dict, Optional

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
    SMCv3Config,
    build_bias_reference,
    certify_movielens_smc,
    d8_conditional_base,
    gl2_r5_group_sweep,
)
from pro_efp.movielens.certify_v3_fast import (
    D16_MATS,
    _prob_f64,
    build_sorted_bipartite_data,
    fast_bipartite_inf_ghmc_step,
    fast_eval_psi_and_phi_u,
    fast_k4_joint_scale_step,
)
from pro_efp.movielens.data import load_movielens_1m
from pro_efp.movielens.model import OrdinalParams
from pro_efp.movielens.pt_efp import (
    BipartiteOmega,
    bregman_d_l,
    build_edges_for_prior,
    omega_from_d_blend,
    sample_std_normal_params,
    whiten,
)
from pro_efp.movielens.stride_v3 import (
    PhaseDPolishConfig,
    STRIDEv3Config,
    evaluate_polyak_tilt_mixture_smc,
    fast_k2b_mapfree_1d_isir_sweep_rb,
    fast_k5_d16_orbit_sweep_rb,
    run_movielens_stride_v3,
    run_phase_d_dual_polish,
)
from run_movielens_v2_benchmark import fit_or_load_phase0_locked, lam_pac_bayes_frac, seed_dir


OUT_DIR = ROOT / "results" / "movielens_v2" / "tilt_push_s0"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def _json_default(obj: Any) -> Any:
    if isinstance(obj, (np.floating, np.float32, np.float64)):
        return float(obj)
    if isinstance(obj, (np.integer, np.int32, np.int64)):
        return int(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(f"Not JSON serializable: {type(obj)}")


def stage_bench(seed: int = 0) -> None:
    """Measure exact ms/(sweep*particle) for K1+K3, K5+RB, K2b+RB, K4, and audit FP32 RB accuracy vs exact FP64."""
    ds = load_movielens_1m(seed=seed)
    prior, th_map, d_blend, _, _ = fit_or_load_phase0_locked(ds, seed)
    lam_pac = lam_pac_bayes_frac(ds)
    z_ref = np.asarray(np.load(seed_dir(seed) / "efp_untemp_N16_outputs.npz")["z_bar"], dtype=np.float64)
    tr, _, _ = build_edges_for_prior(ds, prior)
    sbd = build_sorted_bipartite_data(tr, lam_pac / np.maximum(z_ref, 1e-4), max_3d_deg=256)
    I, J, D = ds.I, ds.J, prior.rank
    om1 = jax.tree_util.tree_map(lambda x: x[0], omega_from_d_blend(d_blend, jnp.array([1.0]), lam_pac))
    base1 = d8_conditional_base(jnp.float64(1.0), jnp.int32(16), None, I, J, D)
    eu = jnp.full((I,), 0.70, dtype=jnp.float64)
    ev = jnp.full((J,), 0.70, dtype=jnp.float64)
    tau1 = jnp.float64(1.0)

    K = 8
    z0 = sample_std_normal_params(jr.key(42), I, J, D, prefix=(K,))
    _, phi0 = jax.jit(lambda z: jax.vmap(lambda z1: fast_eval_psi_and_phi_u(z1, sbd, prior))(z))(z0)
    jax.block_until_ready(phi0)

    def _time(name, fn, st0, reps=10):
        tc = time.perf_counter()
        out = fn(st0, jr.key(1))
        jax.block_until_ready(out)
        cs = time.perf_counter() - tc
        t0 = time.perf_counter()
        st = st0
        for i in range(reps):
            st = fn(st, jr.key(10 + i))
        jax.block_until_ready(st)
        ms = 1000.0 * (time.perf_counter() - t0) / float(reps * K)
        print(f"  {name:34s}: {ms:6.3f} ms/(sweep·p)  [compile={cs:.1f}s]", flush=True)
        return ms

    @jax.jit
    def f_k1k3(st, k):
        zk, pk = st
        ks = jr.split(k, K)
        def one(z1, p1, k1):
            k1a, k1b = jr.split(k1, 2)
            zn, pn, *_ = fast_bipartite_inf_ghmc_step(z1, p1, sbd, prior, tau1, base1, om1, eu, ev, k1a, l_lf=3, fast_f32_grad=True)
            zn = gl2_r5_group_sweep(zn, prior, base1, k1b, isotropic_zero_mean=True)
            return zn, pn
        return jax.vmap(one)(zk, pk, ks)

    @jax.jit
    def f_k5_norb(st, k):
        zk, pk = st
        ks = jr.split(k, K)
        def one(z1, p1, k1):
            zn, pn, _, _, _, _ = fast_k5_d16_orbit_sweep_rb(z1, p1, sbd, prior, tau1, base1, k1, return_rb=False)
            return zn, pn
        return jax.vmap(one)(zk, pk, ks)

    @jax.jit
    def f_k5_rb(st, k):
        zk, pk = st
        ks = jr.split(k, K)
        def one(z1, p1, k1):
            zn, pn, prb, _, _, _ = fast_k5_d16_orbit_sweep_rb(z1, p1, sbd, prior, tau1, base1, k1, return_rb=True)
            return zn, pn
        return jax.vmap(one)(zk, pk, ks)

    @jax.jit
    def f_k2b_rb(st, k):
        zk, pk = st
        ks = jr.split(k, K)
        def one(z1, p1, k1):
            zn, pn, prb, _, _, _ = fast_k2b_mapfree_1d_isir_sweep_rb(z1, p1, sbd, prior, tau1, base1, k1, n_cand=32, k_chunk=8, return_rb=True)
            return zn, pn
        return jax.vmap(one)(zk, pk, ks)

    @jax.jit
    def f_k4(st, k):
        zk, pk = st
        ks = jr.split(k, K)
        def one(z1, p1, k1):
            zn, pn, _ = fast_k4_joint_scale_step(z1, p1, sbd, prior, tau1, base1, k1, sig_s=0.006)
            return zn, pn
        return jax.vmap(one)(zk, pk, ks)

    ms_k1k3 = _time("K1(l_lf=3)+K3", f_k1k3, (z0, phi0))
    ms_k5_no = _time("K5 (no RB)", f_k5_norb, (z0, phi0))
    ms_k5_rb = _time("K5 (+ RB)", f_k5_rb, (z0, phi0))
    ms_k2b_rb = _time("K2b MAP-free (+ RB, K=32)", f_k2b_rb, (z0, phi0))
    ms_k4 = _time("K4 (joint scale)", f_k4, (z0, phi0))
    amort = ms_k1k3 + 0.5 * ms_k5_rb + 0.5 * ms_k4 + 0.25 * ms_k2b_rb
    print(f"\n  Amortized (K1+K3 + 0.5*K5_RB + 0.5*K4 + 0.25*K2b_RB): {amort:.3f} ms/(sweep·p)", flush=True)
    print(f"    N=16, T=10k (s_it=1): {amort * 16 * 10_000 / 60_000:.1f} min", flush=True)
    print(f"    N=32, T=6k  (s_it=1): {amort * 32 * 6_000 / 60_000:.1f} min", flush=True)
    print(f"    N=16, T=6k  (s_it=2): {amort * 16 * 12_000 / 60_000:.1f} min", flush=True)

    # Audit FP32 RB vs exact FP64 K5 expectation on 1 equilibrium-like particle (MAP-warmed)
    z_chk = whiten(th_map, prior)
    _, phi_chk = fast_eval_psi_and_phi_u(z_chk, sbd, prior)
    # Check single user-side FP32 RB vs exact FP64 loop over all 32 D_16 orientations!
    k_audit = jr.key(2026)
    k_phi, _, _ = jr.split(k_audit, 3)
    phi_ang = jr.uniform(k_phi, shape=(I,), minval=0.0, maxval=math.pi, dtype=jnp.float64)
    cp, sp = jnp.cos(phi_ang), jnp.sin(phi_ang)
    R_p = jnp.stack([jnp.stack([cp, -sp], axis=-1), jnp.stack([sp, cp], axis=-1)], axis=-2)
    U_all = jnp.einsum("bki,bji->bkj", jnp.einsum("bi,kij->bkj", jnp.einsum("bi,bij->bj", z_chk.U, R_p), D16_MATS), R_p)
    bc = sbd.mu0 + prior.sigma_b * (z_chk.a[sbd.u_i] + z_chk.b[sbd.u_j])
    Vf = z_chk.V[sbd.u_j]
    # Exact FP64 pass over 32 orientations
    def _exact_f64_k5():
        def _one_k(k_i):
            mk = bc + prior.gamma2 * jnp.sum(U_all[sbd.u_i, k_i] * Vf, axis=-1)
            phk = _prob_f64(mk, sbd.u_tlo, sbd.u_thi, sbd.u_c1, sbd.u_c5, sbd.u_c15, prior.sigma0)
            psik = jax.ops.segment_sum(phk * sbd.u_w, sbd.u_i, num_segments=I, indices_are_sorted=True)
            return psik, phk
        psis = []
        for k_i in range(32):
            psik, _ = _one_k(k_i)
            psis.append(psik)
        psi_mat = jnp.stack(psis, axis=-1)
        pw = jax.nn.softmax(psi_mat, axis=-1)  # norm constant on D_16 at tau=1!
        acc = jnp.zeros((sbd.n,), dtype=jnp.float64)
        for k_i in range(32):
            _, phk = _one_k(k_i)
            acc = acc + pw[sbd.u_i, k_i] * phk
        return acc
    phi_rb_f64 = np.asarray(jax.jit(_exact_f64_k5)(), dtype=np.float64)
    from pro_efp.movielens.stride_v3 import _k5_d16_orbit_side_rb
    _, _, phi_rb_s1, jmp_u, s2_acc = jax.jit(lambda: _k5_d16_orbit_side_rb(
        z_chk.U, base1.m_U, base1.sig_U, z_chk.a, z_chk.b, z_chk.V, phi_chk,
        sbd.u_i, sbd.u_j, sbd.u_tlo, sbd.u_thi, sbd.u_tlo32, sbd.u_thi32,
        sbd.u_c1, sbd.u_c5, sbd.u_c15, sbd.u_w, sbd.u_w32, sbd.mu0, tau1, prior, k_audit, return_rb=True,
    ))()
    phi_rb_s1_np = np.asarray(phi_rb_s1, dtype=np.float64)
    abs_err = np.abs(phi_rb_s1_np - phi_rb_f64)
    print(
        f"\n  [K5-RB FP32-Stage1 vs Exact FP64 Audit on full MovieLens-1M] "
        f"max_abs={abs_err.max():.2e}, mean_abs={abs_err.mean():.2e}, "
        f"rms_rel={np.sqrt(np.mean((abs_err/np.maximum(phi_rb_f64, 1e-4))**2)):.2e}, "
        f"jmp_u={float(jmp_u):.3f}, stage2_acc={float(s2_acc):.5f}",
        flush=True,
    )


def stage_attempt1(args) -> None:
    """Run Pure Algorithm 1 STRIDE-v3 at lam = 0.1868n on Seed 0."""
    ds = load_movielens_1m(seed=args.seed)
    prior, _, d_blend, _, _ = fit_or_load_phase0_locked(ds, args.seed)
    lam_pac = lam_pac_bayes_frac(ds)
    z_old = np.asarray(np.load(seed_dir(args.seed) / "efp_untemp_N16_outputs.npz")["z_bar"], dtype=np.float64)

    cfg = STRIDEv3Config(
        n_particles=args.n_particles,
        n_iters=args.n_iters,
        s_it=args.s_it,
        l_lf=args.l_lf,
        k5_stride=args.k5_stride,
        k4_stride=args.k4_stride,
        k2b_stride=args.k2b_stride,
        use_rb_dual=(not args.no_rb),
        adapt_uv_metric=True,
        lam_over_n=lam_pac,
        lam_ramp_frac=args.ramp_frac,
        adapt_frac=args.adapt_frac,
        tail_start_frac=args.tail_frac,
        n_subblocks=args.n_subblocks,
        gain_c=args.gain_c,
        gain_beta=args.gain_beta,
        gain_b=args.gain_b,
        alpha_max=args.alpha_max,
        particle_block=min(8, args.n_particles),
        pred_stride=args.pred_stride,
        chunk_size=args.chunk_size,
        log_every=args.log_every,
        seed=args.seed,
    )
    init_z_orig = None
    init_bank_zeta = None
    init_omega = None
    init_leu = None
    init_lev = None
    if args.resume_npz:
        rp = Path(args.resume_npz)
        if not rp.is_absolute():
            rp = ROOT / rp
        rd = np.load(rp)
        init_z_orig = np.asarray(rd["z_final"], dtype=np.float64)
        th_bk = OrdinalParams(
            a=jnp.asarray(rd["bank_a"], dtype=jnp.float64),
            b=jnp.asarray(rd["bank_b"], dtype=jnp.float64),
            U=jnp.asarray(rd["bank_U"], dtype=jnp.float64),
            V=jnp.asarray(rd["bank_V"], dtype=jnp.float64),
        )
        init_bank_zeta = jax.vmap(lambda t1: whiten(t1, prior))(th_bk)
        init_omega = BipartiteOmega(
            a=jnp.asarray(rd["om_a"], dtype=jnp.float64),
            b=jnp.asarray(rd["om_b"], dtype=jnp.float64),
            u=jnp.asarray(rd["om_u"], dtype=jnp.float64),
            v=jnp.asarray(rd["om_v"], dtype=jnp.float64),
        )
        init_leu = jnp.asarray(rd["log_eu"], dtype=jnp.float64)
        init_lev = jnp.asarray(rd["log_ev"], dtype=jnp.float64)
    stem = args.tag or f"attempt1_stridev3_N{args.n_particles}_T{args.n_iters}_s{args.s_it}"
    res = run_movielens_stride_v3(
        ds, prior, d_blend, cfg,
        init_z_orig=init_z_orig, init_bank_zeta=init_bank_zeta,
        init_omega=init_omega, init_log_eu=init_leu, init_log_ev=init_lev,
        label=stem,
    )
    dl_vs_old = bregman_d_l(res["z_bar"], z_old, z_floor=1e-4)
    print(f"  [{stem}] D_L(z_bar_new, z_bar_old_efpN16) = {dl_vs_old:.3e}", flush=True)

    npz_p = OUT_DIR / f"{stem}_outputs.npz"
    np.savez_compressed(
        npz_p,
        z_bar=res["z_bar"],
        z_bar_lin=res["z_bar_lin"],
        z_final=res["z_final"],
        z_subblocks=res["z_subblocks"],
        P_val=res["P_val"],
        P_test=res["P_test"],
        bank_a=res["final_bank_theta"][0],
        bank_b=res["final_bank_theta"][1],
        bank_U=res["final_bank_theta"][2],
        bank_V=res["final_bank_theta"][3],
        om_a=np.asarray(res["frozen_omega"].a, dtype=np.float64),
        om_b=np.asarray(res["frozen_omega"].b, dtype=np.float64),
        om_u=np.asarray(res["frozen_omega"].u, dtype=np.float64),
        om_v=np.asarray(res["frozen_omega"].v, dtype=np.float64),
        log_eu=np.asarray(res["frozen_log_eu"], dtype=np.float64),
        log_ev=np.asarray(res["frozen_log_ev"], dtype=np.float64),
    )
    skip = {"z_bar", "z_bar_lin", "z_final", "z_subblocks", "P_val", "P_test",
            "final_bank_zeta", "final_bank_theta", "frozen_omega", "frozen_log_eu", "frozen_log_ev"}
    meta = {k: v for k, v in res.items() if k not in skip}
    meta["dl_vs_old_efpN16"] = float(dl_vs_old)
    meta["outputs_npz"] = str(npz_p.relative_to(ROOT))
    json_p = OUT_DIR / f"{stem}.json"
    json_p.write_text(json.dumps(meta, indent=2, default=_json_default), encoding="utf-8")
    print(f"  [SAVED] {json_p} (+ {npz_p.name})", flush=True)


def stage_attempt2(args) -> None:
    """Run Phase-D Frozen-Dual Damped Woodbury-Newton Polish from a saved npz."""
    ds = load_movielens_1m(seed=args.seed)
    prior, _, d_blend, _, _ = fit_or_load_phase0_locked(ds, args.seed)
    lam_pac = lam_pac_bayes_frac(ds)

    src_p = Path(args.init_npz)
    if not src_p.is_absolute():
        src_p = ROOT / src_p
    dat = np.load(src_p)
    z_init = np.asarray(dat[args.z_key], dtype=np.float64)

    init_bank_zeta = None
    init_omega = None
    init_leu = None
    init_lev = None
    if "bank_a" in dat:
        th_bk = OrdinalParams(
            a=jnp.asarray(dat["bank_a"], dtype=jnp.float64),
            b=jnp.asarray(dat["bank_b"], dtype=jnp.float64),
            U=jnp.asarray(dat["bank_U"], dtype=jnp.float64),
            V=jnp.asarray(dat["bank_V"], dtype=jnp.float64),
        )
        init_bank_zeta = jax.vmap(lambda t1: whiten(t1, prior))(th_bk)
    if "om_a" in dat:
        init_omega = BipartiteOmega(
            a=jnp.asarray(dat["om_a"], dtype=jnp.float64),
            b=jnp.asarray(dat["om_b"], dtype=jnp.float64),
            u=jnp.asarray(dat["om_u"], dtype=jnp.float64),
            v=jnp.asarray(dat["om_v"], dtype=jnp.float64),
        )
    if "log_eu" in dat:
        init_leu = jnp.asarray(dat["log_eu"], dtype=jnp.float64)
        init_lev = jnp.asarray(dat["log_ev"], dtype=jnp.float64)

    pcfg = PhaseDPolishConfig(
        n_macro=args.n_macro,
        n_chains=args.n_chains,
        n_equil=args.n_equil,
        n_keep=args.n_keep,
        n_snaps_woodbury=args.n_snaps,
        l_lf=args.l_lf,
        k5_stride=args.k5_stride,
        k4_stride=args.k4_stride,
        k2b_stride=args.k2b_stride,
        use_rb=(not args.no_rb),
        lam_over_n=lam_pac,
        c_damp_node=args.c_damp_node,
        max_rel_step=args.max_rel_step,
        min_is_ess_frac=args.min_is_ess,
        particle_block=min(8, args.n_chains),
        pred_stride=4,
        seed=args.seed,
    )
    stem = args.tag or f"attempt2_phaseD_{src_p.stem}"
    res = run_phase_d_dual_polish(
        ds, prior, d_blend, z_init, pcfg,
        init_bank_zeta=init_bank_zeta, init_omega=init_omega,
        init_log_eu=init_leu, init_log_ev=init_lev, label=stem,
    )
    npz_p = OUT_DIR / f"{stem}_outputs.npz"
    np.savez_compressed(npz_p, z_bar=res["z_best"], z_final=res["z_final"], z_init=z_init)
    meta = {k: v for k, v in res.items() if k not in ("z_final", "z_best")}
    meta["init_npz"] = str(src_p)
    meta["outputs_npz"] = str(npz_p.relative_to(ROOT))
    json_p = OUT_DIR / f"{stem}.json"
    json_p.write_text(json.dumps(meta, indent=2, default=_json_default), encoding="utf-8")
    print(f"  [SAVED] {json_p} (+ {npz_p.name})", flush=True)


def stage_certify(args) -> None:
    """Certify any saved z_bar with the exact locked Std SMCv3 configuration."""
    ds = load_movielens_1m(seed=args.seed)
    prior, th_map, d_blend, _, _ = fit_or_load_phase0_locked(ds, args.seed)
    lam_pac = lam_pac_bayes_frac(ds)

    src_p = Path(args.target_npz)
    if not src_p.is_absolute():
        src_p = ROOT / src_p
    dat = np.load(src_p)
    z_bar = np.asarray(dat[args.z_key], dtype=np.float64)
    init_bank = None
    if args.bank_audit and "bank_a" in dat:
        init_bank = OrdinalParams(
            a=jnp.asarray(dat["bank_a"], dtype=jnp.float64),
            b=jnp.asarray(dat["bank_b"], dtype=jnp.float64),
            U=jnp.asarray(dat["bank_U"], dtype=jnp.float64),
            V=jnp.asarray(dat["bank_V"], dtype=jnp.float64),
        )
    ref_pac = build_bias_reference(th_map, d_blend, prior, lam_over_n=lam_pac)
    stem = args.tag or f"cert_smcv3_{src_p.stem}"

    res = certify_movielens_smc(
        ds, prior, d_blend, z_bar,
        SMCv3Config(
            n_populations=args.smc_pops, n_particles=args.smc_particles, ess_target=args.smc_ess,
            k_rejuv=2, k_rejuv_lo=2, k_rejuv_mid=8, k_rejuv_hi=18, k_rejuv_top=22,
            tau_mid=0.45, tau_hi=0.60, tau_top=0.90,
            do_k4=True, do_k5=True, waste_free=False, run_sandwich=True,
            freeze_schedule_after_pop0=True,
            n_adapt_cold=20, n_equil_cold=60, n_keep_cold=120, cold_thin=2, pred_stride=8,
            l_lf=5, step_jitter=0.15, isir_mode="hybrid", isir_max_3d_cap=256,
            isir_n_cand=32, isir_k_chunk=8, lam_over_n=lam_pac,
            fast_f32_grad=True, particle_chunk=8, seed=args.seed,
        ),
        ref=ref_pac, init_bank_theta=init_bank, label=stem,
    )
    arr_keys = ("mu_hat", "mu_pops", "mu_z_weighted", "P_val", "P_test")
    npz_p = OUT_DIR / f"{stem}_arrays.npz"
    save_kw = dict(z_bar=z_bar, mu_hat=res["mu_hat"], P_val=res["P_val"], P_test=res["P_test"])
    if "mu_z_weighted" in res:
        save_kw["mu_z_weighted"] = res["mu_z_weighted"]
    np.savez_compressed(npz_p, **save_kw)
    meta = {k: v for k, v in res.items() if k not in arr_keys}
    meta["target_npz"] = str(src_p)
    meta["arrays_npz"] = str(npz_p.relative_to(ROOT))
    json_p = OUT_DIR / f"{stem}.json"
    json_p.write_text(json.dumps(meta, indent=2, default=_json_default), encoding="utf-8")
    print(f"  [SAVED] {json_p} (+ {npz_p.name})", flush=True)


def stage_polyak_mix(args) -> None:
    """Evaluate Polyak-averaged posterior tilt mixture Q_bar_tilt = (1/L) sum Q_{z_subblocks[l]} via exact SMCv3."""
    ds = load_movielens_1m(seed=args.seed)
    prior, th_map, d_blend, _, _ = fit_or_load_phase0_locked(ds, args.seed)
    lam_pac = lam_pac_bayes_frac(ds)

    src_p = Path(args.target_npz)
    if not src_p.is_absolute():
        src_p = ROOT / src_p
    dat = np.load(src_p)
    z_bar = np.asarray(dat["z_bar"], dtype=np.float64)
    z_sbs = np.asarray(dat["z_subblocks"], dtype=np.float64)
    z_list = [z_sbs[i] for i in range(z_sbs.shape[0])]
    ref_pac = build_bias_reference(th_map, d_blend, prior, lam_over_n=lam_pac)
    stem = args.tag or f"polyak_mix_smcv3_{src_p.stem}"

    scfg = SMCv3Config(
        n_populations=len(z_list), n_particles=args.smc_particles, ess_target=args.smc_ess,
        k_rejuv=2, k_rejuv_lo=2, k_rejuv_mid=8, k_rejuv_hi=18, k_rejuv_top=22,
        tau_mid=0.45, tau_hi=0.60, tau_top=0.90,
        do_k4=True, do_k5=True, waste_free=False, run_sandwich=True,
        freeze_schedule_after_pop0=True,
        n_adapt_cold=20, n_equil_cold=60, n_keep_cold=120, cold_thin=2, pred_stride=8,
        l_lf=5, step_jitter=0.15, isir_mode="hybrid", isir_max_3d_cap=256,
        isir_n_cand=32, isir_k_chunk=8, lam_over_n=lam_pac,
        fast_f32_grad=True, particle_chunk=8, seed=args.seed,
    )
    res = evaluate_polyak_tilt_mixture_smc(ds, prior, d_blend, z_bar, z_list, scfg, ref=ref_pac, label=stem)
    npz_p = OUT_DIR / f"{stem}_arrays.npz"
    np.savez_compressed(npz_p, z_bar=z_bar, mu_mix=res["mu_mix"], P_val=res["P_val"], P_test=res["P_test"])
    meta = {k: v for k, v in res.items() if k not in ("mu_mix", "P_val", "P_test")}
    meta["target_npz"] = str(src_p)
    meta["arrays_npz"] = str(npz_p.relative_to(ROOT))
    json_p = OUT_DIR / f"{stem}.json"
    json_p.write_text(json.dumps(meta, indent=2, default=_json_default), encoding="utf-8")
    print(f"  [SAVED] {json_p} (+ {npz_p.name})", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--stage", required=True, choices=["bench", "attempt1", "attempt2", "certify", "polyak_mix"])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--tag", type=str, default="")
    # Attempt 1
    p.add_argument("--n-particles", type=int, default=16)
    p.add_argument("--n-iters", type=int, default=10_000)
    p.add_argument("--s-it", type=int, default=1)
    p.add_argument("--l-lf", type=int, default=3)
    p.add_argument("--k5-stride", type=int, default=2)
    p.add_argument("--k4-stride", type=int, default=2)
    p.add_argument("--k2b-stride", type=int, default=4)
    p.add_argument("--no-rb", action="store_true")
    p.add_argument("--ramp-frac", type=float, default=0.08)
    p.add_argument("--adapt-frac", type=float, default=0.25)
    p.add_argument("--tail-frac", type=float, default=0.45)
    p.add_argument("--n-subblocks", type=int, default=6)
    p.add_argument("--gain-c", type=float, default=0.16)
    p.add_argument("--gain-beta", type=float, default=0.60)
    p.add_argument("--gain-b", type=float, default=1000.0)
    p.add_argument("--alpha-max", type=float, default=0.004)
    p.add_argument("--pred-stride", type=int, default=5)
    p.add_argument("--chunk-size", type=int, default=100)
    p.add_argument("--log-every", type=int, default=1000)
    p.add_argument("--resume-npz", type=str, default="")
    # Attempt 2 (Phase D)
    p.add_argument("--init-npz", type=str, default="")
    p.add_argument("--z-key", type=str, default="z_bar")
    p.add_argument("--n-macro", type=int, default=5)
    p.add_argument("--n-chains", type=int, default=32)
    p.add_argument("--n-equil", type=int, default=25)
    p.add_argument("--n-keep", type=int, default=96)
    p.add_argument("--n-snaps", type=int, default=256)
    p.add_argument("--c-damp-node", type=float, default=0.35)
    p.add_argument("--max-rel-step", type=float, default=0.35)
    p.add_argument("--min-is-ess", type=float, default=0.35)
    # Certify & Polyak mix
    p.add_argument("--target-npz", type=str, default="")
    p.add_argument("--smc-pops", type=int, default=6)
    p.add_argument("--smc-particles", type=int, default=16)
    p.add_argument("--smc-ess", type=float, default=0.80)
    p.add_argument("--bank-audit", action="store_true")
    args = p.parse_args()

    if args.stage == "bench":
        stage_bench(seed=args.seed)
    elif args.stage == "attempt1":
        stage_attempt1(args)
    elif args.stage == "attempt2":
        stage_attempt2(args)
    elif args.stage == "certify":
        stage_certify(args)
    elif args.stage == "polyak_mix":
        stage_polyak_mix(args)


if __name__ == "__main__":
    main()
