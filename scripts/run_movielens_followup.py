"""MovieLens-1M PrO-EFP Follow-Up Experiment Runner (Stage 0 Micro-Benchmark, Phase A, Phase B).

Usage:
  XLA_FLAGS="" .venv/bin/python scripts/run_movielens_followup.py --part microbench
  XLA_FLAGS="" .venv/bin/python scripts/run_movielens_followup.py --part run3_n1 --L-blk 3
  XLA_FLAGS="" .venv/bin/python scripts/run_movielens_followup.py --part run12_n8 --L-blk 3 --max-budget 1500
  XLA_FLAGS="" .venv/bin/python scripts/run_movielens_followup.py --part probe_qz_lam1 --L-blk 3
  XLA_FLAGS="" .venv/bin/python scripts/run_movielens_followup.py --part report_phaseA
"""

from __future__ import annotations

import os
os.environ.setdefault("XLA_FLAGS", "")

import argparse
import json
import math
from pathlib import Path
import time
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

from pro_efp.movielens import configure_jax_movielens

configure_jax_movielens()

import jax
import jax.numpy as jnp
import jax.random as jr

from pro_efp.movielens.bipartite_solvers import (
    BipartiteEFPConfig,
    PSMCMCBipartiteConfig,
    run_bipartite_efp,
    run_efp_hmc_only_timed,
    run_ps_mcmc_bipartite_pig_timed,
    run_ps_mcmc_joint_timed,
)
from pro_efp.movielens.certify import BipartiteFrozenQZConfig, run_bipartite_frozen_qz
from pro_efp.movielens.data import load_movielens_1m
from pro_efp.movielens.eval import evaluate_predictions, paired_bootstrap_diff
from pro_efp.movielens.kernels import (
    bipartite_block_hmc_step_pro_tilt,
    bipartite_block_hmc_step_ps_cond,
    hmc_step_pro_tilt,
    init_dual_avg,
    init_dual_avg_vec,
    update_dual_avg,
    update_dual_avg_vec,
)
from pro_efp.movielens.model import (
    OrdinalParams,
    PriorSpec,
    build_train_val_test_edges,
    latent_scores,
    ordinal_prob_from_scores,
    sample_prior,
)


SEED0_DIR = Path("results/movielens/seed0")
OUT_DIR = SEED0_DIR / "followup"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def _clean_ev(ev: dict) -> dict:
    return {k: v for k, v in ev.items() if k not in ("nll_vec", "rps_vec", "brier_vec")}


def _load_seed0_setup():
    ds = load_movielens_1m(seed=0)
    phase0 = json.loads((SEED0_DIR / "phase0_map.json").read_text())
    hp = phase0["selected_hyperparams"]
    prior10 = PriorSpec(rank=10, sigma_b=hp["sigma_b"], sigma_lat=hp["sigma_lat"], sigma0=hp["sigma0"])
    mm = np.load(SEED0_DIR / "map_and_metric.npz")
    sigma_map = OrdinalParams(
        a=jnp.asarray(mm["sig_a"], dtype=jnp.float64),
        b=jnp.asarray(mm["sig_b"], dtype=jnp.float64),
        U=jnp.asarray(mm["sig_U"], dtype=jnp.float64),
        V=jnp.asarray(mm["sig_V"], dtype=jnp.float64),
    )
    return ds, prior10, sigma_map


def _save_checkpointed_run(slug: str, res: Dict[str, Any], ds) -> None:
    """Save full per-checkpoint NLL + calibration JSONs and .npz arrays (P_val, P_test, z variants, bank)."""
    ckpt_meta: Dict[str, Any] = {}
    for B, rec in sorted(res["checkpoints"].items()):
        b_tag = f"{int(round(B))}s" if rec["mode"] == "wall" else f"{int(round(B))}"
        ev_v = evaluate_predictions(rec["P_val"], ds.val_y, ds.val_j, ds.polarizing_movie_mask, ds.consensus_movie_mask)
        ev_t = evaluate_predictions(rec["P_test"], ds.test_y, ds.test_j, ds.polarizing_movie_mask, ds.consensus_movie_mask)
        np.savez_compressed(
            OUT_DIR / f"{slug}_{b_tag}.npz",
            P_val=rec["P_val"],
            P_test=rec["P_test"],
            z_bar=rec["z_bar"],
            z_short_avg=rec["z_short_avg"],
            z_final=rec["z_final"],
        )
        ba, bb, bU, bV = rec["bank"]
        np.savez_compressed(OUT_DIR / f"{slug}_{b_tag}_bank.npz", a=ba, b=bb, U=bU, V=bV)

        c_entry = {
            k: v
            for k, v in rec.items()
            if k not in ("P_val", "P_test", "z_bar", "z_short_avg", "z_final", "bank")
        }
        c_entry["min_z_bar"] = float(np.min(rec["z_bar"]))
        c_entry["min_z_short"] = float(np.min(rec["z_short_avg"]))
        c_entry["min_z_final"] = float(np.min(rec["z_final"]))
        c_entry["val_eval"] = _clean_ev(ev_v)
        c_entry["test_eval"] = _clean_ev(ev_t)
        ckpt_meta[b_tag] = c_entry

    top = {
        k: v
        for k, v in res.items()
        if k not in ("checkpoints", "eps_u_frozen", "eps_v_frozen", "sigma_frozen")
    }
    if "eps_u_frozen" in res:
        eu, ev = res["eps_u_frozen"], res["eps_v_frozen"]
        top["eps_u_summary"] = {
            "p10": float(np.percentile(eu, 10)),
            "median": float(np.median(eu)),
            "p90": float(np.percentile(eu, 90)),
        }
        top["eps_v_summary"] = {
            "p10": float(np.percentile(ev, 10)),
            "median": float(np.median(ev)),
            "p90": float(np.percentile(ev, 90)),
        }
    top["checkpoints"] = ckpt_meta
    (OUT_DIR / f"{slug}.json").write_text(json.dumps(top, indent=2))
    print(f"[SAVED] {OUT_DIR / f'{slug}.json'} ({len(ckpt_meta)} checkpoints)", flush=True)


def run_microbench(ds, prior10: PriorSpec, sigma_map: OrdinalParams) -> None:
    """30-second GPU micro-benchmark comparing L_blk in {2, 3, 4} for Bipartite PrO & PS-PiG vs Global HMC."""
    tr, _, _ = build_train_val_test_edges(ds)
    z_ref = np.load(SEED0_DIR / "block_efp_N32_T20k_lam1.npz")["z_bar"]
    inv_z = jnp.asarray(1.0 / np.maximum(z_ref, 1e-4), dtype=jnp.float64)
    bank_d = np.load(SEED0_DIR / "block_efp_N32_T20k_lam1_bank.npz")
    th0 = OrdinalParams(
        a=jnp.asarray(bank_d["a"][0], dtype=jnp.float64),
        b=jnp.asarray(bank_d["b"][0], dtype=jnp.float64),
        U=jnp.asarray(bank_d["U"][0], dtype=jnp.float64),
        V=jnp.asarray(bank_d["V"][0], dtype=jnp.float64),
    )
    m0 = latent_scores(th0, tr)
    p0 = ordinal_prob_from_scores(m0, tr, sigma0=prior10.sigma0)
    # Realistic S_other for N=8 PS-MCMC-PiG (7 other particles)
    S_other = jnp.asarray(7.0 * np.maximum(z_ref, 1e-4), dtype=jnp.float64)
    coeff = 8.0

    def _norm_sq_disp(t1: OrdinalParams, t0: OrdinalParams) -> jnp.ndarray:
        da = jnp.mean(((t1.a - t0.a) / sigma_map.a) ** 2)
        db = jnp.mean(((t1.b - t0.b) / sigma_map.b) ** 2)
        dU = jnp.mean(((t1.U - t0.U) / sigma_map.U) ** 2)
        dV = jnp.mean(((t1.V - t0.V) / sigma_map.V) ** 2)
        return (da + db + 10.0 * dU + 10.0 * dV) / 22.0

    print("\n=== Stage 0 GPU Micro-Benchmark (1-particle sweep cost & standardized ESJD/sec at lam=n) ===", flush=True)
    results = {}

    # 1. Baseline Global HMC (L=4)
    @jax.jit
    def bench_global(th_in, key):
        da0 = init_dual_avg(0.103)

        def adapt_body(c, i):
            th, da = c
            eps = jnp.exp(da.log_eps)
            thn, _, _, _, _, _, ap = hmc_step_pro_tilt(th, inv_z, sigma_map, eps, tr, prior10, jr.fold_in(key, i), n_leapfrog=4)
            return (thn, update_dual_avg(da, ap, target_accept=0.65)), None

        (th_a, da_a), _ = jax.lax.scan(adapt_body, (th_in, da0), jnp.arange(150))
        eps_f = jnp.exp(da_a.log_eps_bar)
        return th_a, eps_f

    @jax.jit
    def eval_global(th_in, eps_f, key):
        def body(th, i):
            thn, _, _, _, _, _, ap = hmc_step_pro_tilt(th, inv_z, sigma_map, eps_f, tr, prior10, jr.fold_in(key, i), n_leapfrog=4)
            return thn, (_norm_sq_disp(thn, th), ap)

        th_f, (esjds, aps) = jax.lax.scan(body, th_in, jnp.arange(200))
        return th_f, jnp.mean(esjds), jnp.mean(aps)

    th_g, eps_g = bench_global(th0, jr.key(1))
    jax.block_until_ready(eps_g)
    # Warmup compile eval_global
    _, es0, ap0 = eval_global(th_g, eps_g, jr.key(2))
    jax.block_until_ready(ap0)
    t0 = time.perf_counter()
    _, es_g, ap_g = eval_global(th_g, eps_g, jr.key(3))
    jax.block_until_ready(ap_g)
    dt_g = time.perf_counter() - t0
    ms_g = 1000.0 * dt_g / 200.0
    esjd_s_g = float(es_g) / (dt_g / 200.0)
    print(f"  Global HMC (L=4)          | {ms_g:6.2f} ms/sw | eps={float(eps_g):.4f} | acc={float(ap_g):.3f} | ESJD/sw={float(es_g):.4f} | ESJD/s={esjd_s_g:7.2f}", flush=True)
    results["global_L4"] = {"ms_per_sweep": ms_g, "eps": float(eps_g), "acc": float(ap_g), "esjd_per_sweep": float(es_g), "esjd_per_sec": esjd_s_g}

    # 2. Bipartite Block-HMC (PrO tilt & PS-MCMC-PiG) for L_blk in {2, 3, 4}
    for kind in ("pro", "ps_cond"):
        for L_blk in (2, 3, 4):
            def _make_fns(knd, L):
                @jax.jit
                def adapt_fn(th_in, m_in, p_in, key):
                    dau0 = init_dual_avg_vec(0.50, (tr.I,))
                    dav0 = init_dual_avg_vec(0.50, (tr.J,))

                    def body(c, i):
                        th, mc, pc, dau, dav = c
                        eu, ev = jnp.exp(dau.log_eps), jnp.exp(dav.log_eps)
                        if knd == "pro":
                            thn, mn, pn, apu, apv = bipartite_block_hmc_step_pro_tilt(
                                th, mc, pc, inv_z, sigma_map, eu, ev, tr, prior10, jr.fold_in(key, i), n_leapfrog=L, jitter=0.15
                            )
                        else:
                            thn, mn, pn, apu, apv = bipartite_block_hmc_step_ps_cond(
                                th, mc, pc, S_other, coeff, sigma_map, eu, ev, tr, prior10, jr.fold_in(key, i), n_leapfrog=L, jitter=0.15
                            )
                        return (thn, mn, pn, update_dual_avg_vec(dau, apu, 0.65), update_dual_avg_vec(dav, apv, 0.65)), None

                    (th_a, m_a, p_a, dau_a, dav_a), _ = jax.lax.scan(body, (th_in, m_in, p_in, dau0, dav0), jnp.arange(150))
                    return th_a, m_a, p_a, jnp.exp(dau_a.log_eps_bar), jnp.exp(dav_a.log_eps_bar)

                @jax.jit
                def eval_fn(th_in, m_in, p_in, eu_f, ev_f, key):
                    def body(c, i):
                        th, mc, pc = c
                        if knd == "pro":
                            thn, mn, pn, apu, apv = bipartite_block_hmc_step_pro_tilt(
                                th, mc, pc, inv_z, sigma_map, eu_f, ev_f, tr, prior10, jr.fold_in(key, i), n_leapfrog=L, jitter=0.15
                            )
                        else:
                            thn, mn, pn, apu, apv = bipartite_block_hmc_step_ps_cond(
                                th, mc, pc, S_other, coeff, sigma_map, eu_f, ev_f, tr, prior10, jr.fold_in(key, i), n_leapfrog=L, jitter=0.15
                            )
                        return (thn, mn, pn), (_norm_sq_disp(thn, th), jnp.mean(apu), jnp.mean(apv))

                    (th_f, _, _), (esjds, apus, apvs) = jax.lax.scan(body, (th_in, m_in, p_in), jnp.arange(200))
                    return th_f, jnp.mean(esjds), jnp.mean(apus), jnp.mean(apvs)

                return adapt_fn, eval_fn

            ad_fn, ev_fn = _make_fns(kind, L_blk)
            th_a, m_a, p_a, eu_f, ev_f = ad_fn(th0, m0, p0, jr.key(10 + L_blk))
            jax.block_until_ready(ev_f)
            _, _, _, _ = ev_fn(th_a, m_a, p_a, eu_f, ev_f, jr.key(20 + L_blk))
            jax.block_until_ready(eu_f)
            t0 = time.perf_counter()
            _, es, apu, apv = ev_fn(th_a, m_a, p_a, eu_f, ev_f, jr.key(30 + L_blk))
            jax.block_until_ready(apv)
            dt = time.perf_counter() - t0
            ms = 1000.0 * dt / 200.0
            esjd_s = float(es) / (dt / 200.0)
            tag = f"bipartite_{kind}_L{L_blk}"
            print(
                f"  {tag:25s} | {ms:6.2f} ms/sw | eps_u={float(jnp.median(eu_f)):.3f} eps_v={float(jnp.median(ev_f)):.3f} | "
                f"acc={float(apu):.3f}/{float(apv):.3f} | ESJD/sw={float(es):.4f} | ESJD/s={esjd_s:7.2f} ({esjd_s/esjd_s_g:5.1f}x vs Global)",
                flush=True,
            )
            results[tag] = {
                "ms_per_sweep": ms,
                "eps_u_med": float(jnp.median(eu_f)),
                "eps_v_med": float(jnp.median(ev_f)),
                "acc_u": float(apu),
                "acc_v": float(apv),
                "esjd_per_sweep": float(es),
                "esjd_per_sec": esjd_s,
                "speedup_vs_global": esjd_s / esjd_s_g,
            }

    (OUT_DIR / "microbench_L_blk.json").write_text(json.dumps(results, indent=2))
    print(f"[SAVED] {OUT_DIR / 'microbench_L_blk.json'}", flush=True)


def run_part_n1(ds, prior10: PriorSpec, sigma_map: OrdinalParams, L_blk: int) -> None:
    slug = f"bipartite_efp_N1_T200k_L{L_blk}_lam1"
    if (OUT_DIR / f"{slug}.json").exists():
        print(f"[SKIP] {slug} already complete.", flush=True)
        return
    print(f"\n=== Run 3: {slug} (N=1, T=200,000, checkpoints 20k/50k/100k/200k) ===", flush=True)
    cfg = BipartiteEFPConfig(
        n_particles=1,
        lam_over_n=1.0,
        hmc_leapfrog=L_blk,
        jitter=0.15,
        use_welford=True,
        chunk_size=200,
        pred_stride=20,
        ramp_steps=2_000,
        metric_steps=5_000,
        adapt_steps=9_000,
        seed=0,
    )
    res = run_bipartite_efp(
        ds, prior10, sigma_map, cfg,
        checkpoints=(20_000, 50_000, 100_000, 200_000),
        mode="steps",
        label=slug,
    )
    _save_checkpointed_run(slug, res, ds)


def run_part_n8(ds, prior10: PriorSpec, sigma_map: OrdinalParams, L_blk: int, max_budget: float) -> None:
    budgets = [b for b in (375.0, 500.0, 1125.0, 1500.0, 4500.0) if b <= max_budget + 1e-6]
    b_sfx = f"{int(round(max_budget))}s"

    # 1. Bipartite-EFP (N=8)
    slug = f"bipartite_efp_N8_L{L_blk}_lam1_{b_sfx}"
    if not (OUT_DIR / f"{slug}.json").exists():
        print(f"\n=== Run 2: {slug} (budgets={budgets}) ===", flush=True)
        cfg = BipartiteEFPConfig(
            n_particles=8, lam_over_n=1.0, hmc_leapfrog=L_blk, jitter=0.15,
            use_welford=True, chunk_size=50, pred_stride=5,
            t_ramp_sec=40.0, t_metric_sec=130.0, t_adapt_sec=220.0, seed=0,
        )
        res = run_bipartite_efp(ds, prior10, sigma_map, cfg, checkpoints=budgets, mode="wall", label=slug)
        _save_checkpointed_run(slug, res, ds)
    else:
        print(f"[SKIP] {slug} already complete.", flush=True)

    # 2. PS-MCMC-Joint (N=8) — canonical McLatchie et al. (2026) baseline
    slug = f"ps_mcmc_joint_N8_lam1_{b_sfx}"
    if not (OUT_DIR / f"{slug}.json").exists():
        print(f"\n=== Run 1 (N=8): {slug} (budgets={budgets}) ===", flush=True)
        res = run_ps_mcmc_joint_timed(
            ds, prior10, sigma_map, n_particles=8, budgets_sec=budgets,
            lam_over_n=1.0, hmc_leapfrog=4, t_adapt_sec=220.0, chunk_size=50, pred_stride=5, seed=0, label=slug,
        )
        _save_checkpointed_run(slug, res, ds)
    else:
        print(f"[SKIP] {slug} already complete.", flush=True)

    # 3. EFP-HMC-Only (N=8) — equal-budget baseline for Run 2
    slug = f"efp_hmc_only_N8_lam1_{b_sfx}"
    if not (OUT_DIR / f"{slug}.json").exists():
        print(f"\n=== Run 1 (N=8): {slug} (budgets={budgets}) ===", flush=True)
        res = run_efp_hmc_only_timed(
            ds, prior10, sigma_map, n_particles=8, budgets_sec=budgets,
            lam_over_n=1.0, hmc_leapfrog=4, t_ramp_sec=40.0, t_adapt_sec=220.0, chunk_size=50, pred_stride=5, seed=0, label=slug,
        )
        _save_checkpointed_run(slug, res, ds)
    else:
        print(f"[SKIP] {slug} already complete.", flush=True)

    # 4. PS-MCMC-Bipartite-PiG (N=8) — exact 1-to-1 matched-kernel control
    slug = f"ps_mcmc_bipartite_pig_N8_L{L_blk}_lam1_{b_sfx}"
    if not (OUT_DIR / f"{slug}.json").exists():
        print(f"\n=== Control (N=8): {slug} (budgets={budgets}) ===", flush=True)
        cfg_ps = PSMCMCBipartiteConfig(
            n_particles=8, lam_over_n=1.0, hmc_leapfrog=L_blk, jitter=0.15,
            use_welford=True, chunk_size=25, pred_stride=5,
            t_burn_pre_metric_sec=40.0, t_metric_sec=130.0, t_adapt_sec=220.0, seed=0,
        )
        res = run_ps_mcmc_bipartite_pig_timed(
            ds, prior10, sigma_map, cfg_ps, budgets_sec=budgets, label=slug,
        )
        _save_checkpointed_run(slug, res, ds)
    else:
        print(f"[SKIP] {slug} already complete.", flush=True)


def run_probe_qz_lam1(ds, prior10: PriorSpec, sigma_map: OrdinalParams, L_blk: int, budget_tag: str = "1500s") -> None:
    """Quick two-start frozen-Qz mixing probe at lam=n using the new 11D Bipartite-Block-HMC kernel."""
    targets = [
        (f"bipartite_efp_N8_L{L_blk}_lam1_{budget_tag}", budget_tag, ("z_short_avg", "z_final")),
        (f"ps_mcmc_bipartite_pig_N8_L{L_blk}_lam1_{budget_tag}", budget_tag, ("z_short_avg",)),
    ]
    for slug, btag, zkeys in targets:
        npz_p = OUT_DIR / f"{slug}_{btag}.npz"
        bank_p = OUT_DIR / f"{slug}_{btag}_bank.npz"
        if not npz_p.exists():
            print(f"[MISSING] {npz_p}; skipping probe.", flush=True)
            continue
        d = np.load(npz_p)
        bd = np.load(bank_p)
        cloud_draws = [(bd["a"][i], bd["b"][i], bd["U"][i], bd["V"][i]) for i in range(bd["a"].shape[0])]
        for zk in zkeys:
            z_vec = d[zk]
            for init_kind in ("prior", "cloud"):
                out_tag = f"probe_qz_bipartite_{slug}_{zk}_{init_kind}"
                out_json = OUT_DIR / f"{out_tag}.json"
                if out_json.exists():
                    print(f"[SKIP] {out_tag} already complete.", flush=True)
                    continue
                print(f"\n=== Frozen-Qz Probe (lam=n): {out_tag} ===", flush=True)
                cfg = BipartiteFrozenQZConfig(
                    n_chains=16, n_warmup=1_000, n_keep=500, lam_over_n=1.0,
                    hmc_leapfrog=L_blk, jitter=0.15, use_welford=True, chunk_size=100, seed=0,
                )
                res = run_bipartite_frozen_qz(
                    ds, prior10, sigma_map, z_vec, config=cfg,
                    init_draws=None if init_kind == "prior" else cloud_draws,
                    init_tag=init_kind,
                    label=out_tag,
                )
                ev_v = evaluate_predictions(res["P_val"], ds.val_y, ds.val_j, ds.polarizing_movie_mask, ds.consensus_movie_mask)
                ev_t = evaluate_predictions(res["P_test"], ds.test_y, ds.test_j, ds.polarizing_movie_mask, ds.consensus_movie_mask)
                np.savez_compressed(OUT_DIR / f"{out_tag}.npz", P_val=res["P_val"], P_test=res["P_test"])
                meta = {k: v for k, v in res.items() if k not in ("P_val", "P_test")}
                meta["val_eval"] = _clean_ev(ev_v)
                meta["test_eval"] = _clean_ev(ev_t)
                out_json.write_text(json.dumps(meta, indent=2))


def report_phaseA(ds, L_blk: int, budget_tag: str = "1500s") -> None:
    """Compute paired-bootstrap deltas and full NLL + calibration summary across all Phase A runs."""
    # Reference baselines from Seed 0
    refs = {
        "Bayes-10": np.load(SEED0_DIR / "bayes10_probs.npz")["P_test"],
        "Bayes-20": np.load(SEED0_DIR / "bayes20_probs.npz")["P_test"],
        "Bayes-10-Flex": np.load(SEED0_DIR / "bayes10_flex_probs.npz")["P_test"],
        "Block-EFP N=32 (20k)": np.load(SEED0_DIR / "block_efp_N32_T20k_lam1.npz")["P_test"],
    }
    ref_nll_vecs = {
        k: -np.log(np.maximum(P[np.arange(ds.n_test), ds.test_y - 1], 1e-300)) for k, P in refs.items()
    }

    def _row_str(name: str, ev: dict, P_test: np.ndarray, ref_key: str, ref_vec: np.ndarray) -> str:
        nv = -np.log(np.maximum(P_test[np.arange(ds.n_test), ds.test_y - 1], 1e-300))
        bd = paired_bootstrap_diff(nv, ref_vec, n_resamples=1_000, seed=12345)
        pa = ev["pit_all"]
        pp = ev["pit_polarizing"]
        pc = ev["pit_consensus"]
        return (
            f"| {name} | {ev['nll']:.5f} | {bd['diff']:+.5f} ({bd['se']:.5f}, {bd['z_score']:+.1f}σ) | "
            f"{ev['rps']:.5f} | {ev['brier']:.5f} | {pa['ece_rpit']:.5f} | {ev['ece_ge4']:.5f} | "
            f"{pp['cov80']:.3f} / {pc['cov80']:.3f} | "
            f"{ev['tail_pmax']['top20']['surprise_ratio']:.3f} / {ev['tail_ge4']['top20']['surprise_ratio']:.3f} | "
            f"{ev['n_gt_5_nats']} / {ev['n_gt_8_nats']} |"
        )

    lines: List[str] = ["# Phase A Follow-Up Summary (NLL + Full Calibration & Tail Safety)\n"]

    # Table 1: N=1 200k showcase vs Bayes-10 / Bayes-20 / Bayes-10-Flex
    n1_slug = f"bipartite_efp_N1_T200k_L{L_blk}_lam1"
    if (OUT_DIR / f"{n1_slug}.json").exists():
        lines.append("## Run 3: Single-Particle Bipartite-EFP (N=1, T=200k) vs Bayes Baselines\n")
        lines.append("| Method | Test NLL | Δ vs Bayes-20 (SE, z) | RPS | Brier | ECE_rPIT | ECE_ge4 | Cov80 Pol/Con | Top-20% SR (pmax/y≥4) | >5 / >8 nats |")
        lines.append("| --- | ---: | :---: | ---: | ---: | ---: | ---: | :---: | :---: | :---: |")
        for rk in ("Bayes-10", "Bayes-20", "Bayes-10-Flex"):
            ev_r = evaluate_predictions(refs[rk], ds.test_y, ds.test_j, ds.polarizing_movie_mask, ds.consensus_movie_mask)
            lines.append(_row_str(rk, ev_r, refs[rk], "Bayes-20", ref_nll_vecs["Bayes-20"]))
        meta_n1 = json.loads((OUT_DIR / f"{n1_slug}.json").read_text())
        for ck in ("20000", "50000", "100000", "200000"):
            if ck in meta_n1["checkpoints"]:
                P_t = np.load(OUT_DIR / f"{n1_slug}_{ck}.npz")["P_test"]
                c = meta_n1["checkpoints"][ck]
                lines.append(_row_str(f"Bipartite-EFP N=1 T={int(ck)//1000}k ({c['wall_end']:.0f}s)", c["test_eval"], P_t, "Bayes-20", ref_nll_vecs["Bayes-20"]))
        lines.append("")

    # Table 2: Equal-budget N=8 shootout
    n8_slugs = [
        ("EFP-HMC-Only N=8", f"efp_hmc_only_N8_lam1_{budget_tag}"),
        ("PS-MCMC-Joint N=8", f"ps_mcmc_joint_N8_lam1_{budget_tag}"),
        ("Bipartite-EFP N=8", f"bipartite_efp_N8_L{L_blk}_lam1_{budget_tag}"),
        ("PS-MCMC-Bipartite-PiG N=8", f"ps_mcmc_bipartite_pig_N8_L{L_blk}_lam1_{budget_tag}"),
    ]
    lines.append("## Runs 1 & 2 + Matched-Kernel Control: Equal-Budget N=8 Shootout (λ=n)\n")
    for btag in ("375s", "500s", "1125s", "1500s"):
        psj_p = OUT_DIR / f"ps_mcmc_joint_N8_lam1_{budget_tag}_{btag}.npz"
        if not psj_p.exists():
            continue
        P_psj = np.load(psj_p)["P_test"]
        nv_psj = -np.log(np.maximum(P_psj[np.arange(ds.n_test), ds.test_y - 1], 1e-300))
        lines.append(f"### Budget = {btag} (last-third window)\n")
        lines.append("| Method (steps) | Test NLL | Δ vs PS-MCMC-Joint (SE, z) | RPS | Brier | ECE_rPIT | ECE_ge4 | Cov80 Pol/Con | Top-20% SR (pmax/y≥4) | >5 / >8 nats |")
        lines.append("| --- | ---: | :---: | ---: | ---: | ---: | ---: | :---: | :---: | :---: |")
        for label_m, sl in n8_slugs:
            jp = OUT_DIR / f"{sl}.json"
            npzp = OUT_DIR / f"{sl}_{btag}.npz"
            if jp.exists() and npzp.exists():
                cm = json.loads(jp.read_text())["checkpoints"][btag]
                P_t = np.load(npzp)["P_test"]
                lines.append(_row_str(f"{label_m} ({cm['step_end']:,} it)", cm["test_eval"], P_t, "PS-MCMC-Joint", nv_psj))
        lines.append("")

    # Table 3: Frozen-Qz probe at lam=n
    probe_files = sorted(OUT_DIR.glob("probe_qz_bipartite_*.json"))
    if probe_files:
        lines.append("## Frozen-Qz Two-Start Probe at λ=n (11D Bipartite Block-HMC, K=16)\n")
        lines.append("| Probe | Init | log_q (mean±sd) | Rhat_lq | maxRhat32 | G_plug (JK SE) | G_split | G_quad | Test NLL | RPS | ECE_rPIT | Cov80 Pol/Con | >5 / >8 nats | Wall (s) |")
        lines.append("| --- | :---: | :---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: | ---: |")
        for pf in probe_files:
            m = json.loads(pf.read_text())
            ev = m["test_eval"]
            lines.append(
                f"| {pf.stem.replace('probe_qz_bipartite_', '')} | {m['init_source']} | "
                f"{m['mean_log_q_prod']:.1f}±{m['between_chain_sd_log_q']:.1f} | {m['rhat_logq']:.4f} | {m['max_rhat_probe32']:.4f} | "
                f"{m['gap_plug']:.3e} ({m['gap_jk_se']:.2e}) | {m['gap_split']:.3e} | {m['gap_quad']:.3e} | "
                f"{ev['nll']:.5f} | {ev['rps']:.5f} | {ev['pit_all']['ece_rpit']:.5f} | "
                f"{ev['pit_polarizing']['cov80']:.3f} / {ev['pit_consensus']['cov80']:.3f} | "
                f"{ev['n_gt_5_nats']} / {ev['n_gt_8_nats']} | {m['wall_seconds']:.1f} |"
            )
        lines.append("")

    out_md = "\n".join(lines)
    (OUT_DIR / "phaseA_summary.md").write_text(out_md)
    print("\n" + out_md, flush=True)


def run_part_n32(ds, prior10: PriorSpec, sigma_map: OrdinalParams, max_budget: float = 4500.0) -> None:
    """Run 1 (N=32): Equal-budget EFP-HMC-Only vs PS-MCMC-Joint up to 4,500s."""
    budgets = [b for b in (375.0, 500.0, 1125.0, 1500.0, 4500.0) if b <= max_budget + 1e-6]
    b_sfx = f"{int(round(max_budget))}s"

    slug_efp = f"efp_hmc_only_N32_lam1_{b_sfx}"
    if not (OUT_DIR / f"{slug_efp}.json").exists():
        print(f"\n=== Run 1 (N=32): {slug_efp} (budgets={budgets}) ===", flush=True)
        res = run_efp_hmc_only_timed(
            ds, prior10, sigma_map, n_particles=32, budgets_sec=budgets,
            lam_over_n=1.0, hmc_leapfrog=4, t_ramp_sec=40.0, t_adapt_sec=220.0,
            chunk_size=25, pred_stride=5, seed=0, label=slug_efp,
        )
        _save_checkpointed_run(slug_efp, res, ds)
    else:
        print(f"[SKIP] {slug_efp} already complete.", flush=True)

    slug_psj = f"ps_mcmc_joint_N32_lam1_{b_sfx}"
    if not (OUT_DIR / f"{slug_psj}.json").exists():
        print(f"\n=== Run 1 (N=32): {slug_psj} (budgets={budgets}) ===", flush=True)
        res = run_ps_mcmc_joint_timed(
            ds, prior10, sigma_map, n_particles=32, budgets_sec=budgets,
            lam_over_n=1.0, hmc_leapfrog=4, particle_block=4, t_adapt_sec=220.0,
            chunk_size=25, pred_stride=5, seed=0, label=slug_psj,
        )
        _save_checkpointed_run(slug_psj, res, ds)
    else:
        print(f"[SKIP] {slug_psj} already complete.", flush=True)


def _run_cert_suite_at_lambda(
    ds,
    prior10: PriorSpec,
    sigma_map: OrdinalParams,
    lam_over_n: float,
    L_blk: int,
    budget_sec: float = 1500.0,
    n_chains: int = 32,
    n_warmup: int = 1500,
    n_keep: int = 500,
) -> Dict[str, Any]:
    """Run 4 at a given lam_over_n (0.5 or 0.25): N=8 equal-time solvers + two-start K=32 certification."""
    ltag = f"lam{lam_over_n:g}".replace(".", "p")
    b_sfx = f"{int(round(budget_sec))}s"
    budgets = [500.0, float(budget_sec)] if budget_sec > 500.0 else [float(budget_sec)]

    # 1. Bipartite-EFP (N=8)
    slug_bip = f"bipartite_efp_N8_L{L_blk}_{ltag}_{b_sfx}"
    if not (OUT_DIR / f"{slug_bip}.json").exists():
        print(f"\n=== Run 4 ({ltag}): {slug_bip} (budgets={budgets}) ===", flush=True)
        cfg = BipartiteEFPConfig(
            n_particles=8, lam_over_n=lam_over_n, hmc_leapfrog=L_blk, jitter=0.15,
            use_welford=True, chunk_size=50, pred_stride=5,
            t_ramp_sec=40.0, t_metric_sec=130.0, t_adapt_sec=220.0, seed=0,
        )
        res = run_bipartite_efp(ds, prior10, sigma_map, cfg, checkpoints=budgets, mode="wall", label=slug_bip)
        _save_checkpointed_run(slug_bip, res, ds)
    else:
        print(f"[SKIP] {slug_bip} already complete.", flush=True)

    # 2. PS-MCMC-Joint (N=8) — canonical McLatchie et al. (2026) baseline
    slug_psj = f"ps_mcmc_joint_N8_{ltag}_{b_sfx}"
    if not (OUT_DIR / f"{slug_psj}.json").exists():
        print(f"\n=== Run 4 ({ltag}): {slug_psj} (budgets={budgets}) ===", flush=True)
        res = run_ps_mcmc_joint_timed(
            ds, prior10, sigma_map, n_particles=8, budgets_sec=budgets,
            lam_over_n=lam_over_n, hmc_leapfrog=4, t_adapt_sec=220.0,
            chunk_size=50, pred_stride=5, seed=0, label=slug_psj,
        )
        _save_checkpointed_run(slug_psj, res, ds)
    else:
        print(f"[SKIP] {slug_psj} already complete.", flush=True)

    # 3. PS-MCMC-Bipartite-PiG (N=8) — matched-kernel block-Gibbs control
    slug_pig = f"ps_mcmc_bipartite_pig_N8_L{L_blk}_{ltag}_{b_sfx}"
    if not (OUT_DIR / f"{slug_pig}.json").exists():
        print(f"\n=== Run 4 ({ltag}): {slug_pig} (budgets={budgets}) ===", flush=True)
        cfg_ps = PSMCMCBipartiteConfig(
            n_particles=8, lam_over_n=lam_over_n, hmc_leapfrog=L_blk, jitter=0.15,
            use_welford=True, chunk_size=25, pred_stride=5,
            t_burn_pre_metric_sec=40.0, t_metric_sec=130.0, t_adapt_sec=220.0, seed=0,
        )
        res = run_ps_mcmc_bipartite_pig_timed(
            ds, prior10, sigma_map, cfg_ps, budgets_sec=budgets, label=slug_pig,
        )
        _save_checkpointed_run(slug_pig, res, ds)
    else:
        print(f"[SKIP] {slug_pig} already complete.", flush=True)

    # 4. Two-start frozen-Qz certification (K=32, prior starts & cloud starts)
    cert_plan = [
        (slug_bip, ("z_bar", "z_short_avg", "z_final")),
        (slug_psj, ("z_bar", "z_short_avg")),
        (slug_pig, ("z_bar", "z_short_avg")),
    ]
    cert_results: Dict[str, Dict[str, Any]] = {}
    for slug, zkeys in cert_plan:
        d = np.load(OUT_DIR / f"{slug}_{b_sfx}.npz")
        bd = np.load(OUT_DIR / f"{slug}_{b_sfx}_bank.npz")
        cloud_draws = [(bd["a"][i], bd["b"][i], bd["U"][i], bd["V"][i]) for i in range(bd["a"].shape[0])]
        for zk in zkeys:
            z_vec = d[zk]
            for init_kind in ("prior", "cloud"):
                out_tag = f"cert_{ltag}_K{n_chains}_{slug}_{zk}_{init_kind}"
                out_json = OUT_DIR / f"{out_tag}.json"
                if out_json.exists():
                    print(f"[SKIP] {out_tag} already complete.", flush=True)
                    cert_results[out_tag] = json.loads(out_json.read_text())
                    continue
                print(f"\n=== Run 4 Cert ({ltag}): {out_tag} ===", flush=True)
                cfg_c = BipartiteFrozenQZConfig(
                    n_chains=n_chains, n_warmup=n_warmup, n_keep=n_keep,
                    lam_over_n=lam_over_n, hmc_leapfrog=L_blk, jitter=0.15,
                    use_welford=True, chunk_size=100, seed=0,
                )
                res = run_bipartite_frozen_qz(
                    ds, prior10, sigma_map, z_vec, config=cfg_c,
                    init_draws=None if init_kind == "prior" else cloud_draws,
                    init_tag=init_kind,
                    label=out_tag,
                )
                ev_v = evaluate_predictions(res["P_val"], ds.val_y, ds.val_j, ds.polarizing_movie_mask, ds.consensus_movie_mask)
                ev_t = evaluate_predictions(res["P_test"], ds.test_y, ds.test_j, ds.polarizing_movie_mask, ds.consensus_movie_mask)
                np.savez_compressed(OUT_DIR / f"{out_tag}.npz", P_val=res["P_val"], P_test=res["P_test"])
                meta = {k: v for k, v in res.items() if k not in ("P_val", "P_test")}
                meta["val_eval"] = _clean_ev(ev_v)
                meta["test_eval"] = _clean_ev(ev_t)
                out_json.write_text(json.dumps(meta, indent=2))
                cert_results[out_tag] = meta

    # Evaluate strict certification gate on Bipartite-EFP (prior & cloud agree AND Rhat_lq < 1.05)
    passed_any = False
    gate_summary: Dict[str, Any] = {"lam_over_n": lam_over_n, "checks": {}}
    for zk in ("z_bar", "z_short_avg", "z_final"):
        mp = cert_results[f"cert_{ltag}_K{n_chains}_{slug_bip}_{zk}_prior"]
        mc = cert_results[f"cert_{ltag}_K{n_chains}_{slug_bip}_{zk}_cloud"]
        rhat_ok = (mp["rhat_logq"] < 1.05) and (mc["rhat_logq"] < 1.05)
        nll_diff = abs(mp["test_nll"] - mc["test_nll"])
        gap_diff = abs(mp["gap_split"] - mc["gap_split"])
        lq_diff = abs(mp["mean_log_q_prod"] - mc["mean_log_q_prod"])
        lq_se = math.sqrt(mp["between_chain_sd_log_q"] ** 2 + mc["between_chain_sd_log_q"] ** 2)
        agree_ok = (nll_diff < 0.002) and (gap_diff < max(1.5e-3, 0.25 * max(abs(mp["gap_split"]), abs(mc["gap_split"]))))
        ok = bool(rhat_ok and agree_ok)
        if ok:
            passed_any = True
        gate_summary["checks"][zk] = {
            "passed": ok,
            "rhat_prior": mp["rhat_logq"],
            "rhat_cloud": mc["rhat_logq"],
            "gap_split_prior": mp["gap_split"],
            "gap_split_cloud": mc["gap_split"],
            "nll_prior": mp["test_nll"],
            "nll_cloud": mc["test_nll"],
            "lq_diff": lq_diff,
            "lq_combined_sd": lq_se,
        }
        print(
            f"[Run 4 Gate {ltag} {zk}] passed={ok} | Rhat={mp['rhat_logq']:.4f}/{mc['rhat_logq']:.4f} | "
            f"G_split={mp['gap_split']:.3e}/{mc['gap_split']:.3e} | NLL={mp['test_nll']:.5f}/{mc['test_nll']:.5f} | "
            f"d_logq={lq_diff:.1f} (sd={lq_se:.1f})",
            flush=True,
        )
    gate_summary["passed_any"] = passed_any
    (OUT_DIR / f"run4_gate_{ltag}.json").write_text(json.dumps(gate_summary, indent=2))
    return gate_summary


def run_part_cert(ds, prior10: PriorSpec, sigma_map: OrdinalParams, L_blk: int, budget_sec: float = 1500.0) -> None:
    """Run 4: Attempt certified gap at lam=0.5n; if gate fails, run lam=0.25n once and stop."""
    g05 = _run_cert_suite_at_lambda(
        ds, prior10, sigma_map, lam_over_n=0.5, L_blk=L_blk, budget_sec=budget_sec, n_chains=32, n_warmup=1500, n_keep=500
    )
    if not g05["passed_any"]:
        print("\n[Run 4] lam=0.5n did NOT pass strict two-start + Rhat<1.05 gate -> running lam=0.25n fallback ONCE!", flush=True)
        _run_cert_suite_at_lambda(
            ds, prior10, sigma_map, lam_over_n=0.25, L_blk=L_blk, budget_sec=budget_sec, n_chains=32, n_warmup=1500, n_keep=500
        )
    else:
        print("\n[Run 4] lam=0.5n PASSED strict two-start + Rhat<1.05 certification gate! Skipping lam=0.25n fallback.", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--part",
        choices=["microbench", "run3_n1", "run12_n8", "run1_n32", "run4_cert", "probe_qz_lam1", "report_phaseA", "phaseA_all"],
        required=True,
    )
    parser.add_argument("--L-blk", type=int, default=3)
    parser.add_argument("--max-budget", type=float, default=1500.0)
    args = parser.parse_args()

    ds, prior10, sigma_map = _load_seed0_setup()
    if args.part == "microbench":
        run_microbench(ds, prior10, sigma_map)
    elif args.part == "run3_n1":
        run_part_n1(ds, prior10, sigma_map, args.L_blk)
    elif args.part == "run12_n8":
        run_part_n8(ds, prior10, sigma_map, args.L_blk, args.max_budget)
    elif args.part == "run1_n32":
        run_part_n32(ds, prior10, sigma_map, args.max_budget)
    elif args.part == "run4_cert":
        run_part_cert(ds, prior10, sigma_map, args.L_blk, budget_sec=args.max_budget)
    elif args.part == "probe_qz_lam1":
        run_probe_qz_lam1(ds, prior10, sigma_map, args.L_blk, f"{int(round(args.max_budget))}s")
    elif args.part == "report_phaseA":
        report_phaseA(ds, args.L_blk, f"{int(round(args.max_budget))}s")
    elif args.part == "phaseA_all":
        run_part_n1(ds, prior10, sigma_map, args.L_blk)
        run_part_n8(ds, prior10, sigma_map, args.L_blk, args.max_budget)
        run_probe_qz_lam1(ds, prior10, sigma_map, args.L_blk, f"{int(round(args.max_budget))}s")
        report_phaseA(ds, args.L_blk, f"{int(round(args.max_budget))}s")


if __name__ == "__main__":
    main()
