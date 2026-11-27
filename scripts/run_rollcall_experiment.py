#!/usr/bin/env python3
"""Run the PrO ideal points from roll-call votes experiment (106th Senate smoke test or 106th House)."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path
import time
from typing import Any, Dict, List

import pro_efp.config  # noqa: F401
import numpy as np

from pro_efp.rollcall.baselines import (
    evaluate_dw_nominate,
    run_or_load_pscl_ideal,
    select_distinct_ideal1d_draws,
)
from pro_efp.rollcall.data import load_rollcall_dataset, write_train_matrix_csv
from pro_efp.rollcall.eval import (
    compute_test_metrics,
    paired_bootstrap_nll_diff,
    plot_reliability_curves,
    write_results_table,
)
from pro_efp.rollcall.solvers import (
    Alg1Config,
    FreshChainConfig,
    MFLDConfig,
    run_algorithm1,
    run_fresh_chains_eval,
    run_mfld,
)


def _save_npz(path: Path, data: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez(tmp, **data)
    tmp.replace(path)


def _json_default(obj: Any) -> Any:
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return str(obj)


def run_experiment(
    chamber: str,
    bpv: float = 0.04,
    lam_mode: str = "n",
    lam_scale_custom: float | None = None,
    seed: int = 0,
    n_iters: int = 20_000,
    adapt_iters: int = 2_000,
    fresh_warmup: int = 500,
    fresh_keep: int = 2_000,
    ideal_maxiter: int = 100_000,
    ideal_burnin: int = 20_000,
    ideal_thin: int = 100,
    out_root: Path = Path("/home/dev/pro_efp/results/rollcall"),
    fig_root: Path = Path("/home/dev/pro_efp/figures/rollcall"),
    force_solvers: bool = False,
    force_baselines: bool = False,
) -> Dict[str, Any]:
    t_total0 = time.perf_counter()
    ch_slug = chamber.strip().lower()
    bpv_tag = "bpv0p04" if abs(bpv - 0.04) < 1e-12 else f"bpv{str(bpv).replace('.', 'p')}"

    # 1. Data and 80/20 split
    ds = load_rollcall_dataset(chamber=chamber, seed=seed)
    n_train = float(ds.n_train)
    d_params = float(ds.I + 2 * ds.J)
    if lam_mode == "n":
        lam_scale = 1.0
        lam_tag = ""
        lam_label = f"lambda=n ({ds.n_train})"
    elif lam_mode == "sqrt_n":
        lam_scale = 1.0 / math.sqrt(n_train)
        lam_tag = "_lam_sqrtn"
        lam_label = f"lambda=sqrt(n) ({math.sqrt(n_train):.1f})"
    elif lam_mode == "sqrt_nd":
        lam_scale = math.sqrt(d_params / n_train)
        lam_tag = "_lam_sqrtnd"
        lam_label = f"lambda=sqrt(n*d) ({math.sqrt(n_train * d_params):.1f})"
    elif lam_mode == "custom":
        if lam_scale_custom is None or lam_scale_custom <= 0:
            raise ValueError("--lam-scale must be positive when --lam-mode=custom")
        lam_scale = float(lam_scale_custom)
        lam_tag = f"_lam_{str(lam_scale).replace('.', 'p')}"
        lam_label = f"lambda={lam_scale:g}*n ({lam_scale * n_train:.1f})"
    else:
        raise ValueError(f"Unknown lam_mode={lam_mode!r}")

    base_dir = out_root / f"{ch_slug}_{bpv_tag}"
    run_dir = out_root / f"{ch_slug}_{bpv_tag}{lam_tag}"
    base_dir.mkdir(parents=True, exist_ok=True)
    run_dir.mkdir(parents=True, exist_ok=True)

    print(f"============================================================", flush=True)
    print(f"PrO Ideal Points Experiment: 106th {chamber.capitalize()} (bpv={bpv}, var={1.0/bpv:.2g}, {lam_label})", flush=True)
    print(f"Output dir: {run_dir} (baselines shared from {base_dir})", flush=True)
    print(f"============================================================", flush=True)
    print("[Data] Filter stats:", json.dumps(ds.filter_stats, indent=2), flush=True)

    # 2. Reference baselines: IDEAL-1D, IDEAL-2D (in parallel on CPU, shared across lambda), DW-NOMINATE
    print("\n--- Stage 1: Reference Baselines ---", flush=True)
    train_csv = base_dir / "train_matrix.csv"
    if not train_csv.exists() or force_baselines:
        write_train_matrix_csv(ds, train_csv)

    # Launch both R pscl::ideal processes concurrently on separate CPU cores (post-processing uses JAX serially)
    import os, subprocess
    from pro_efp.rollcall.baselines import _R_SCRIPT

    r_procs = []
    for d_val in (1, 2):
        od = base_dir / f"pscl_ideal_{d_val}d"
        if force_baselines or not ((od / "meta.json").exists() and (od / "x_draws.bin").exists() and (od / "beta_draws.bin").exists()):
            od.mkdir(parents=True, exist_ok=True)
            env = os.environ.copy()
            env["LC_ALL"] = "C"
            cmd = [
                "Rscript", str(_R_SCRIPT), str(train_csv), str(od),
                str(d_val), str(ideal_maxiter), str(ideal_burnin), str(ideal_thin),
                f"{float(bpv):.12g}", str(seed),
            ]
            r_procs.append((d_val, subprocess.Popen(cmd, env=env)))
    for d_val, proc in r_procs:
        rc_code = proc.wait()
        if rc_code != 0:
            raise RuntimeError(f"pscl::ideal d={d_val} exited with code {rc_code}")

    ideal1d = run_or_load_pscl_ideal(
        ds, out_dir=base_dir / "pscl_ideal_1d", d=1, bpv=bpv,
        maxiter=ideal_maxiter, burnin=ideal_burnin, thin=ideal_thin, seed=seed, force=False,
    )
    print(
        f"[IDEAL-1D] wall={ideal1d['wall_seconds']:.2f}s | train_acc={100*ideal1d['train_acc']:.2f}% | "
        f"test_acc={100*ideal1d['test_acc']:.2f}% | refl={ideal1d['reflection_info']} | M_inv={ideal1d['M_inv_stats']}",
        flush=True,
    )

    ideal2d = run_or_load_pscl_ideal(
        ds, out_dir=base_dir / "pscl_ideal_2d", d=2, bpv=bpv,
        maxiter=ideal_maxiter, burnin=ideal_burnin, thin=ideal_thin, seed=seed, force=False,
    )
    print(
        f"[IDEAL-2D] wall={ideal2d['wall_seconds']:.2f}s | train_acc={100*ideal2d['train_acc']:.2f}% | "
        f"test_acc={100*ideal2d['test_acc']:.2f}%",
        flush=True,
    )

    dwnom = evaluate_dw_nominate(ds, zero_clip=0.0005)
    print(
        f"[DW-NOMINATE*] test_acc={100*dwnom['test_acc']:.2f}% | n_zero_cast={dwnom['n_zero_cast_test']} | "
        f"clip_sensitivity={dwnom['nll_clip_sensitivity']}",
        flush=True,
    )

    m_inv = ideal1d["M_inv"]

    # 3. Algorithm 1 (N=8)
    print("\n--- Stage 2: Algorithm 1 (N=8) ---", flush=True)
    alg1_cache = run_dir / "alg1_N8.npz"
    alg1_meta_path = run_dir / "alg1_N8_meta.json"
    if not force_solvers and alg1_cache.exists() and alg1_meta_path.exists():
        alg1_d = np.load(alg1_cache)
        alg1_meta = json.loads(alg1_meta_path.read_text(encoding="utf-8"))
        alg1 = {
            **alg1_meta,
            "z_bar_obs": alg1_d["z_bar_obs"],
            "log_z_bar_obs": alg1_d["log_z_bar_obs"],
        }
        print(f"[Alg1 N=8] Loaded cached result: eps={alg1['eps_frozen']:.5f}, wall={alg1['wall_seconds']:.1f}s", flush=True)
    else:
        init8 = select_distinct_ideal1d_draws(ideal1d, n_draws=8, offset=0)
        alg1_cfg = Alg1Config(
            n_particles=8,
            n_iters=n_iters,
            n_leapfrog=10,
            adapt_iters=adapt_iters,
            target_accept=0.8,
            eps_init=0.1,
            z0_floor=0.1,
            gain_a=2.0,
            gain_b=500.0,
            item_prec=bpv,
            lam_scale=lam_scale,
            chunk_size=min(100, n_iters),
            log_every=max(1, n_iters // 20),
            seed=seed,
        )
        alg1 = run_algorithm1(ds, init8, m_inv, alg1_cfg)
        _save_npz(
            alg1_cache,
            {
                "z_bar_obs": alg1["z_bar_obs"],
                "log_z_bar_obs": alg1["log_z_bar_obs"],
                "z_final_obs": alg1["z_final_obs"],
                "bank_pi_hat_test": alg1["bank_pi_hat_test"],
                "bank_log_pi_yea_test": alg1["bank_log_pi_yea_test"],
                "bank_log_pi_nay_test": alg1["bank_log_pi_nay_test"],
                "bank_log_p_true_test": alg1["bank_log_p_true_test"],
                "final_x": alg1["final_bank"]["x"],
                "final_beta": alg1["final_bank"]["beta"],
                "final_alpha": alg1["final_bank"]["alpha"],
            },
        )
        alg1_bank_met = compute_test_metrics(
            ds.test_y,
            alg1["bank_pi_hat_test"],
            alg1["bank_log_pi_yea_test"],
            alg1["bank_log_pi_nay_test"],
            alg1["bank_log_p_true_test"],
            n_bins=20,
        )
        alg1["bank_tail_diag"] = {
            "nll": alg1_bank_met["nll"],
            "brier": alg1_bank_met["brier"],
            "ece": alg1_bank_met["ece"],
            "test_acc": alg1_bank_met["test_acc"],
        }
        print(
            f"[Alg1 N=8 bank last-third diag] NLL={alg1_bank_met['nll']:.5f} Brier={alg1_bank_met['brier']:.5f} "
            f"ECE={alg1_bank_met['ece']:.5f} acc={100*alg1_bank_met['test_acc']:.2f}%",
            flush=True,
        )
        alg1_meta = {
            k: v for k, v in alg1.items()
            if k not in (
                "z_bar_obs", "log_z_bar_obs", "z_bar_mat", "z_final_obs", "final_bank",
                "bank_pi_hat_test", "bank_log_pi_yea_test", "bank_log_pi_nay_test", "bank_log_p_true_test",
            )
        }
        alg1_meta_path.write_text(json.dumps(alg1_meta, indent=2, default=_json_default), encoding="utf-8")

    eps_alg1 = float(alg1["eps_frozen"])

    # 4. MFLD (N=8 and N=64)
    mfld_results: Dict[int, Dict[str, Any]] = {}
    for N_mfld in (8, 64):
        print(f"\n--- Stage 3: MFLD (N={N_mfld}) ---", flush=True)
        cache_p = run_dir / f"mfld_N{N_mfld}.npz"
        meta_p = run_dir / f"mfld_N{N_mfld}_meta.json"
        if not force_solvers and cache_p.exists() and meta_p.exists():
            md = np.load(cache_p)
            mm = json.loads(meta_p.read_text(encoding="utf-8"))
            res_m = {
                **mm,
                "z_obs": md["z_obs"],
                "log_z_obs": md["log_z_obs"],
                "pi_hat_test": md["pi_hat_test"],
                "log_pi_yea_test": md["log_pi_yea_test"],
                "log_pi_nay_test": md["log_pi_nay_test"],
                "log_p_true_test": md["log_p_true_test"],
            }
            print(f"[MFLD N={N_mfld}] Loaded cached result: h={res_m['h_used']:.3e}, wall={res_m['wall_seconds']:.1f}s", flush=True)
        else:
            init_m = select_distinct_ideal1d_draws(ideal1d, n_draws=N_mfld, offset=0)
            m_cfg = MFLDConfig(
                n_particles=N_mfld,
                n_iters=n_iters,
                item_prec=bpv,
                lam_scale=lam_scale,
                chunk_size=min(100, n_iters),
                log_every=max(1, n_iters // 10),
                particle_block=8,
                seed=seed,
            )
            res_m = run_mfld(ds, init_m, m_inv, eps_alg1=eps_alg1, config=m_cfg)
            _save_npz(
                cache_p,
                {
                    "z_obs": res_m["z_obs"],
                    "log_z_obs": res_m["log_z_obs"],
                    "pi_hat_test": res_m["pi_hat_test"],
                    "log_pi_yea_test": res_m["log_pi_yea_test"],
                    "log_pi_nay_test": res_m["log_pi_nay_test"],
                    "log_p_true_test": res_m["log_p_true_test"],
                    "final_x": res_m["final_bank"]["x"],
                    "final_beta": res_m["final_bank"]["beta"],
                    "final_alpha": res_m["final_bank"]["alpha"],
                },
            )
            mm = {
                k: v for k, v in res_m.items()
                if k not in (
                    "z_obs", "log_z_obs", "z_mat", "log_z_mat",
                    "pi_hat_test", "log_pi_yea_test", "log_pi_nay_test", "log_p_true_test", "final_bank",
                )
            }
            meta_p.write_text(json.dumps(mm, indent=2, default=_json_default), encoding="utf-8")
        mfld_results[N_mfld] = res_m

    # 5. Fresh-chain frozen-z HMC evaluations (Algorithm 1, MFLD N=8, MFLD N=64)
    print("\n--- Stage 4: Fresh-Chain Frozen-z Gap Evaluations ---", flush=True)
    fresh_targets = [
        ("alg1_N8", "Algorithm 1", alg1["log_z_bar_obs"], 37),
        ("mfld_N8", "MFLD (N=8)", mfld_results[8]["log_z_obs"], 73),
        ("mfld_N64", "MFLD (N=64)", mfld_results[64]["log_z_obs"], 113),
    ]
    fresh_results: Dict[str, Dict[str, Any]] = {}
    for slug, label, log_z_obs, draw_offset in fresh_targets:
        f_cache = run_dir / f"fresh_{slug}.npz"
        f_meta_p = run_dir / f"fresh_{slug}_meta.json"
        if not force_solvers and f_cache.exists() and f_meta_p.exists():
            fd = np.load(f_cache)
            fm = json.loads(f_meta_p.read_text(encoding="utf-8"))
            f_res = {
                **fm,
                "pi_hat_test": fd["pi_hat_test"],
                "log_pi_yea_test": fd["log_pi_yea_test"],
                "log_pi_nay_test": fd["log_pi_nay_test"],
                "log_p_true_test": fd["log_p_true_test"],
            }
            print(f"[Fresh {label}] Loaded cached: gap={f_res['gap_plugin']:.3e}, bias={f_res['plugin_bias_direct']:.3e}", flush=True)
        else:
            init_fresh = select_distinct_ideal1d_draws(ideal1d, n_draws=8, offset=draw_offset)
            f_cfg = FreshChainConfig(
                n_chains=8,
                n_warmup=fresh_warmup,
                n_keep=fresh_keep,
                n_leapfrog=10,
                target_accept=0.8,
                item_prec=bpv,
                lam_scale=lam_scale,
                chunk_size=min(100, fresh_keep),
                seed=seed + draw_offset,
            )
            f_res = run_fresh_chains_eval(
                ds=ds,
                log_z_obs=log_z_obs,
                init_draws=init_fresh,
                m_inv=m_inv,
                eps_init=eps_alg1,
                label=label,
                config=f_cfg,
            )
            _save_npz(
                f_cache,
                {
                    "pi_hat_test": f_res["pi_hat_test"],
                    "log_pi_yea_test": f_res["log_pi_yea_test"],
                    "log_pi_nay_test": f_res["log_pi_nay_test"],
                    "log_p_true_test": f_res["log_p_true_test"],
                },
            )
            fm = {
                k: v for k, v in f_res.items()
                if k not in ("pi_hat_test", "log_pi_yea_test", "log_pi_nay_test", "log_p_true_test")
            }
            f_meta_p.write_text(json.dumps(fm, indent=2, default=_json_default), encoding="utf-8")
        fresh_results[slug] = f_res

    # 6. Evaluation metrics, paired bootstrap (1,000 resamples vs IDEAL-1D), table & reliability figure
    print("\n--- Stage 5: Metrics, Paired Bootstrap, Table & Figure ---", flush=True)
    eval_entries = [
        ("IDEAL-1D", None, ideal1d, None, ideal1d["wall_seconds"]),
        ("IDEAL-2D", None, ideal2d, None, ideal2d["wall_seconds"]),
        ("DW-NOMINATE*", None, dwnom, None, float("nan")),
        ("Algorithm 1", 8, fresh_results["alg1_N8"], fresh_results["alg1_N8"], alg1["wall_seconds"]),
        ("MFLD (N=8)", 8, mfld_results[8], fresh_results["mfld_N8"], mfld_results[8]["wall_seconds"]),
        ("MFLD (N=64)", 64, mfld_results[64], fresh_results["mfld_N64"], mfld_results[64]["wall_seconds"]),
    ]

    computed: List[Dict[str, Any]] = []
    for name, N_val, pred_obj, gap_obj, wall_s in eval_entries:
        m = compute_test_metrics(
            y_test=ds.test_y,
            pi_hat=pred_obj["pi_hat_test"],
            log_pi_yea=pred_obj["log_pi_yea_test"],
            log_pi_nay=pred_obj["log_pi_nay_test"],
            log_p_true=pred_obj["log_p_true_test"],
            n_bins=20,
        )
        m["method"] = name
        m["N"] = N_val
        m["wall_seconds"] = wall_s
        if gap_obj is not None:
            m["gap_plugin"] = gap_obj["gap_plugin"]
            m["plugin_bias_direct"] = gap_obj["plugin_bias_direct"]
            m["plugin_bias_formula"] = gap_obj["plugin_bias_from_med_ess"]
            m["gap_split_prod"] = gap_obj["gap_split_prod"]
            m["fresh_eval_wall_seconds"] = gap_obj["wall_seconds"]
        else:
            m["gap_plugin"] = None
            m["plugin_bias_direct"] = None
            m["plugin_bias_formula"] = None
            m["gap_split_prod"] = None
            m["fresh_eval_wall_seconds"] = None
        computed.append(m)

    # Also compute diagnostic fresh-chain NLL for MFLD's Q_z (for cross-check)
    mfld_fresh_diag = {}
    for slug in ("mfld_N8", "mfld_N64"):
        fr = fresh_results[slug]
        dm = compute_test_metrics(
            y_test=ds.test_y,
            pi_hat=fr["pi_hat_test"],
            log_pi_yea=fr["log_pi_yea_test"],
            log_pi_nay=fr["log_pi_nay_test"],
            log_p_true=fr["log_p_true_test"],
            n_bins=20,
        )
        mfld_fresh_diag[slug] = {
            "nll_fresh_Qz": dm["nll"],
            "brier_fresh_Qz": dm["brier"],
            "ece_fresh_Qz": dm["ece"],
        }

    ref_nll_vec = computed[0]["nll_vec"]  # IDEAL-1D
    for m in computed:
        if m["method"] == "IDEAL-1D":
            m["nll_diff_vs_ideal1d"] = 0.0
            m["nll_diff_se"] = 0.0
            m["nll_diff_z"] = 0.0
            m["bootstrap"] = {"diff": 0.0, "se": 0.0, "z_score": 0.0, "ci95_lo": 0.0, "ci95_hi": 0.0}
        else:
            boot = paired_bootstrap_nll_diff(m["nll_vec"], ref_nll_vec, n_resamples=1_000, seed=seed)
            m["nll_diff_vs_ideal1d"] = boot["diff"]
            m["nll_diff_se"] = boot["se"]
            m["nll_diff_z"] = boot["z_score"]
            m["bootstrap"] = boot

    md_table = write_results_table(
        computed,
        csv_path=run_dir / "results_table.csv",
        md_path=run_dir / "results_table.md",
    )
    print("\n=== RESULTS TABLE ===", flush=True)
    print(md_table, flush=True)

    fig_dir = fig_root / f"{ch_slug}_{bpv_tag}{lam_tag}"
    plot_reliability_curves(
        computed,
        title=f"106th {chamber.capitalize()} Roll-Call Reliability (bpv={bpv:g}, {lam_label}, 20 equal-count bins)",
        out_png=fig_dir / "reliability_curves.png",
        out_pdf=fig_dir / "reliability_curves.pdf",
    )
    # Also copy into run_dir for self-contained output
    plot_reliability_curves(
        computed,
        title=f"106th {chamber.capitalize()} Roll-Call Reliability (bpv={bpv:g}, {lam_label}, 20 equal-count bins)",
        out_png=run_dir / "reliability_curves.png",
        out_pdf=run_dir / "reliability_curves.pdf",
    )

    # Check spec success criteria
    alg1_row = next(r for r in computed if r["method"] == "Algorithm 1")
    mfld8_row = next(r for r in computed if r["method"] == "MFLD (N=8)")
    mfld64_row = next(r for r in computed if r["method"] == "MFLD (N=64)")
    nll_gain = -alg1_row["nll_diff_vs_ideal1d"]  # positive when Alg 1 beats IDEAL-1D
    se_alg1 = alg1_row["nll_diff_se"]
    checks = {
        "c1_alg1_beats_ideal1d_by_gt_2se": bool(nll_gain > 2.0 * se_alg1),
        "c1_nll_gain": float(nll_gain),
        "c1_z_score": float(nll_gain / se_alg1) if se_alg1 > 0 else float("nan"),
        "c1_ece_better_than_ideal1d": bool(alg1_row["ece"] < computed[0]["ece"]),
        "c2_gap_lt_tenth_of_nll_gain": bool(alg1_row["gap_plugin"] < 0.1 * nll_gain) if nll_gain > 0 else False,
        "c2_gap_to_gain_ratio": float(alg1_row["gap_plugin"] / nll_gain) if nll_gain > 0 else float("nan"),
        "c3_mfld8_gap_gt_alg1_gap": bool(mfld8_row["gap_plugin"] > alg1_row["gap_plugin"]),
        "c3_mfld8_to_alg1_gap_ratio": float(mfld8_row["gap_plugin"] / max(alg1_row["gap_plugin"], 1e-30)),
        "mfld64_to_alg1_gap_ratio": float(mfld64_row["gap_plugin"] / max(alg1_row["gap_plugin"], 1e-30)),
    }
    print("=== SPEC CHECKS ===", flush=True)
    print(json.dumps(checks, indent=2), flush=True)

    summary = {
        "chamber": ds.chamber,
        "bpv": float(bpv),
        "item_prior_var": float(1.0 / bpv),
        "lam_mode": lam_mode,
        "lam_scale": float(lam_scale),
        "lam_value": float(lam_scale * n_train),
        "seed": int(seed),
        "filter_stats": ds.filter_stats,
        "ideal1d_diag": {
            "train_acc": ideal1d["train_acc"],
            "test_acc": ideal1d["test_acc"],
            "reflection_info": ideal1d["reflection_info"],
            "M_inv_stats": ideal1d["M_inv_stats"],
            "wall_seconds": ideal1d["wall_seconds"],
        },
        "ideal2d_diag": {
            "train_acc": ideal2d["train_acc"],
            "test_acc": ideal2d["test_acc"],
            "wall_seconds": ideal2d["wall_seconds"],
        },
        "dwnom_diag": {
            "test_acc": dwnom["test_acc"],
            "n_zero_cast_test": dwnom["n_zero_cast_test"],
            "n_hundred_cast_test": dwnom["n_hundred_cast_test"],
            "zero_clip": dwnom["zero_clip"],
            "nll_clip_sensitivity": dwnom["nll_clip_sensitivity"],
        },
        "alg1_diag": {
            "eps_frozen": alg1["eps_frozen"],
            "mean_frozen_accept": alg1["mean_frozen_accept"],
            "tail_count": alg1["tail_count"],
            "bank_tail_diag": alg1.get("bank_tail_diag"),
            "wall_seconds": alg1["wall_seconds"],
        },
        "mfld_diag": {
            str(N_k): {
                "h_initial": mfld_results[N_k]["h_initial"],
                "h_used": mfld_results[N_k]["h_used"],
                "h_halved": mfld_results[N_k]["h_halved"],
                "wall_seconds": mfld_results[N_k]["wall_seconds"],
                **mfld_fresh_diag[f"mfld_N{N_k}"],
            }
            for N_k in (8, 64)
        },
        "fresh_chains": {
            slug: {
                k: v for k, v in f_res.items()
                if k not in ("pi_hat_test", "log_pi_yea_test", "log_pi_nay_test", "log_p_true_test")
            }
            for slug, f_res in fresh_results.items()
        },
        "table_rows": [
            {k: v for k, v in r.items() if k != "nll_vec"}
            for r in computed
        ],
        "checks": checks,
        "total_wall_seconds": float(time.perf_counter() - t_total0),
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=_json_default), encoding="utf-8")
    print(f"\nDone in {summary['total_wall_seconds']:.1f}s. Saved summary to {run_dir / 'summary.json'}", flush=True)
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description="Run PrO roll-call ideal point experiment.")
    p.add_argument("--chamber", choices=["senate", "house"], required=True)
    p.add_argument("--bpv", type=float, default=0.04, help="Item prior precision (0.04=var 25, 1.0=var 1)")
    p.add_argument("--lam-mode", choices=["n", "sqrt_n", "sqrt_nd", "custom"], default="n")
    p.add_argument("--lam-scale", type=float, default=None, help="lambda / n when --lam-mode=custom")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--n-iters", type=int, default=20_000)
    p.add_argument("--adapt-iters", type=int, default=2_000)
    p.add_argument("--fresh-warmup", type=int, default=500)
    p.add_argument("--fresh-keep", type=int, default=2_000)
    p.add_argument("--ideal-maxiter", type=int, default=100_000)
    p.add_argument("--ideal-burnin", type=int, default=20_000)
    p.add_argument("--ideal-thin", type=int, default=100)
    p.add_argument("--force-solvers", action="store_true")
    p.add_argument("--force-baselines", action="store_true")
    args = p.parse_args()

    run_experiment(
        chamber=args.chamber,
        bpv=args.bpv,
        lam_mode=args.lam_mode,
        lam_scale_custom=args.lam_scale,
        seed=args.seed,
        n_iters=args.n_iters,
        adapt_iters=args.adapt_iters,
        fresh_warmup=args.fresh_warmup,
        fresh_keep=args.fresh_keep,
        ideal_maxiter=args.ideal_maxiter,
        ideal_burnin=args.ideal_burnin,
        ideal_thin=args.ideal_thin,
        force_solvers=args.force_solvers,
        force_baselines=args.force_baselines,
    )


if __name__ == "__main__":
    main()
