#!/usr/bin/env python3
"""Pre-flight edge & dual-convergence diagnostic for MovieLens-1M Post-Hoc Dual Certifier (v3).

Supports:
  1. Analyzing candidate z_bar weight distribution w_e = (lam/n) / max(z_bar_e, z_floor),
     drift_DL(z_final || z_bar), and cross-start D_L(z_bar_A || z_bar_B) edge contributions.
  2. When a certifier output containing `mu_hat` (or `mu_pops`) is supplied via `--mu-npz`,
     computes exact per-edge duality-gap contributions g_e = mu_hat_e / z_eff_e - 1 - log(mu_hat_e / z_eff_e),
     quantiles, concentration in top 0.1% / 1% of edges, and top-100 offending edges table.
"""

from __future__ import annotations

import os
os.environ.setdefault("XLA_FLAGS", "")

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional

import numpy as np

ROOT = Path("/home/dev/pro_efp")
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from pro_efp.movielens.data import MovieLensDataset, load_movielens_1m
from run_movielens_v2_benchmark import lam_pac_bayes_frac, seed_dir


def per_edge_dl(u: np.ndarray, v: np.ndarray, floor: float = 1e-12) -> np.ndarray:
    ua = np.maximum(np.asarray(u, dtype=np.float64), floor)
    vb = np.maximum(np.asarray(v, dtype=np.float64), floor)
    d = np.log(ua) - np.log(vb)
    return np.expm1(d) - d


def analyze_edge_divergence(
    ds: MovieLensDataset,
    u: np.ndarray,
    z_bar: np.ndarray,
    *,
    lam_over_n: float,
    z_floor: float = 1e-4,
    label: str = "edge_dl",
    top_k: int = 100,
) -> Dict[str, Any]:
    z_eff = np.maximum(np.asarray(z_bar, dtype=np.float64), float(z_floor))
    u_arr = np.asarray(u, dtype=np.float64)
    g_e = per_edge_dl(u_arr, z_eff, floor=1e-300)
    w_e = float(lam_over_n) / z_eff

    n = len(g_e)
    mean_g = float(np.mean(g_e))
    total_g = float(np.sum(g_e))
    order = np.argsort(g_e)[::-1]
    n_01 = max(1, int(round(0.001 * n)))
    n_1 = max(1, int(round(0.01 * n)))
    n_5 = max(1, int(round(0.05 * n)))
    frac_01 = float(np.sum(g_e[order[:n_01]]) / max(total_g, 1e-300))
    frac_1 = float(np.sum(g_e[order[:n_1]]) / max(total_g, 1e-300))
    frac_5 = float(np.sum(g_e[order[:n_5]]) / max(total_g, 1e-300))

    qs = [0.50, 0.90, 0.95, 0.99, 0.999, 0.9999, 1.0]
    g_quants = {f"q{q:g}": float(np.quantile(g_e, q)) for q in qs}
    w_quants = {f"q{q:g}": float(np.quantile(w_e, q)) for q in qs}
    z_quants = {f"q{q:g}": float(np.quantile(z_bar, q)) for q in [0.0, 0.0001, 0.001, 0.01, 0.05, 0.50]}

    top_rows: List[Dict[str, Any]] = []
    for eid in order[:top_k]:
        e = int(eid)
        ui = int(ds.train_i[e])
        mj = int(ds.train_j[e])
        top_rows.append({
            "edge_id": e,
            "user_id": ui,
            "movie_id": mj,
            "movie_title": str(ds.movie_titles[mj]),
            "y_e": int(ds.train_y[e]),
            "z_bar_e": float(z_bar[e]),
            "u_e": float(u_arr[e]),
            "w_e": float(w_e[e]),
            "g_e": float(g_e[e]),
            "user_deg": int(ds.user_train_count[ui]),
            "movie_deg": int(ds.movie_train_count[mj]),
            "is_polarizing": bool(ds.polarizing_movie_mask[mj]),
        })

    # Also summarize the 32 lowest-z_bar surprise edges
    low_z_order = np.argsort(z_bar)[:32]
    low_z_summary = {
        "min_z_bar": float(z_bar[low_z_order[0]]),
        "z_bar_32nd": float(z_bar[low_z_order[-1]]),
        "max_w_e": float(w_e[low_z_order[0]]),
        "mean_g_on_32_lowest_z": float(np.mean(g_e[low_z_order])),
        "n_floored": int(np.sum(z_bar <= z_floor)),
    }

    return {
        "label": label,
        "lam_over_n": float(lam_over_n),
        "n_edges": n,
        "mean_g": mean_g,
        "frac_top_0p1pct": frac_01,
        "frac_top_1pct": frac_1,
        "frac_top_5pct": frac_5,
        "g_quantiles": g_quants,
        "w_quantiles": w_quants,
        "z_bar_quantiles": z_quants,
        "lowest_z32": low_z_summary,
        "top_edges": top_rows,
    }


def _print_summary(res: Dict[str, Any], n_show: int = 10) -> None:
    print(f"\n=== [{res['label']}] lam/n={res['lam_over_n']:.4f} ===")
    print(
        f"  mean D_L = {res['mean_g']:.4e} | concentration: top 0.1%={res['frac_top_0p1pct']*100:.1f}%, "
        f"top 1%={res['frac_top_1pct']*100:.1f}%, top 5%={res['frac_top_5pct']*100:.1f}%"
    )
    gq = res["g_quantiles"]
    wq = res["w_quantiles"]
    zq = res["z_bar_quantiles"]
    print(f"  g_e quantiles: p50={gq['q0.5']:.2e}, p95={gq['q0.95']:.2e}, p99={gq['q0.99']:.2e}, p99.9={gq['q0.999']:.2e}, max={gq['q1']:.2e}")
    print(f"  w_e quantiles: p50={wq['q0.5']:.2f}, p95={wq['q0.95']:.2f}, p99={wq['q0.99']:.2f}, p99.9={wq['q0.999']:.2f}, max={wq['q1']:.2f}")
    print(f"  z_bar low: min={zq['q0']:.4f}, q0.01%={zq['q0.0001']:.4f}, q0.1%={zq['q0.001']:.4f}, q1%={zq['q0.01']:.4f}, floored={res['lowest_z32']['n_floored']}")
    print(f"  Top {n_show} contributing edges:")
    print(f"    {'edge':>7s} {'u':>5s} {'m':>5s} {'y':>2s} {'z_bar':>8s} {'u_hat':>8s} {'w_e':>7s} {'g_e':>9s} {'udeg':>5s} {'mdeg':>5s} {'pol':>3s} title")
    for r in res["top_edges"][:n_show]:
        print(
            f"    {r['edge_id']:7d} {r['user_id']:5d} {r['movie_id']:5d} {r['y_e']:2d} "
            f"{r['z_bar_e']:8.5f} {r['u_e']:8.5f} {r['w_e']:7.2f} {r['g_e']:9.3e} "
            f"{r['user_deg']:5d} {r['movie_deg']:5d} {'Y' if r['is_polarizing'] else 'N':>3s} {r['movie_title'][:40]}"
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--mu-npz", type=str, default=None, help="Optional cert v3 npz containing mu_hat to inspect exact g_e")
    parser.add_argument("--z-npz", type=str, default=None, help="Optional z_bar npz paired with --mu-npz")
    parser.add_argument("--lam-over-n", type=float, default=None)
    parser.add_argument("--out", type=str, default=None)
    args = parser.parse_args()

    ds = load_movielens_1m(seed=args.seed)
    sdir = seed_dir(args.seed)
    lam_pac = lam_pac_bayes_frac(ds)
    reports: Dict[str, Any] = {"seed": args.seed}

    if args.mu_npz is not None:
        mu_d = np.load(args.mu_npz)
        mu_hat = np.asarray(mu_d["mu_hat"], dtype=np.float64)
        z_bar = np.asarray(np.load(args.z_npz)["z_bar"], dtype=np.float64) if args.z_npz else np.asarray(mu_d["z_bar"], dtype=np.float64)
        lam_v = float(args.lam_over_n) if args.lam_over_n is not None else 1.0
        r = analyze_edge_divergence(ds, mu_hat, z_bar, lam_over_n=lam_v, label=f"cert_mu_vs_zbar({Path(args.mu_npz).name})")
        _print_summary(r, n_show=15)
        reports["custom_cert"] = r
    else:
        # Pre-flight battery on Seed-0 cached targets at both lam=sqrt(np) and lam=n
        # 1. lam = sqrt(np): efp_untemp_N16 prior vs bayes & drift
        p_pac_pri = sdir / "efp_untemp_N16_outputs.npz"
        p_pac_bay = sdir / "efp_untemp_N16_bayes_outputs.npz"
        if p_pac_pri.exists():
            d1 = np.load(p_pac_pri)
            r_drift = analyze_edge_divergence(ds, d1["z_final"], d1["z_bar"], lam_over_n=lam_pac, label="lam_pac_efp_N16_drift(z_final||z_bar)")
            _print_summary(r_drift, n_show=10)
            reports["lam_pac_efp_N16_drift"] = r_drift
            if p_pac_bay.exists():
                d2 = np.load(p_pac_bay)
                r_2s = analyze_edge_divergence(ds, d2["z_bar"], d1["z_bar"], lam_over_n=lam_pac, label="lam_pac_efp_N16_TwoStart(bayes||prior)")
                _print_summary(r_2s, n_show=10)
                reports["lam_pac_efp_N16_twostart"] = r_2s

        # 2. lam = n: efp_N16_T20k drift + efp_N4_T20k prior vs bayes + N16 vs N4
        p_lam1_16 = sdir / "lam1_matched_N16" / "efp_N16_T20k_outputs.npz"
        p_lam1_4 = sdir / "lam1_matched_N4" / "efp_N4_T20k_outputs.npz"
        p_lam1_4b = sdir / "lam1_matched_N4" / "efp_N4_T20k_bayes_outputs.npz"
        if p_lam1_16.exists():
            d16 = np.load(p_lam1_16)
            r16 = analyze_edge_divergence(ds, d16["z_final"], d16["z_bar"], lam_over_n=1.0, label="lam1_efp_N16_T20k_drift(z_final||z_bar)")
            _print_summary(r16, n_show=10)
            reports["lam1_efp_N16_drift"] = r16
            # Also compare lam=n PS-Bip & MFLD induced z_bar against STRIDE N=16
            for slug, fn in [("ps_bip_N16", "ps_bip_N16_T20k_probs.npz"), ("mfld_N16", "mfld_N16_T20k_probs.npz")]:
                pf = sdir / "lam1_matched_N16" / fn
                if pf.exists():
                    zb_other = np.load(pf)["z_bar"]
                    ro = analyze_edge_divergence(ds, d16["z_bar"], zb_other, lam_over_n=1.0, label=f"lam1_stride16_vs_{slug}")
                    _print_summary(ro, n_show=5)
                    reports[f"lam1_stride16_vs_{slug}"] = ro
        if p_lam1_4.exists() and p_lam1_4b.exists():
            d4 = np.load(p_lam1_4)
            d4b = np.load(p_lam1_4b)
            r4_2s = analyze_edge_divergence(ds, d4b["z_bar"], d4["z_bar"], lam_over_n=1.0, label="lam1_efp_N4_TwoStart(bayes||prior)")
            _print_summary(r4_2s, n_show=10)
            reports["lam1_efp_N4_twostart"] = r4_2s

    out_p = Path(args.out) if args.out else (ROOT / "results" / "paper_plots" / "movielens" / f"preflight_edge_diag_s{args.seed}.json")
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(reports, indent=2), encoding="utf-8")
    print(f"\n[SAVED] {out_p}")


if __name__ == "__main__":
    main()
