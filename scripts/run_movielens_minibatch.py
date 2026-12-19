"""MovieLens-1M Minibatch STRIDE Runner (Seed-0 Pilot, Ablations, & Multi-Seed).

Implements the experimental stages from `markdowns/movielens_minibatch_spec.md` with the
verified updates from `markdowns/movielens_certifier_v3_report.md` and pre-flight gradient-variance
audits:
  - Primary regime: lambda = sqrt(n * p_theta) = 0.1868352 * n (`--lam-mode pac`), with
    optional `--lam-mode lam1` support.
  - Default `use_map_cv = False` (pure Appendix H Section H.4 Eq. (504)), which has ~2.1x lower
    gradient variance than the static unaligned MAP CV on O(2)-symmetric rank-2 factors; static
    and Procrustes-O(2) MAP CVs are evaluated directly in the ablation stage.

Usage:
  XLA_FLAGS="" .venv/bin/python scripts/run_movielens_minibatch.py --stage bench_speed --seed 0
  XLA_FLAGS="" .venv/bin/python scripts/run_movielens_minibatch.py --stage pilot_s0 --seed 0 --lam-mode pac
  XLA_FLAGS="" .venv/bin/python scripts/run_movielens_minibatch.py --stage quick_lam1 --seed 0
"""

from __future__ import annotations

import os
os.environ.setdefault("XLA_FLAGS", "")

import argparse
import csv
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from pro_efp.movielens import configure_jax_movielens

configure_jax_movielens()

from pro_efp.movielens.data import load_movielens_1m
from pro_efp.movielens.minibatch_stride import MinibatchSTRIDEConfig, run_minibatch_stride
from run_movielens_v2_benchmark import fit_or_load_phase0_locked, seed_dir


def _out_dir(lam_mode: str) -> Path:
    base = Path("results/movielens_v2/minibatch")
    d = base if lam_mode == "pac" else (base / f"lam_{lam_mode}")
    d.mkdir(parents=True, exist_ok=True)
    return d


def _load_full_batch_ref(seed: int, lam_mode: str) -> Tuple[Optional[np.ndarray], Dict[str, Any]]:
    sdir = seed_dir(seed)
    ref_info: Dict[str, Any] = {}
    z_ref = None
    if lam_mode == "pac":
        npz_p = sdir / "efp_untemp_N16_outputs.npz"
        if npz_p.exists():
            z_ref = np.asarray(np.load(npz_p)["z_bar"], dtype=np.float64)
        for n_p in (1, 4, 16):
            jp = sdir / f"efp_untemp_N{n_p}.json"
            if jp.exists():
                d = json.loads(jp.read_text())
                ref_info[f"full_STRIDE_N{n_p}"] = {
                    "val_nll": d["val_eval"]["nll"],
                    "test_nll": d["test_eval"]["nll"],
                    "rps": d["test_eval"]["rps"],
                    "cov80_all": d["test_eval"]["cov80_all"],
                    "ece_rpit": d["test_eval"]["ece_rpit"],
                    "wall_seconds": d["wall_seconds"],
                }
    else:
        npz_p = sdir / "lam1_matched_N16" / "efp_N16_T20k_outputs.npz"
        if npz_p.exists():
            z_ref = np.asarray(np.load(npz_p)["z_bar"], dtype=np.float64)
        for n_p in (1, 4, 16):
            jp = sdir / f"lam1_matched_N{n_p}" / f"efp_N{n_p}_T20k.json"
            if jp.exists():
                d = json.loads(jp.read_text())
                ref_info[f"full_STRIDE_N{n_p}"] = {
                    "val_nll": d["val_eval"]["nll"],
                    "test_nll": d["test_eval"]["nll"],
                    "rps": d["test_eval"]["rps"],
                    "cov80_all": d["test_eval"]["cov80_all"],
                    "ece_rpit": d["test_eval"]["ece_rpit"],
                    "wall_seconds": d["wall_seconds"],
                }
    return z_ref, ref_info


def _save_trace_csv(trace: List[Dict[str, Any]], path: Path) -> None:
    if not trace:
        return
    cols = [
        "epoch", "tracking_epochs_exact", "step", "data_passes",
        "wall_seconds", "val_nll", "test_nll", "val_nll_inst", "test_nll_inst", "cov80_all", "in_tail",
    ]
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in trace:
            w.writerow({k: r.get(k) for k in cols})


def _strip_arrays(res: Dict[str, Any]) -> Dict[str, Any]:
    return {k: v for k, v in res.items() if k not in ("z_bar", "z_final", "P_val", "P_test", "final_bank")}


def _compact_row(tag: str, res: Dict[str, Any]) -> Dict[str, Any]:
    cfg = res["config"]
    te = res["test_eval"]
    ve = res["val_eval"]
    return {
        "tag": tag,
        "N": cfg["n_particles"],
        "c": cfg["batch_ker"],
        "b_tr": cfg["batch_tr"],
        "s_it": cfg["s_it"],
        "n_epochs": cfg["n_epochs"],
        "h_ep": cfg["h_ep"],
        "use_map_cv": cfg["use_map_cv"],
        "map_cv_mode": cfg["map_cv_mode"],
        "shared_batch": cfg["shared_batch_ablation"],
        "f32": cfg["fast_f32_particles"],
        "data_passes": round(res["total_data_passes"], 2),
        "wall_seconds": round(res["wall_seconds"], 2),
        "jit_seconds": round(res["jit_seconds"], 2),
        "val_nll": ve["nll"],
        "test_nll": te["nll"],
        "rps": te["rps"],
        "brier": te["brier"],
        "cov80_all": te["cov80_all"],
        "cov80_pol": te["cov80_pol"],
        "cov80_con": te["cov80_con"],
        "ece_rpit": te["ece_rpit"],
        "drift_dl": res["drift_dl"],
        "dl_vs_full": res["dl_vs_full"],
        "min_tame_factor": res["min_tame_factor"],
        "max_abs_zeta": res["max_abs_zeta"],
    }


def stage_bench_speed(seed: int, lam_mode: str) -> None:
    ds = load_movielens_1m(seed=seed)
    prior, th_map, d_blend, _, meta = fit_or_load_phase0_locked(ds, seed)
    lon = float(meta["lam_over_n"]) if lam_mode == "pac" else 1.0
    z_ref, ref_info = _load_full_batch_ref(seed, lam_mode)

    print(f"\n=== Speed & FP32-vs-FP64 Parity Check (seed={seed}, lam_mode={lam_mode}, lam/n={lon:.6f}) ===", flush=True)
    print("Full-batch references:", json.dumps(ref_info, indent=2), flush=True)

    # 1. FP32 vs FP64 parity at c = 4096, N = 16
    r_f32 = run_minibatch_stride(
        ds, prior, d_blend,
        MinibatchSTRIDEConfig(
            n_particles=16, lam_over_n=lon, batch_ker=4096, batch_tr=4096,
            s_it=2, n_epochs=120, h_ep=0.35, fast_f32_particles=True, seed=seed,
        ),
        z_ref_full=z_ref, label="parity-c4096-f32",
    )
    r_f64 = run_minibatch_stride(
        ds, prior, d_blend,
        MinibatchSTRIDEConfig(
            n_particles=16, lam_over_n=lon, batch_ker=4096, batch_tr=4096,
            s_it=2, n_epochs=120, h_ep=0.35, fast_f32_particles=False, seed=seed,
        ),
        z_ref_full=z_ref, label="parity-c4096-f64",
    )
    diff_val = abs(r_f32["val_nll"] - r_f64["val_nll"])
    diff_test = abs(r_f32["test_nll"] - r_f64["test_nll"])
    print(
        f"[PARITY c=4096 N=16] f32 wall={r_f32['wall_seconds']:.2f}s vs f64 wall={r_f64['wall_seconds']:.2f}s "
        f"| |d_val|={diff_val:.6f} |d_test|={diff_test:.6f}",
        flush=True,
    )

    # 2. Quick c = 256 timing probe at N=1 and N=16
    for n_p in (1, 16):
        run_minibatch_stride(
            ds, prior, d_blend,
            MinibatchSTRIDEConfig(
                n_particles=n_p, lam_over_n=lon, batch_ker=256, batch_tr=256,
                s_it=2, n_epochs=120, h_ep=0.35, fast_f32_particles=True, seed=seed,
            ),
            z_ref_full=z_ref, label=f"probe-c256-N{n_p}-f32",
        )


def stage_pilot_s0(seed: int, lam_mode: str, n_epochs: int = 120) -> None:
    t_all = time.perf_counter()
    ds = load_movielens_1m(seed=seed)
    prior, th_map, d_blend, _, meta = fit_or_load_phase0_locked(ds, seed)
    lon = float(meta["lam_over_n"]) if lam_mode == "pac" else 1.0
    z_ref, ref_info = _load_full_batch_ref(seed, lam_mode)
    odir = _out_dir(lam_mode)
    s_odir = odir / f"seed{seed}"
    s_odir.mkdir(parents=True, exist_ok=True)

    print(f"\n=====================================================================", flush=True)
    print(f"Seed-{seed} Minibatch STRIDE Pilot | lam_mode={lam_mode} (lam/n={lon:.6f}) | E_tr={n_epochs}", flush=True)
    print(f"=====================================================================", flush=True)

    # ------------------------------------------------------------------
    # Step A: FP32 vs FP64 Parity Check at c = 4096, N = 16
    # ------------------------------------------------------------------
    print("\n--- Step A: FP32 vs FP64 Particle Scan Parity (c=4096, N=16) ---", flush=True)
    r_p32 = run_minibatch_stride(
        ds, prior, d_blend,
        MinibatchSTRIDEConfig(
            n_particles=16, lam_over_n=lon, batch_ker=4096, batch_tr=4096,
            s_it=2, n_epochs=n_epochs, h_ep=0.35, use_map_cv=False, fast_f32_particles=True, seed=seed,
        ),
        z_ref_full=z_ref, label="parity_c4096_f32",
    )
    r_p64 = run_minibatch_stride(
        ds, prior, d_blend,
        MinibatchSTRIDEConfig(
            n_particles=16, lam_over_n=lon, batch_ker=4096, batch_tr=4096,
            s_it=2, n_epochs=n_epochs, h_ep=0.35, use_map_cv=False, fast_f32_particles=False, seed=seed,
        ),
        z_ref_full=z_ref, label="parity_c4096_f64",
    )
    parity_info = {
        "f32": _compact_row("parity_c4096_f32", r_p32),
        "f64": _compact_row("parity_c4096_f64", r_p64),
        "abs_diff_val_nll": abs(r_p32["val_nll"] - r_p64["val_nll"]),
        "abs_diff_test_nll": abs(r_p32["test_nll"] - r_p64["test_nll"]),
    }

    # ------------------------------------------------------------------
    # Step B: Stage 1 Batch-Size Debugging Ladder (16384 -> 256, N in {1, 16})
    # ------------------------------------------------------------------
    print("\n--- Step B: Stage 1 Batch-Size Ladder (16384 -> 4096 -> 1024 -> 256, N in {1, 16}) ---", flush=True)
    ladder_rows: List[Dict[str, Any]] = []
    ladder_full: Dict[str, Any] = {}
    res_b256_N16_h035: Optional[Dict[str, Any]] = None
    for bsz in (16384, 4096, 1024, 256):
        for n_p in (1, 16):
            tag = f"ladder_b{bsz}_N{n_p}"
            if bsz == 4096 and n_p == 16:
                res = r_p32  # reuse identical run!
            else:
                res = run_minibatch_stride(
                    ds, prior, d_blend,
                    MinibatchSTRIDEConfig(
                        n_particles=n_p, lam_over_n=lon, batch_ker=bsz, batch_tr=bsz,
                        s_it=2, n_epochs=n_epochs, h_ep=0.35, use_map_cv=False, fast_f32_particles=True, seed=seed,
                    ),
                    z_ref_full=z_ref, label=tag,
                )
            if bsz == 256 and n_p == 16:
                res_b256_N16_h035 = res
            ladder_rows.append(_compact_row(tag, res))
            ladder_full[tag] = _strip_arrays(res)

    # ------------------------------------------------------------------
    # Step C: Validation-Only h_ep Selection at c = b_tr = 256 (N = 16)
    # ------------------------------------------------------------------
    print("\n--- Step C: Validation-Only h_ep Sweep at c=b_tr=256 (N=16) ---", flush=True)
    h_grid = (0.15, 0.35, 0.60, 1.00)
    h_sweep_rows: List[Dict[str, Any]] = []
    h_sweep_full: Dict[str, Any] = {}
    best_h_ep = 0.35
    best_val_nll = float("inf")
    cached_b256_N16: Dict[float, Dict[str, Any]] = {}

    for h_val in h_grid:
        tag = f"hsweep_b256_N16_h{h_val:.2f}"
        if abs(h_val - 0.35) < 1e-9 and res_b256_N16_h035 is not None:
            res = res_b256_N16_h035
        else:
            res = run_minibatch_stride(
                ds, prior, d_blend,
                MinibatchSTRIDEConfig(
                    n_particles=16, lam_over_n=lon, batch_ker=256, batch_tr=256,
                    s_it=2, n_epochs=n_epochs, h_ep=h_val, use_map_cv=False, fast_f32_particles=True, seed=seed,
                ),
                z_ref_full=z_ref, label=tag,
            )
        cached_b256_N16[h_val] = res
        h_sweep_rows.append(_compact_row(tag, res))
        h_sweep_full[tag] = _strip_arrays(res)
        if res["val_nll"] < best_val_nll:
            best_val_nll = res["val_nll"]
            best_h_ep = h_val

    print(f"[VAL-SELECTED] best h_ep* = {best_h_ep:.2f} (val_nll={best_val_nll:.5f})", flush=True)

    # Save ladder JSON & CSV
    ladder_payload = {
        "seed": seed,
        "lam_mode": lam_mode,
        "lam_over_n": lon,
        "full_batch_ref": ref_info,
        "f32_vs_f64_parity": parity_info,
        "best_h_ep_val_selected": best_h_ep,
        "ladder_summary": ladder_rows,
        "h_sweep_summary": h_sweep_rows,
        "ladder_runs": ladder_full,
        "h_sweep_runs": h_sweep_full,
    }
    (odir / f"mb_ladder_seed{seed}.json").write_text(json.dumps(ladder_payload, indent=2))
    with (odir / f"mb_ladder_seed{seed}.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(ladder_rows[0].keys()))
        w.writeheader()
        for r in ladder_rows + h_sweep_rows:
            w.writerow(r)

    # ------------------------------------------------------------------
    # Step D: Seed-0 Main b=256 Comparison for N in {1, 4, 16} at h_ep*
    # ------------------------------------------------------------------
    print(f"\n--- Step D: Seed-{seed} Main b=256 Comparison (N in {{1, 4, 16}}, h_ep*={best_h_ep:.2f}) ---", flush=True)
    main_rows: List[Dict[str, Any]] = []
    for n_p in (1, 4, 16):
        tag = f"mb_stride_b256_N{n_p}"
        if n_p == 16 and best_h_ep in cached_b256_N16:
            res = cached_b256_N16[best_h_ep]
        else:
            res = run_minibatch_stride(
                ds, prior, d_blend,
                MinibatchSTRIDEConfig(
                    n_particles=n_p, lam_over_n=lon, batch_ker=256, batch_tr=256,
                    s_it=2, n_epochs=n_epochs, h_ep=best_h_ep, use_map_cv=False, fast_f32_particles=True, seed=seed,
                ),
                z_ref_full=z_ref, label=tag,
            )
        main_rows.append(_compact_row(tag, res))
        (s_odir / f"{tag}.json").write_text(json.dumps(_strip_arrays(res), indent=2))
        _save_trace_csv(res["trace"], s_odir / f"{tag}_trace.csv")
        np.savez_compressed(
            s_odir / f"{tag}_outputs.npz",
            z_bar=res["z_bar"],
            z_final=res["z_final"],
            P_val=res["P_val"],
            P_test=res["P_test"],
            bank_a=res["final_bank"][0],
            bank_b=res["final_bank"][1],
            bank_U=res["final_bank"][2],
            bank_V=res["final_bank"][3],
        )

    # ------------------------------------------------------------------
    # Step E: Stage 3 Theory Ablations on Seed 0 (c = b_tr = 256, N = 16)
    # ------------------------------------------------------------------
    print(f"\n--- Step E: Stage 3 Theory Ablations (seed={seed}, c=b_tr=256, N=16, h_ep*={best_h_ep:.2f}) ---", flush=True)
    ablation_rows: List[Dict[str, Any]] = []
    ablation_runs: Dict[str, Any] = {}

    # Baseline (B_perp_C, no CV, s_it=2, h_ep*)
    base_res = cached_b256_N16[best_h_ep]
    ablation_rows.append(_compact_row("abl_base_indep_nocv_sit2", base_res))
    ablation_runs["abl_base_indep_nocv_sit2"] = _strip_arrays(base_res)

    abl_specs = [
        # 1. Prop. H.2: Shared single batch B_t = C_t
        (
            "abl_shared_batch_BeqC",
            MinibatchSTRIDEConfig(
                n_particles=16, lam_over_n=lon, batch_ker=256, batch_tr=256,
                s_it=2, n_epochs=n_epochs, h_ep=best_h_ep, use_map_cv=False,
                shared_batch_ablation=True, fast_f32_particles=True, seed=seed,
            ),
        ),
        # 2a. Static raw MAP CV (from original spec)
        (
            "abl_map_cv_raw",
            MinibatchSTRIDEConfig(
                n_particles=16, lam_over_n=lon, batch_ker=256, batch_tr=256,
                s_it=2, n_epochs=n_epochs, h_ep=best_h_ep, use_map_cv=True,
                map_cv_mode="raw", map_cv_alpha=1.0, fast_f32_particles=True, seed=seed,
            ),
        ),
        # 2b. O(2)-Procrustes shrunk MAP CV (alpha=0.4)
        (
            "abl_map_cv_procrustes_a04",
            MinibatchSTRIDEConfig(
                n_particles=16, lam_over_n=lon, batch_ker=256, batch_tr=256,
                s_it=2, n_epochs=n_epochs, h_ep=best_h_ep, use_map_cv=True,
                map_cv_mode="procrustes_o2", map_cv_alpha=0.4, fast_f32_particles=True, seed=seed,
            ),
        ),
        # 3a. s_it = 1 at matched 360 total data passes (E_tr = 180)
        (
            "abl_sit1_matched360",
            MinibatchSTRIDEConfig(
                n_particles=16, lam_over_n=lon, batch_ker=256, batch_tr=256,
                s_it=1, n_epochs=int(round(n_epochs * 3 / 2)), h_ep=best_h_ep,
                use_map_cv=False, fast_f32_particles=True,
                eval_milestones=(1, 4, 12, 24, 48, 90, 120, 150, int(round(n_epochs * 3 / 2))),
                seed=seed,
            ),
        ),
        # 3b. s_it = 4 at matched 360 total data passes (E_tr = 72)
        (
            "abl_sit4_matched360",
            MinibatchSTRIDEConfig(
                n_particles=16, lam_over_n=lon, batch_ker=256, batch_tr=256,
                s_it=4, n_epochs=int(round(n_epochs * 3 / 5)), h_ep=best_h_ep,
                use_map_cv=False, fast_f32_particles=True,
                eval_milestones=(1, 4, 12, 24, 36, 48, 60, int(round(n_epochs * 3 / 5))),
                seed=seed,
            ),
        ),
    ]

    for tag, cfg in abl_specs:
        res = run_minibatch_stride(
            ds, prior, d_blend, cfg,
            theta_map=th_map if cfg.use_map_cv else None,
            z_ref_full=z_ref, label=tag,
        )
        ablation_rows.append(_compact_row(tag, res))
        ablation_runs[tag] = _strip_arrays(res)

    # ------------------------------------------------------------------
    # Step F: Horizon Probes (E=240 at N=16, E=360 at N=1)
    # ------------------------------------------------------------------
    print(f"\n--- Step F: Longer-Horizon Probes at c=b_tr=256 (h_ep*={best_h_ep:.2f}) ---", flush=True)
    horizon_rows: List[Dict[str, Any]] = []
    horizon_runs: Dict[str, Any] = {}
    for tag, n_p, n_ep, ms in [
        ("horizon_b256_N16_E240", 16, 240, (1, 4, 12, 24, 60, 120, 160, 200, 240)),
        ("horizon_b256_N1_E360", 1, 360, (1, 8, 24, 60, 120, 180, 240, 300, 360)),
    ]:
        res = run_minibatch_stride(
            ds, prior, d_blend,
            MinibatchSTRIDEConfig(
                n_particles=n_p, lam_over_n=lon, batch_ker=256, batch_tr=256,
                s_it=2, n_epochs=n_ep, h_ep=best_h_ep, use_map_cv=False,
                fast_f32_particles=True, eval_milestones=ms, seed=seed,
            ),
            z_ref_full=z_ref, label=tag,
        )
        horizon_rows.append(_compact_row(tag, res))
        horizon_runs[tag] = _strip_arrays(res)
        (s_odir / f"{tag}.json").write_text(json.dumps(_strip_arrays(res), indent=2))
        _save_trace_csv(res["trace"], s_odir / f"{tag}_trace.csv")

    abl_payload = {
        "seed": seed,
        "lam_mode": lam_mode,
        "lam_over_n": lon,
        "best_h_ep": best_h_ep,
        "full_batch_ref": ref_info,
        "main_b256_summary": main_rows,
        "ablation_summary": ablation_rows,
        "horizon_summary": horizon_rows,
        "ablation_runs": ablation_runs,
        "horizon_runs": horizon_runs,
    }
    (odir / f"mb_theory_ablations_seed{seed}.json").write_text(json.dumps(abl_payload, indent=2))

    # Print clean final pilot summary table
    print("\n================ SEED-0 PILOT SUMMARY ================", flush=True)
    print(f"Total pilot wall time: {time.perf_counter() - t_all:.1f}s | lam/n={lon:.6f} | best h_ep*={best_h_ep:.2f}")
    print("\nFull-batch STRIDE references:")
    for k, v in ref_info.items():
        print(f"  {k:20s} | val={v['val_nll']:.5f} test={v['test_nll']:.5f} rps={v['rps']:.5f} cov80={v['cov80_all']:.4f} ece={v['ece_rpit']:.5f} wall={v['wall_seconds']:.1f}s")
    print("\nMain b=256 endpoints (h_ep*):")
    for r in main_rows:
        print(f"  {r['tag']:26s} | val={r['val_nll']:.5f} test={r['test_nll']:.5f} rps={r['rps']:.5f} cov80={r['cov80_all']:.4f} ece={r['ece_rpit']:.5f} D_L={r['dl_vs_full']:.5f} wall={r['wall_seconds']:.1f}s")
    print("\nStage 1 Ladder & h_ep sweep:")
    for r in ladder_rows + h_sweep_rows:
        print(f"  {r['tag']:26s} | val={r['val_nll']:.5f} test={r['test_nll']:.5f} D_L={r['dl_vs_full']:.5f} drift={r['drift_dl']:.2e} wall={r['wall_seconds']:.1f}s")
    print("\nStage 3 Theory Ablations:")
    for r in ablation_rows:
        print(f"  {r['tag']:26s} | val={r['val_nll']:.5f} test={r['test_nll']:.5f} D_L={r['dl_vs_full']:.5f} cov80={r['cov80_all']:.4f} passes={r['data_passes']:.0f} wall={r['wall_seconds']:.1f}s")
    print("\nLonger-Horizon Probes:")
    for r in horizon_rows:
        print(f"  {r['tag']:26s} | val={r['val_nll']:.5f} test={r['test_nll']:.5f} rps={r['rps']:.5f} cov80={r['cov80_all']:.4f} D_L={r['dl_vs_full']:.5f} passes={r['data_passes']:.0f} wall={r['wall_seconds']:.1f}s")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--stage", choices=["bench_speed", "pilot_s0"], default="pilot_s0")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--lam-mode", choices=["pac", "lam1"], default="pac")
    p.add_argument("--n-epochs", type=int, default=120)
    args = p.parse_args()

    if args.stage == "bench_speed":
        stage_bench_speed(args.seed, args.lam_mode)
    else:
        stage_pilot_s0(args.seed, args.lam_mode, n_epochs=args.n_epochs)


if __name__ == "__main__":
    main()
