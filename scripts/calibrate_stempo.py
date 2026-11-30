"""STEMPO Real-Data Calibration & Geometry/Prior Diagnostic Script (M = 64, Seed 0).

Checks:
  1. Fan-beam orientation sign (+1 vs -1) via held-out static MAP residual (Spec §4.2).
  2. mu0 calibration & air-ray residuals under sigma_prior = 0.65 vs 1.0, and linear vs linear_signed.
  3. Frozen sigma via Bayes-LearnSigma on static training directions at M = 64 (Spec §4.3).
  4. Static control gate check (Bayes vs EFP-GHMC at M = 64, n = 2,170).
  5. Dynamic lambda validation on the 5 held-out validation directions (n = 17,360 and smaller-n).
"""

from __future__ import annotations

import json
from pathlib import Path
import time

import pro_efp.config  # noqa: F401
import numpy as np

from pro_efp.tomography.eval import evaluate_mixture_predictions
from pro_efp.tomography.kernels import (
    run_bayes_inf_ghmc,
    run_bayes_learn_sigma,
    run_efp_ghmc,
)
from pro_efp.tomography.model import build_subspace_precond, fit_bayes_map
from pro_efp.tomography.stempo import (
    STEMPO_TRAIN_DIR_IDXS,
    build_stempo_dataset,
    build_stempo_model,
    compute_stempo_mu0,
    load_stempo_raw,
)


def main():
    t0 = time.perf_counter()
    raw = load_stempo_raw("data/stempo")
    out_dir = Path("results/stempo_m64")
    out_dir.mkdir(parents=True, exist_ok=True)
    diag = {}

    # 1. Orientation sign check on static scan (Spec §4.2)
    print("=== 1. STEMPO Orientation Sign Check (Static M=64 MAP) ===", flush=True)
    sign_results = {}
    for sign in (-1.0, +1.0):
        mu0 = compute_stempo_mu0(raw, angle_sign=sign, train_dir_idxs=STEMPO_TRAIN_DIR_IDXS)
        spec_st = build_stempo_dataset(raw, mode="static", sigma=0.02, mu0=mu0, angle_sign=sign)
        model_st = build_stempo_model(spec_st, M=64, sigma_prior=0.65, forward_mode="linear")
        z_map = fit_bayes_map(model_st, maxiter=250)
        f_tr = np.asarray(model_st.forward_from_zeta(z_map, split="train"), dtype=np.float64)
        f_va = np.asarray(model_st.forward_from_zeta(z_map, split="val"), dtype=np.float64)
        f_te = np.asarray(model_st.forward_from_zeta(z_map, split="test"), dtype=np.float64)
        y_tr = spec_st.dataset.y_train[0]
        y_va = spec_st.dataset.y_val[0]
        y_te = spec_st.dataset.y_test[0]
        rmse_tr = float(np.sqrt(np.mean((y_tr - f_tr) ** 2)))
        rmse_va = float(np.sqrt(np.mean((y_va - f_va) ** 2)))
        rmse_te = float(np.sqrt(np.mean((y_te - f_te) ** 2)))
        air = y_te < 0.05
        rmse_air = float(np.sqrt(np.mean((y_te[air] - f_te[air]) ** 2)))
        rmse_obj = float(np.sqrt(np.mean((y_te[~air] - f_te[~air]) ** 2)))
        th_map = np.asarray(model_st.zeta_to_theta(z_map), dtype=np.float64)
        sign_results[str(sign)] = {
            "sign": sign,
            "mu0": mu0,
            "rmse_train": rmse_tr,
            "rmse_val": rmse_va,
            "rmse_test": rmse_te,
            "rmse_test_air": rmse_air,
            "rmse_test_obj": rmse_obj,
            "theta_min": float(th_map.min()),
            "theta_max": float(th_map.max()),
        }
        print(
            f"  sign={sign:+.0f} | mu0={mu0:.6f} | RMSE tr={rmse_tr:.5f} va={rmse_va:.5f} te={rmse_te:.5f} "
            f"(air={rmse_air:.5f}, obj={rmse_obj:.5f}) | theta in [{th_map.min():.2f}, {th_map.max():.2f}]",
            flush=True,
        )

    best_sign = -1.0 if sign_results["-1.0"]["rmse_val"] <= sign_results["1.0"]["rmse_val"] else +1.0
    best_mu0 = sign_results[str(best_sign)]["mu0"]
    diag["orientation_check"] = sign_results
    diag["best_sign"] = best_sign
    diag["mu0"] = best_mu0
    print(f"  -> Selected angle_sign={best_sign:+.0f}, mu0={best_mu0:.6f} mm^-1", flush=True)

    # Also inspect sigma_prior = 1.0 and linear_signed on static MAP (diagnostic only)
    print("\n=== 2. Prior-Scale & Linear-Signed Static MAP Check ===", flush=True)
    spec_st = build_stempo_dataset(raw, mode="static", sigma=0.02, mu0=best_mu0, angle_sign=best_sign)
    for sp_val, fmode in [(0.65, "linear"), (1.0, "linear"), (1.5, "linear"), (0.65, "linear_signed")]:
        m_chk = build_stempo_model(spec_st, M=64, sigma_prior=sp_val, forward_mode=fmode)
        zm = fit_bayes_map(m_chk, maxiter=250)
        fv = np.asarray(m_chk.forward_from_zeta(zm, split="val"), dtype=np.float64)
        ft = np.asarray(m_chk.forward_from_zeta(zm, split="test"), dtype=np.float64)
        yv, yt = spec_st.dataset.y_val[0], spec_st.dataset.y_test[0]
        air = yt < 0.05
        print(
            f"  sigma_prior={sp_val:.2f} mode={fmode:13s} | RMSE va={np.sqrt(np.mean((yv-fv)**2)):.5f} "
            f"te={np.sqrt(np.mean((yt-ft)**2)):.5f} (air={np.sqrt(np.mean((yt[air]-ft[air])**2)):.5f}, "
            f"obj={np.sqrt(np.mean((yt[~air]-ft[~air])**2)):.5f})",
            flush=True,
        )

    # 3. Calibrate frozen sigma via Bayes-LearnSigma on static training directions at M=64 (Spec §4.3)
    print("\n=== 3. Frozen Sigma Calibration via Bayes-LearnSigma (Static M=64) ===", flush=True)
    # Initial guess sigma0 = static MAP val RMSE for good preconditioner scaling
    sig_init = max(0.01, sign_results[str(best_sign)]["rmse_val"])
    spec_cal = build_stempo_dataset(raw, mode="static", sigma=sig_init, mu0=best_mu0, angle_sign=best_sign)
    model_cal = build_stempo_model(spec_cal, M=64, sigma_prior=0.65, forward_mode="linear")
    pc_cal = build_subspace_precond(model_cal, K_max=28, max_rank=256, eig_thresh=0.25)
    r_bls = run_bayes_learn_sigma(model_cal, pc_cal, n_chains=8, n_warmup=1500, n_keep=2000, seed=0)
    sigma_frozen = float(np.mean(r_bls.sigma_draws))
    sigma_sd = float(np.std(r_bls.sigma_draws))
    diag["sigma_frozen"] = sigma_frozen
    diag["sigma_post_sd"] = sigma_sd
    diag["sigma_rhat"] = r_bls.rhat_logp
    print(
        f"  Bayes-LearnSigma static M=64: sigma_mean={sigma_frozen:.5f} +/- {sigma_sd:.5f} "
        f"(rhat={r_bls.rhat_logp:.3f}, wall={r_bls.wall_time:.1f}s)",
        flush=True,
    )

    # 4. Static Control Gate Check (Bayes vs EFP-GHMC at frozen sigma)
    print(f"\n=== 4. Static Control Gate Check (M=64, n=2,170, sigma={sigma_frozen:.5f}) ===", flush=True)
    spec_st_f = build_stempo_dataset(raw, mode="static", sigma=sigma_frozen, mu0=best_mu0, angle_sign=best_sign)
    m_st_f = build_stempo_model(spec_st_f, M=64, sigma_prior=0.65, forward_mode="linear")
    pc_st_f = build_subspace_precond(m_st_f, K_max=28, max_rank=256, eig_thresh=0.25)
    r_b_st = run_bayes_inf_ghmc(m_st_f, pc_st_f, lam_scale=1.0, n_chains=8, n_warmup=1500, n_keep=2000, seed=0)
    ev_b_st = evaluate_mixture_predictions(spec_st_f.dataset.y_test, r_b_st.f_test_draws, r_b_st.sigma_draws, method="Bayes")
    r_e_st = run_efp_ghmc(
        m_st_f, pc_st_f, N=8, T=10000, lam=float(m_st_f.n_train), gain_c=0.5, gain_beta=0.75, seed=10
    )
    ev_e_st = evaluate_mixture_predictions(spec_st_f.dataset.y_test, r_e_st.f_test_draws, r_e_st.sigma_draws, method="EFP(N=8)")
    diag["static_control_m64"] = {
        "Bayes_nll": ev_b_st.nll,
        "Bayes_ece": ev_b_st.ece_pit,
        "Bayes_rhat": r_b_st.rhat_logp,
        "EFP_N8_nll": ev_e_st.nll,
        "EFP_N8_ece": ev_e_st.ece_pit,
    }
    print(
        f"  Static M=64: Bayes NLL={ev_b_st.nll:.4f} (ECE={ev_b_st.ece_pit:.4f}, rhat={r_b_st.rhat_logp:.3f}) | "
        f"EFP(N=8) NLL={ev_e_st.nll:.4f} (ECE={ev_e_st.ece_pit:.4f})",
        flush=True,
    )

    # 5. Dynamic STEMPO Quick Lambda Validation (Full n=17,360 and Small-n sparse directions / endpoint rotations)
    print(f"\n=== 5. Dynamic STEMPO Lambda Validation (M=64, sigma={sigma_frozen:.5f}) ===", flush=True)
    spec_dyn = build_stempo_dataset(raw, mode="dynamic", sigma=sigma_frozen, mu0=best_mu0, angle_sign=best_sign)
    m_dyn = build_stempo_model(spec_dyn, M=64, sigma_prior=0.65, forward_mode="linear")
    pc_dyn = build_subspace_precond(m_dyn, K_max=28, max_rank=256, eig_thresh=0.25)
    print(f"  Dynamic M=64: n_train={spec_dyn.dataset.n_train:,}, Precond rank={pc_dyn.Q.shape[1]}, max_eig={float(pc_dyn.eigvals.max()):.1f}", flush=True)

    r_b_dyn = run_bayes_inf_ghmc(m_dyn, pc_dyn, lam_scale=1.0, n_chains=8, n_warmup=1200, n_keep=1500, seed=0)
    ev_b_val = evaluate_mixture_predictions(spec_dyn.dataset.y_val, r_b_dyn.f_val_draws, r_b_dyn.sigma_draws)
    ev_b_te = evaluate_mixture_predictions(spec_dyn.dataset.y_test, r_b_dyn.f_test_draws, r_b_dyn.sigma_draws)
    print(f"  [Dynamic Bayes] val NLL={ev_b_val.nll:.4f} | test NLL={ev_b_te.nll:.4f} (bnd={ev_b_te.nll_boundary:.4f}, HPD90={ev_b_te.cov90_hpd_all:.3f})", flush=True)

    lam_grid = [m_dyn.n_train / 16.0, m_dyn.n_train / 8.0, m_dyn.n_train / 4.0, m_dyn.n_train / 2.0, float(m_dyn.n_train)]
    lam_records = []
    for idx_l, lam_v in enumerate(lam_grid):
        r_e = run_efp_ghmc(
            m_dyn, pc_dyn, N=16, T=12000, lam=lam_v, gain_c=0.5, gain_beta=0.75, seed=20 + idx_l
        )
        ev_v = evaluate_mixture_predictions(spec_dyn.dataset.y_val, r_e.f_val_draws, r_e.sigma_draws)
        ev_t = evaluate_mixture_predictions(spec_dyn.dataset.y_test, r_e.f_test_draws, r_e.sigma_draws)
        lam_records.append(
            {
                "lam": lam_v,
                "lam_over_n": lam_v / m_dyn.n_train,
                "val_nll": ev_v.nll,
                "test_nll": ev_t.nll,
                "test_nll_bnd": ev_t.nll_boundary,
                "delta": r_e.delta_frozen,
                "min_z": r_e.min_z_bar,
                "wall_s": r_e.wall_time,
            }
        )
        print(
            f"  [EFP N=16 lam={lam_v:7.1f} ({lam_v/m_dyn.n_train:.4f}n)] val={ev_v.nll:.4f} | test={ev_t.nll:.4f} "
            f"(bnd={ev_t.nll_boundary:.4f}) d={r_e.delta_frozen:.3f} min_z={r_e.min_z_bar:.2e} ({r_e.wall_time:.1f}s)",
            flush=True,
        )

    diag["dynamic_bayes_quick"] = {"val_nll": ev_b_val.nll, "test_nll": ev_b_te.nll, "test_nll_bnd": ev_b_te.nll_boundary}
    diag["dynamic_lam_validation"] = lam_records
    diag["total_wall_s"] = time.perf_counter() - t0
    (out_dir / "stempo_calibration.json").write_text(json.dumps(diag, indent=2))
    print(f"\nCalibration complete in {diag['total_wall_s']:.1f}s -> {out_dir / 'stempo_calibration.json'}", flush=True)


if __name__ == "__main__":
    main()
