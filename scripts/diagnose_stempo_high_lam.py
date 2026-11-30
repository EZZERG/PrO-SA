"""Diagnose why EFP(N=8) had large G_split at lam = 4*sqrt(n) despite converged DEO-NRPT,
and test whether (A) damped SA gains + larger T and/or (B) adaptive-ladder PT-EFP
eliminates the fixed-point gap on Sparse (lam=231.9) and Full (lam=527.0) STEMPO.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import time

import pro_efp.config  # noqa: F401
import jax.numpy as jnp
import jax.random as jr
import numpy as np

from pro_efp.tomography.certify import bregman_d_l, certify_deo_nrpt
from pro_efp.tomography.eval import evaluate_mixture_predictions
from pro_efp.tomography.kernels import run_efp_ghmc, run_pt_efp_ghmc
from pro_efp.tomography.model import build_subspace_precond
from pro_efp.tomography.stempo import (
    STEMPO_TRAIN_DIR_IDXS,
    build_stempo_dataset,
    build_stempo_model,
    load_stempo_raw,
)


def inspect_regime(name: str, model, pc, ds, lam: float, n_rungs_cert: int):
    print(f"\n================ {name} (n={ds.n_train}, lam={lam:.2f}) ================", flush=True)
    # Prior baseline NLL
    z_pr = jr.normal(jr.PRNGKey(999), shape=(256, model.M, model.M))
    f_pr = np.asarray(model.forward_from_zeta(z_pr, split="test"))
    ev_pr0 = evaluate_mixture_predictions(ds.y_test, f_pr, np.full(256, model.sigma))
    print(f"  [Prior P0] NLL={ev_pr0.nll:+.4f} (bnd={ev_pr0.nll_boundary:+.4f})", flush=True)

    configs = [
        ("EFP_c0.5_T4k_N8", "efp", dict(N=8, T=4000, gain_c=0.5, gain_beta=0.75, gain_b=500.0, l_lf=5, gamma_mom=0.0, n_inner=4, step_jitter=0.15, post_ramp_adapt=True)),
        ("EFP_c0.1_T8k_N16", "efp", dict(N=16, T=8000, gain_c=0.1, gain_beta=0.75, gain_b=1000.0, l_lf=5, gamma_mom=0.0, n_inner=4, step_jitter=0.15, post_ramp_adapt=True)),
        ("PT_R16_c0.5_T3k", "pt", dict(n_cold=4, n_rungs=n_rungs_cert, T=3000, gain_c=0.5, gain_beta=0.75, gain_b=500.0, l_lf=5, gamma_mom=0.0, n_inner=4, step_jitter=0.15, adapt_ladder=True)),
        ("PT_R16_c0.15_T4k", "pt", dict(n_cold=4, n_rungs=n_rungs_cert, T=4000, gain_c=0.15, gain_beta=0.75, gain_b=500.0, l_lf=5, gamma_mom=0.0, n_inner=4, step_jitter=0.15, adapt_ladder=True)),
    ]

    for lbl, kind, kw in configs:
        if kind == "efp":
            r = run_efp_ghmc(model, pc, lam=lam, init_mode="prior", seed=10, **kw)
        else:
            r = run_pt_efp_ghmc(model, pc, lam=lam, init_mode="prior", seed=10, **kw)
        ev = evaluate_mixture_predictions(ds.y_test, r.f_test_draws, r.sigma_draws)

        # Compute cloud logq & psi on final particles under z_bar
        z_bank = r.bank_final
        psi_cloud = np.asarray(
            model.efp_tilt_only(
                jnp.asarray(z_bank, dtype=jnp.float64),
                jnp.asarray(r.z_bar, dtype=jnp.float64),
                lam,
                z_floor=1e-4,
            )
        )
        logp0_cloud = -0.5 * np.sum(z_bank * z_bank, axis=(-1, -2))
        logq_cloud = psi_cloud + logp0_cloud

        # Compare z_bar vs z_final (checks if z_t was still drifting/oscillating!)
        drift_dl = bregman_d_l(r.z_final, r.z_bar)
        z_min = float(np.min(r.z_bar))
        z_q01 = float(np.quantile(r.z_bar, 0.01))
        n_fl = int(r.n_floored_z_bar)

        cert = certify_deo_nrpt(
            model, pc, r.z_bar, lam=lam, n_ladders=4, n_rungs=n_rungs_cert,
            n_adapt=500, n_keep=1000, l_lf=5, gamma_mom=0.0, n_inner=4, step_jitter=0.15,
            seed=200, target_name=lbl,
        )
        ev_c = evaluate_mixture_predictions(ds.y_test, cert.f_test_draws, cert.sigma_draws)
        # Check mean_phi of cert vs z_bar: where is the mismatch coming from?
        ratio = np.maximum(cert.mu_hat, 1e-300) / np.maximum(r.z_bar, 1e-4)
        print(
            f"  [{lbl:18s}] cloudNLL={ev.nll:+.4f} (bnd={ev.nll_boundary:+.4f}) acc={r.accept_tail:.2f} sw={r.hop_imh_acc:.2f} "
            f"drift(z_last,z_bar)={drift_dl:.2e} z_min={z_min:.2e} q01={z_q01:.2e} nFl={n_fl} ({r.wall_time:.0f}s)\n"
            f"     cloud: mean_psi={np.mean(psi_cloud):+7.1f} mean_logq={np.mean(logq_cloud):+8.1f} | "
            f"NRPT: mean_logq={cert.mean_logq:+8.1f}±{cert.sd_logq:5.1f} ratio[q05,med,q95]=[{np.quantile(ratio,0.05):.2f},{np.median(ratio):.2f},{np.quantile(ratio,0.95):.2f}]\n"
            f"     NRPT({n_rungs_cert}r): G_spl={cert.gap_split:+.3e} (plg={cert.gap_plug:.3e}±{cert.jk_se:.1e}) "
            f"Rhat={cert.rhat_logq:.3f} R16={cert.max_rhat_16:.3f} ESS={cert.median_ess_16:5.1f} RTs={cert.total_round_trips:3d} "
            f"fNLL={ev_c.nll:+.4f} (bnd={ev_c.nll_boundary:+.4f}, ECE={ev_c.ece_pit:.4f})",
            flush=True,
        )


def main():
    out_dir = Path("results/stempo_m64")
    cal = json.loads((out_dir / "stempo_calibration.json").read_text())
    raw = load_stempo_raw("data/stempo")

    # 1. Sparse STEMPO at lam = 4*sqrt(n) = 231.9
    sparse_dirs = (0, 8, 16, 23, 31, 39)
    spec_sp = build_stempo_dataset(raw, mode="dynamic", sigma=cal["sigma_frozen"], mu0=cal["mu0"], angle_sign=cal["best_sign"], train_dir_idxs=sparse_dirs)
    m_sp = build_stempo_model(spec_sp, M=64, sigma_prior=0.65, forward_mode="linear")
    pc_sp = build_subspace_precond(m_sp, K_max=28, max_rank=256, eig_thresh=0.25, precond_mode="blended")
    inspect_regime("SPARSE STEMPO lam=4*sqrt(n)", m_sp, pc_sp, spec_sp.dataset, 4.0 * math.sqrt(spec_sp.dataset.n_train), n_rungs_cert=16)

    # 2. Full STEMPO at lam = 4*sqrt(n) = 527.0
    spec_fl = build_stempo_dataset(raw, mode="dynamic", sigma=cal["sigma_frozen"], mu0=cal["mu0"], angle_sign=cal["best_sign"], train_dir_idxs=STEMPO_TRAIN_DIR_IDXS)
    m_fl = build_stempo_model(spec_fl, M=64, sigma_prior=0.65, forward_mode="linear", fast_f32_ops=True)
    pc_fl = build_subspace_precond(m_fl, K_max=28, max_rank=256, eig_thresh=0.25, precond_mode="blended")
    inspect_regime("FULL STEMPO lam=4*sqrt(n)", m_fl, pc_fl, spec_fl.dataset, 4.0 * math.sqrt(spec_fl.dataset.n_train), n_rungs_cert=24)


if __name__ == "__main__":
    main()
