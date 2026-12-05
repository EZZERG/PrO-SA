"""Exactness & regression tests for roll-call Adaptive-Ladder DEO-NRPT-GHMC (`PT-EFP`),
plain `EFP-GHMC`, and commit `e6591b1` N=1 XLA optimization barrier.
"""

from __future__ import annotations

import math
import pro_efp.config  # noqa: F401
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import pytest

from pro_efp.rollcall.data import RollcallDataset
from pro_efp.rollcall.efp_block import _eval_split_with_inv_z
from pro_efp.rollcall.pt_efp import (
    RollcallEFPGHMCConfig,
    RollcallPTEFPConfig,
    _eval_tilt_and_grad_zeta,
    bregman_d_l,
    build_rollcall_diag_precond,
    inf_ghmc_step_rollcall,
    run_rollcall_efp_ghmc,
    run_rollcall_pt_efp_ghmc,
)


def _make_toy_dataset(I: int = 6, J: int = 10, seed: int = 0) -> RollcallDataset:
    rng = np.random.default_rng(seed)
    x_true = rng.normal(size=I)
    b_true = rng.normal(size=J)
    a_true = rng.normal(scale=0.5, size=J)
    probs = 0.5 * (1.0 + np.tanh(0.8 * (x_true[:, None] * b_true[None, :] - a_true[None, :])))
    y_full = (rng.uniform(size=(I, J)) < probs).astype(np.int8)

    mask_tr = rng.uniform(size=(I, J)) < 0.8
    # Guarantee every legislator and item has >=1 train & overall >=1 test
    mask_tr[:, 0] = True
    mask_tr[0, :] = True
    mask_tr[-1, -1] = False
    mask_te = ~mask_tr

    ti, tj = np.where(mask_tr)
    ei, ej = np.where(mask_te)
    ty = y_full[ti, tj]
    ey = y_full[ei, ej]
    ts = 2.0 * ty.astype(np.float64) - 1.0
    s_mat = np.zeros((I, J), dtype=np.float64)
    s_mat[ti, tj] = ts
    y_mat = np.zeros((I, J), dtype=np.float64)
    y_mat[ti, tj] = ty.astype(np.float64)

    return RollcallDataset(
        chamber="Senate",
        congress=106,
        seed=seed,
        I=I,
        J=J,
        n_obs=I * J,
        n_train=len(ti),
        n_test=len(ei),
        icpsr_ids=np.arange(I, dtype=np.int64),
        rollnumbers=np.arange(J, dtype=np.int64),
        y_full=y_full,
        train_mask=mask_tr,
        test_mask=mask_te,
        s_train_mat=s_mat,
        y_train_mat=y_mat,
        train_i=ti.astype(np.int32),
        train_j=tj.astype(np.int32),
        train_y=ty,
        train_s=ts,
        test_i=ei.astype(np.int32),
        test_j=ej.astype(np.int32),
        test_y=ey,
        dw_prob_cast_test=np.full(len(ei), 0.5, dtype=np.float64),
        dw_n_zero_cast_test=0,
        dw_n_hundred_cast_test=0,
        filter_stats={},
    )


def test_tilt_grad_and_n1_barrier_exactness() -> None:
    """Verify analytic tilt gradient matches JAX autodiff and N=1 barrier is bit-for-bit identical."""
    I, J = 4, 6
    dim = I + 2 * J
    rng = np.random.default_rng(7)
    s_mat = jnp.asarray(rng.choice([-1.0, 1.0], size=(I, J)), dtype=jnp.float64)
    inv_z = jnp.asarray(rng.uniform(0.5, 4.0, size=(I, J)), dtype=jnp.float64)
    prior_std = jnp.asarray(np.concatenate([np.ones(I), np.full(2 * J, 2.0)]), dtype=jnp.float64)
    prior_prec = 1.0 / (prior_std * prior_std)
    zeta = jnp.asarray(rng.normal(size=(dim,)), dtype=jnp.float64)

    def _psi_only(z):
        psi, _, _ = _eval_tilt_and_grad_zeta(z, I, J, s_mat, inv_z, prior_std, use_barrier=False)
        return psi

    g_ad = jax.grad(_psi_only)(zeta)
    psi_f, g_f, _ = _eval_tilt_and_grad_zeta(zeta, I, J, s_mat, inv_z, prior_std, use_barrier=False)
    psi_t, g_t, _ = _eval_tilt_and_grad_zeta(zeta, I, J, s_mat, inv_z, prior_std, use_barrier=True)

    assert float(jnp.max(jnp.abs(g_ad - g_f))) < 1e-13
    assert float(jnp.abs(psi_f - psi_t)) == 0.0
    assert float(jnp.max(jnp.abs(g_f - g_t))) < 1e-14

    # Also verify efp_block._eval_split_with_inv_z barrier equivalence
    th = prior_std * zeta
    r0 = _eval_split_with_inv_z(th, I, J, s_mat, inv_z, prior_prec, use_barrier=False)
    r1 = _eval_split_with_inv_z(th, I, J, s_mat, inv_z, prior_prec, use_barrier=True)
    assert float(jnp.abs(r0[0] - r1[0])) == 0.0
    assert float(jnp.max(jnp.abs(r0[2] - r1[2]))) < 1e-14


def test_inf_ghmc_exact_detailed_balance_vs_importance_sampling() -> None:
    """Validate exact detailed balance of exact-prior-split diagonal inf-GHMC with
    non-trivial omega_k (including >1 and <1), step_jitter=0.15, and gamma_mom=0.0
    on a toy multimodal probit PrO target (I=2, J=2, dim=6) against 2M-sample IS.
    """
    I, J = 2, 2
    dim = I + 2 * J
    s_mat = jnp.asarray([[1.0, -1.0], [-1.0, 1.0]], dtype=jnp.float64)
    inv_z = jnp.asarray([[2.5, 1.8], [2.1, 3.0]], dtype=jnp.float64)
    prior_std = jnp.ones((dim,), dtype=jnp.float64)
    tau = jnp.float64(0.85)
    # Deliberately test heterogeneous omega_k spanning both < 1 and > 1!
    omega = jnp.asarray([0.45, 1.35, 0.70, 0.55, 1.20, 0.80], dtype=jnp.float64)

    # 2,000,000-draw Importance Sampling ground truth from exact prior N(0, I_6)
    rng = np.random.default_rng(123)
    n_is = 2_000_000
    z_is = rng.normal(size=(n_is, dim))
    x_is, b_is, a_is = z_is[:, :I], z_is[:, I : I + J], z_is[:, I + J :]
    m_is = x_is[:, :, None] * b_is[:, None, :] - a_is[:, None, :]
    from scipy.special import ndtr
    p_is = ndtr(np.asarray(s_mat)[None, :, :] * m_is)
    logw = float(tau) * np.sum(p_is * np.asarray(inv_z)[None, :, :], axis=(1, 2))
    logw -= np.max(logw)
    w = np.exp(logw)
    w /= np.sum(w)
    moments_true = np.array([
        np.sum(w * (x_is[:, 0] ** 2)),
        np.sum(w * (x_is[:, 1] ** 2)),
        np.sum(w * (b_is[:, 0] ** 2)),
        np.sum(w * (a_is[:, 0] ** 2)),
        np.sum(w * a_is[:, 0]),
        np.sum(w * (x_is[:, 0] * b_is[:, 0])),
    ])

    # Run 64 parallel chains of inf_ghmc_step_rollcall for 2,500 steps (discard 500)
    K = 64
    delta = jnp.float64(0.55)

    @jax.jit
    def run_chains(z0, p0, key):
        def step_one(carry, idx):
            z, p = carry
            ks = jr.split(jr.fold_in(key, idx), K)
            zn, pn, _, _, ap = jax.vmap(
                lambda zi, pi, ki: inf_ghmc_step_rollcall(
                    zi, pi, I, J, s_mat, inv_z, prior_std, tau, delta, omega, ki,
                    l_lf=5, gamma_mom=0.0, step_jitter=0.15, use_barrier=False,
                )
            )(z, p, ks)
            return (zn, pn), (zn, jnp.mean(ap))

        _, (zs, aps) = jax.lax.scan(step_one, (z0, p0), jnp.arange(2500))
        return zs[500:], jnp.mean(aps)

    key = jr.PRNGKey(2026)
    z0 = jr.normal(jr.PRNGKey(1), shape=(K, dim), dtype=jnp.float64)
    p0 = jr.normal(jr.PRNGKey(2), shape=(K, dim), dtype=jnp.float64)
    samples, mean_acc = run_chains(z0, p0, key)
    s_np = np.asarray(samples, dtype=np.float64).reshape((-1, dim))
    moments_mcmc = np.array([
        np.mean(s_np[:, 0] ** 2),
        np.mean(s_np[:, 1] ** 2),
        np.mean(s_np[:, I] ** 2),
        np.mean(s_np[:, I + J] ** 2),
        np.mean(s_np[:, I + J]),
        np.mean(s_np[:, 0] * s_np[:, I]),
    ])
    max_abs_err = float(np.max(np.abs(moments_mcmc - moments_true)))
    assert float(mean_acc) > 0.60
    assert max_abs_err < 0.025, f"MCMC={moments_mcmc} vs IS={moments_true}, max_err={max_abs_err}"


def test_pt_efp_and_efp_ghmc_smoke() -> None:
    """End-to-end smoke test for PT-EFP (N_cold=1 & 2, prior & bayes init) and plain EFP-GHMC."""
    ds = _make_toy_dataset(I=6, J=10, seed=0)
    rng = np.random.default_rng(1)
    bayes_draws = (
        rng.normal(size=(16, ds.I)),
        rng.normal(size=(16, ds.J)),
        rng.normal(size=(16, ds.J)),
    )
    d_pc = build_rollcall_diag_precond(ds, ref_draws=bayes_draws, item_prec=1.0, n_prior_mc=8)
    assert d_pc.shape == (ds.I + 2 * ds.J,)
    assert np.all(d_pc >= 0.0)

    res_pt1 = run_rollcall_pt_efp_ghmc(
        ds, d_pc, bayes_init_draws=bayes_draws,
        config=RollcallPTEFPConfig(
            n_cold=1, n_rungs=8, n_iters=200, n_inner=1, l_lf=3,
            chunk_size=50, log_every=200, init_mode="prior", seed=0,
        ),
    )
    assert np.all(np.isfinite(res_pt1["z_bar_obs"]))
    assert res_pt1["z_bar_min"] > 0.0
    assert res_pt1["drift_DL"] >= 0.0

    res_pt2 = run_rollcall_pt_efp_ghmc(
        ds, d_pc, bayes_init_draws=bayes_draws,
        config=RollcallPTEFPConfig(
            n_cold=2, n_rungs=8, n_iters=200, n_inner=1, l_lf=3,
            chunk_size=50, log_every=200, init_mode="bayes", ladder_block=1, seed=1,
        ),
    )
    assert np.all(np.isfinite(res_pt2["z_bar_obs"]))
    assert bregman_d_l(res_pt1["z_bar_obs"], res_pt2["z_bar_obs"]) >= 0.0

    res_plain = run_rollcall_efp_ghmc(
        ds, d_pc, bayes_init_draws=bayes_draws,
        config=RollcallEFPGHMCConfig(
            n_particles=1, n_iters=200, l_lf=3, n_inner=1,
            chunk_size=50, log_every=200, use_n1_barrier=True, seed=2,
        ),
    )
    assert res_plain["use_n1_barrier"] is True
    assert np.all(np.isfinite(res_plain["z_bar_obs"]))
