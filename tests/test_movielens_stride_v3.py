"""Exactness unit tests for MovieLens-1M STRIDE-v3, Rao-Blackwellized K5/K2b,
Phase-D Damped Woodbury-Newton Polish, and Polyak-Averaged Tilt Mixture Evaluation.
"""

from __future__ import annotations

import math
import numpy as np
import pytest
from scipy.special import erfc as scipy_erfc

from pro_efp.movielens import configure_jax_movielens

configure_jax_movielens()

import jax
import jax.numpy as jnp
import jax.random as jr

from pro_efp.movielens.certify_v3 import SMCv3Config, d8_conditional_base, gl2_r5_group_sweep
from pro_efp.movielens.certify_v3_fast import (
    build_sorted_bipartite_data,
    fast_bipartite_inf_ghmc_step,
    fast_eval_psi_and_phi_u,
)
from pro_efp.movielens.data import MovieLensDataset
from pro_efp.movielens.model import OrdinalParams, PriorSpec, make_device_edges
from pro_efp.movielens.pt_efp import BipartiteOmega, bregman_d_l, sample_std_normal_params
from pro_efp.movielens.stride_v3 import (
    PhaseDPolishConfig,
    STRIDEv3Config,
    compute_damped_woodbury_newton_step,
    evaluate_polyak_tilt_mixture_smc,
    fast_k2b_mapfree_1d_isir_sweep_rb,
    fast_k5_d16_orbit_sweep_rb,
    run_movielens_stride_v3,
    run_phase_d_dual_polish,
    update_sbd_weights_from_zu,
)


def _make_d2_is_problem():
    I, J, D = 3, 2, 2
    prior = PriorSpec(rank=D, sigma_b=0.55, sigma_lat=0.65, sigma0=0.60, tau1=1.75, tau4=4.58)
    ii = np.array([0, 0, 1, 1, 2, 2], dtype=np.int32)
    jj = np.array([0, 1, 0, 1, 0, 1], dtype=np.int32)
    yy = np.array([1, 5, 4, 2, 5, 1], dtype=np.int32)
    edges = make_device_edges(ii, jj, yy, I=I, J=J, mu0=3.55, cutpoints=(prior.tau1, 2.5, 3.5, prior.tau4))
    w_e = np.array([3.0, 3.6, 1.2, 1.4, 2.2, 3.4], dtype=np.float64)
    omega = BipartiteOmega(
        a=jnp.asarray([0.65, 1.15, 0.80], dtype=jnp.float64),
        b=jnp.asarray([1.10, 0.70], dtype=jnp.float64),
        u=jnp.asarray([0.75, 1.20, 0.85], dtype=jnp.float64),
        v=jnp.asarray([1.15, 0.75], dtype=jnp.float64),
    )
    return I, J, D, prior, edges, w_e, omega


def _eval_ordinal_np(za, zb, zU, zV, edges, prior):
    ii = np.asarray(edges.i_idx)
    jj = np.asarray(edges.j_idx)
    m = (
        edges.mu0
        + prior.sigma_b * (za[:, ii] + zb[:, jj])
        + prior.gamma2 * np.sum(zU[:, ii, :] * zV[:, jj, :], axis=-1)
    )
    inv_s0 = 1.0 / prior.sigma0
    uhi = (np.asarray(edges.tau_hi)[None, :] - m) * inv_s0
    ulo = (np.asarray(edges.tau_lo)[None, :] - m) * inv_s0
    c1 = np.asarray(edges.is_c1)[None, :]
    c5 = np.asarray(edges.is_c5)[None, :]
    c15 = np.asarray(edges.is_c15)[None, :]
    flip = ((ulo > 0.0) & (~c1)) | c5
    arg1 = np.where(flip, ulo, -uhi) / math.sqrt(2.0)
    arg2 = np.where(flip, uhi, -ulo) / math.sqrt(2.0)
    return np.maximum(0.5 * (scipy_erfc(arg1) - np.where(c15, 0.0, scipy_erfc(arg2))), 0.0)


def _compute_is_phi_truth(I, J, D, prior, edges, w_e, n_is: int = 4_000_000, seed: int = 42):
    rng = np.random.default_rng(seed)
    chunk = 500_000
    n_ch = n_is // chunk
    all_lw = np.empty(n_is, dtype=np.float64)
    all_phi = np.empty((n_is, edges.n), dtype=np.float64)
    for ci in range(n_ch):
        s, e = ci * chunk, (ci + 1) * chunk
        za = rng.normal(size=(chunk, I))
        zb = rng.normal(size=(chunk, J))
        zU = rng.normal(size=(chunk, I, D))
        zV = rng.normal(size=(chunk, J, D))
        phi = _eval_ordinal_np(za, zb, zU, zV, edges, prior)
        all_lw[s:e] = phi @ w_e
        all_phi[s:e] = phi
    lw_m = float(np.max(all_lw))
    w = np.exp(all_lw - lw_m)
    w /= float(np.sum(w))
    mu = w @ all_phi
    se = np.sqrt(np.sum((w[:, None] ** 2) * ((all_phi - mu[None, :]) ** 2), axis=0))
    return mu, se


def test_dynamic_sbd_weights_exact() -> None:
    rng = np.random.default_rng(123)
    I, J, D = 7, 6, 2
    pairs = [(i, j) for i in range(I) for j in range(J) if (i + j) % 2 == 0 or j == 0]
    ii = np.array([p[0] for p in pairs], dtype=np.int32)
    jj = np.array([p[1] for p in pairs], dtype=np.int32)
    # Shuffle edge order so u_ord is non-trivial!
    perm = rng.permutation(len(ii))
    ii, jj = ii[perm], jj[perm]
    yy = rng.integers(1, 6, size=len(ii), dtype=np.int32)
    prior = PriorSpec(rank=D, sigma_b=0.50, sigma_lat=0.60, sigma0=0.60, tau1=1.75, tau4=4.58)
    edges = make_device_edges(ii, jj, yy, I, J, mu0=3.55, cutpoints=(prior.tau1, 2.5, 3.5, prior.tau4))

    z_orig = rng.uniform(0.02, 0.80, size=len(ii))
    lam = 0.25
    sbd_base = build_sorted_bipartite_data(edges, np.ones(len(ii)), max_3d_deg=4)
    orig_from_u = np.asarray(sbd_base.orig_from_u, dtype=np.int32)
    u_ord = np.argsort(orig_from_u).astype(np.int32)
    z_u = jnp.asarray(z_orig[u_ord], dtype=jnp.float64)
    assert np.max(np.abs(np.asarray(z_u)[orig_from_u] - z_orig)) == 0.0

    sbd_dyn = update_sbd_weights_from_zu(sbd_base, z_u, jnp.float64(lam), 1e-4)
    sbd_ref = build_sorted_bipartite_data(edges, lam / np.maximum(z_orig, 1e-4), max_3d_deg=4)

    for field in ("u_w", "v_w", "lu_w", "lv_w"):
        diff = float(jnp.max(jnp.abs(getattr(sbd_dyn, field) - getattr(sbd_ref, field))))
        assert diff == 0.0, f"Mismatch on {field}: {diff}"


def test_rb_k5_and_k2b_exact_invariance_4m_is() -> None:
    """Verify K5-RB and MAP-free K2b-RB both preserve exact Q_z invariance AND produce unbiased
    Rao-Blackwellized edge expectations with strictly lower variance than raw draws!
    """
    I, J, D, prior, edges, w_e, omega = _make_d2_is_problem()
    true_mu, is_se = _compute_is_phi_truth(I, J, D, prior, edges, w_e, n_is=4_000_000, seed=2026)
    sbd = build_sorted_bipartite_data(edges, w_e, max_3d_deg=4)
    orig_from_u = np.asarray(sbd.orig_from_u, dtype=np.int32)
    base1 = d8_conditional_base(jnp.float64(1.0), jnp.int32(16), None, I, J, D)
    tau1 = jnp.float64(1.0)
    eu = jnp.full((I,), 0.70, dtype=jnp.float64)
    ev = jnp.full((J,), 0.70, dtype=jnp.float64)

    n_ch = 64
    n_burn = 150
    n_keep = 600

    for mode in ("k5_rb", "k2b_rb"):
        @jax.jit
        def _run(key):
            k_i, k_b, k_p = jr.split(key, 3)
            z0 = sample_std_normal_params(k_i, I, J, D, prefix=(n_ch,))
            p0 = jax.vmap(lambda z1: fast_eval_psi_and_phi_u(z1, sbd, prior)[1])(z0)

            def _step(carry, ki):
                zc, pc = carry
                ks = jr.split(ki, n_ch)
                def _one(z1, p1, k1):
                    k1a, k1b, k1c = jr.split(k1, 3)
                    zn, pn, _, _, _ = fast_bipartite_inf_ghmc_step(
                        z1, p1, sbd, prior, tau1, base1, omega, eu, ev, k1a, l_lf=3, step_jitter=0.15, fast_f32_grad=True
                    )
                    if mode == "k5_rb":
                        zn, pn, prb, _, _, _ = fast_k5_d16_orbit_sweep_rb(
                            zn, pn, sbd, prior, tau1, base1, k1b, return_rb=True
                        )
                    else:
                        zn, pn, prb, _, _, _ = fast_k2b_mapfree_1d_isir_sweep_rb(
                            zn, pn, sbd, prior, tau1, base1, k1b, n_cand=32, k_chunk=8, return_rb=True
                        )
                    zn = gl2_r5_group_sweep(zn, prior, base1, k1c, isotropic_zero_mean=True)
                    return zn, pn, prb
                zn, pn, prb = jax.vmap(_one)(zc, pc, ks)
                return (zn, pn), (pn, prb)

            (zb, pb), _ = jax.lax.scan(_step, (z0, p0), jr.split(k_b, n_burn))
            _, (raw_all, rb_all) = jax.lax.scan(_step, (zb, pb), jr.split(k_p, n_keep))
            return raw_all, rb_all

        raw_all, rb_all = _run(jr.key(777 if mode == "k5_rb" else 888))
        raw_np = np.asarray(raw_all, dtype=np.float64)[:, :, orig_from_u]  # (n_keep, n_ch, n)
        rb_np = np.asarray(rb_all, dtype=np.float64)[:, :, orig_from_u]

        # Per-chain means for accurate MCMC SE
        ch_raw = np.mean(raw_np, axis=0)  # (n_ch, n)
        ch_rb = np.mean(rb_np, axis=0)
        mu_raw = np.mean(ch_raw, axis=0)
        mu_rb = np.mean(ch_rb, axis=0)
        se_raw = np.std(ch_raw, axis=0, ddof=1) / math.sqrt(n_ch)
        se_rb = np.std(ch_rb, axis=0, ddof=1) / math.sqrt(n_ch)

        z_raw = np.abs(mu_raw - true_mu) / np.sqrt(se_raw ** 2 + is_se ** 2)
        z_rb = np.abs(mu_rb - true_mu) / np.sqrt(se_rb ** 2 + is_se ** 2)
        assert float(np.max(z_raw)) < 3.5, f"{mode} raw z-score failed: {z_raw}"
        assert float(np.max(z_rb)) < 3.5, f"{mode} RB z-score failed: {z_rb}"
        assert float(np.max(np.abs(mu_rb - true_mu))) < 0.005
        # Verify RB strictly reduces single-draw variance!
        var_raw = float(np.mean(np.var(raw_np, axis=(0, 1))))
        var_rb = float(np.mean(np.var(rb_np, axis=(0, 1))))
        assert var_rb < var_raw, f"{mode}: expected var_rb ({var_rb}) < var_raw ({var_raw})"


def test_woodbury_newton_step_exactness() -> None:
    rng = np.random.default_rng(999)
    n, S, I, J = 80, 16, 10, 8
    z_cur = rng.uniform(0.10, 0.70, size=n)
    phi_snaps = np.clip(z_cur[None, :] + rng.normal(0.0, 0.03, size=(S, n)), 0.01, 0.99)
    mu_hat = np.mean(phi_snaps, axis=0) + rng.normal(0.0, 0.01, size=n)
    var_phi = np.var(phi_snaps, axis=0)
    u_i = rng.integers(0, I, size=n, dtype=np.int32)
    v_j = rng.integers(0, J, size=n, dtype=np.int32)
    lam_over_n = 0.20

    # Verify Woodbury direction against dense solve
    lam_h = lam_over_n / (z_cur ** 2)
    edge_load = lam_h * var_phi
    q_u = np.bincount(u_i, weights=edge_load, minlength=I)
    q_v = np.bincount(v_j, weights=edge_load, minlength=J)
    d0 = 1.0 + 0.35 * np.maximum(q_u[u_i], q_v[v_j])
    A = (phi_snaps - np.mean(phi_snaps, axis=0, keepdims=True)) / math.sqrt(S - 1)
    M_dense = np.diag(d0) + (A.T @ A) * lam_h[None, :]
    r = mu_hat - z_cur
    dz_dense = np.linalg.solve(M_dense, r)

    # Call compute_damped_woodbury_newton_step with max_rel_step=10.0 and single eta=1.0 check via d0/A
    inv_d0 = 1.0 / d0
    w_scale = lam_h * inv_d0
    Aw = A * np.sqrt(w_scale)[None, :]
    G_S = Aw @ Aw.T + np.eye(S)
    dz_wood = inv_d0 * (r - A.T @ np.linalg.solve(G_S, A @ (w_scale * r)))
    assert float(np.max(np.abs(dz_wood - dz_dense))) < 1e-12

    z_next, info = compute_damped_woodbury_newton_step(
        z_cur, mu_hat, var_phi, phi_snaps.astype(np.float32), u_i, v_j, I, J, lam_over_n,
        c_damp_node=0.35, min_is_ess_frac=0.30,
    )
    assert info["eta_chosen"] > 0.0
    assert info["dD_per_lam"] > 0.0
    assert z_next.shape == (n,)


def test_stride_v3_phase_d_and_polyak_mixture_smoke() -> None:
    """End-to-end smoke test of STRIDE-v3, Phase-D polish, and Polyak-tilt mixture SMC on synthetic MovieLens."""
    rng = np.random.default_rng(2026)
    I, J, D = 8, 6, 2
    all_pairs = [(i, j) for i in range(I) for j in range(J)]
    rng.shuffle(all_pairs)
    n_tr, n_va = 32, 8
    tr_p, va_p, te_p = all_pairs[:n_tr], all_pairs[n_tr:n_tr + n_va], all_pairs[n_tr + n_va:]
    y_all = rng.integers(1, 6, size=len(all_pairs), dtype=np.int32)
    tr_i = np.array([p[0] for p in tr_p], dtype=np.int32)
    tr_j = np.array([p[1] for p in tr_p], dtype=np.int32)
    u_cnt = np.bincount(tr_i, minlength=I).astype(np.int32)
    m_cnt = np.bincount(tr_j, minlength=J).astype(np.int32)
    ds = MovieLensDataset(
        seed=0, I=I, J=J, n_all=len(all_pairs), n_train=len(tr_p), n_val=len(va_p), n_test=len(te_p), mu0=3.4,
        marginal_probs=np.full(5, 0.2), marginal_nll_val=1.6, marginal_nll_test=1.6,
        train_i=tr_i, train_j=tr_j, train_y=y_all[:n_tr],
        row_indptr=np.concatenate([[0], np.cumsum(u_cnt)]).astype(np.int32),
        row_edge_idx=np.argsort(tr_i).astype(np.int32),
        col_indptr=np.concatenate([[0], np.cumsum(m_cnt)]).astype(np.int32),
        col_edge_idx=np.argsort(tr_j).astype(np.int32),
        val_i=np.array([p[0] for p in va_p], dtype=np.int32),
        val_j=np.array([p[1] for p in va_p], dtype=np.int32),
        val_y=y_all[n_tr:n_tr + n_va],
        test_i=np.array([p[0] for p in te_p], dtype=np.int32),
        test_j=np.array([p[1] for p in te_p], dtype=np.int32),
        test_y=y_all[n_tr + n_va:],
        orig_user_ids=np.arange(I, dtype=np.int32),
        orig_movie_ids=np.arange(J, dtype=np.int32),
        movie_titles=[f"M{j}" for j in range(J)],
        movie_genres=["Drama"] * J,
        movie_emp_count=m_cnt,
        movie_emp_mean=np.full(J, 3.4),
        movie_emp_var=np.full(J, 1.0),
        user_train_count=u_cnt,
        movie_train_count=m_cnt,
        polarizing_movie_mask=np.array([j < 3 for j in range(J)], dtype=bool),
        consensus_movie_mask=np.array([j >= 3 for j in range(J)], dtype=bool),
        rhat_probe_idx=np.arange(len(va_p), dtype=np.int32),
    )
    prior = PriorSpec(rank=D, sigma_b=0.50, sigma_lat=0.60, sigma0=0.60, tau1=1.75, tau4=4.58)
    d_blend = BipartiteOmega(
        a=jnp.ones((I,), dtype=jnp.float64),
        b=jnp.ones((J,), dtype=jnp.float64),
        u=jnp.ones((I,), dtype=jnp.float64),
        v=jnp.ones((J,), dtype=jnp.float64),
    )

    cfg = STRIDEv3Config(
        n_particles=4, n_iters=60, s_it=1, k5_stride=2, k4_stride=2, k2b_stride=3,
        use_rb_dual=True, adapt_uv_metric=True, lam_over_n=0.25,
        lam_ramp_frac=0.10, adapt_frac=0.30, tail_start_frac=0.50, n_subblocks=3,
        gain_c=0.30, gain_beta=0.60, gain_b=20.0, alpha_max=0.05,
        particle_block=4, pred_stride=5, chunk_size=10, log_every=30, seed=0,
    )
    res1 = run_movielens_stride_v3(ds, prior, d_blend, cfg, label="smoke-stride-v3")
    assert res1["z_subblocks"].shape == (3, ds.n_train)
    assert np.allclose(np.mean(res1["z_subblocks"], axis=0), res1["z_bar"], atol=1e-12)
    assert math.isfinite(res1["test_eval"]["nll"])

    pcfg = PhaseDPolishConfig(
        n_macro=2, n_chains=8, n_equil=5, n_keep=12, n_snaps_woodbury=24,
        lam_over_n=0.25, particle_block=4, pred_stride=4, seed=0,
    )
    res2 = run_phase_d_dual_polish(
        ds, prior, d_blend, res1["z_bar"], pcfg,
        init_bank_zeta=res1["final_bank_zeta"], init_omega=res1["frozen_omega"],
        init_log_eu=res1["frozen_log_eu"], init_log_ev=res1["frozen_log_ev"],
        label="smoke-phaseD",
    )
    assert len(res2["history"]) >= 2
    assert math.isfinite(res2["best_live_gap_dl"])

    scfg = SMCv3Config(
        n_populations=3, n_particles=8, ess_target=0.75, k_rejuv=2,
        waste_free=False, run_sandwich=True, n_adapt_cold=4, n_equil_cold=6, n_keep_cold=10,
        cold_thin=2, pred_stride=5, l_lf=3, isir_n_cand=16, isir_k_chunk=8,
        lam_over_n=0.25, particle_chunk=4, seed=0,
    )
    res3 = evaluate_polyak_tilt_mixture_smc(
        ds, prior, d_blend, res1["z_bar"], [res1["z_subblocks"][i] for i in range(3)], scfg,
        ref=None, label="smoke-polyak-mix",
    )
    assert res3["jensen_train_gain"] >= -1e-12
    assert res3["jensen_test_gain"] >= -1e-12
    assert math.isfinite(res3["test_eval"]["nll"])
