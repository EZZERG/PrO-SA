"""Unit tests for Minibatch STRIDE (Section 5 of markdowns/movielens_minibatch_spec.md)."""

from __future__ import annotations

import math
import numpy as np
import pytest

from pro_efp.movielens import configure_jax_movielens

configure_jax_movielens()

import jax
import jax.numpy as jnp
import jax.random as jr

from pro_efp.movielens.data import MovieLensDataset
from pro_efp.movielens.minibatch_stride import (
    MinibatchSTRIDEConfig,
    build_map_control_variate,
    build_ou_precomp,
    make_wrap_padded_perm,
    minibatch_tilt_gradient,
    ou_tamed_step_one,
    run_minibatch_stride,
    slice_wrap_batch,
)
from pro_efp.movielens.model import OrdinalParams, PriorSpec, make_device_edges
from pro_efp.movielens.pt_efp import (
    BipartiteOmega,
    _eval_psi_and_phi_zeta,
    _feature_from_scores,
    _latent_scores_zeta,
    bregman_d_l,
    build_edges_for_prior,
    build_movielens_blended_precond,
    sample_std_normal_params,
)


def _make_mini_dataset(I: int = 7, J: int = 6, seed: int = 123) -> MovieLensDataset:
    rng = np.random.default_rng(seed)
    a_t = rng.normal(0.0, 0.7, size=I)
    b_t = rng.normal(0.0, 0.7, size=J)
    U_t = rng.normal(0.0, 0.7, size=(I, 2))
    V_t = rng.normal(0.0, 0.7, size=(J, 2))
    pairs = np.array([(i, j) for i in range(I) for j in range(J)], dtype=np.int32)
    rng.shuffle(pairs)
    n_all = len(pairs)
    ii, jj = pairs[:, 0], pairs[:, 1]
    m_all = 3.2 + a_t[ii] + b_t[jj] + np.sum(U_t[ii] * V_t[jj], axis=-1)
    y_star = m_all + rng.normal(0.0, 0.65, size=n_all)
    yy = (np.digitize(y_star, [1.7, 2.5, 3.5, 4.5]) + 1).astype(np.int32)

    n_tr = 30
    n_va = 6
    tr_i, tr_j, tr_y = ii[:n_tr], jj[:n_tr], yy[:n_tr]
    va_i, va_j, va_y = ii[n_tr : n_tr + n_va], jj[n_tr : n_tr + n_va], yy[n_tr : n_tr + n_va]
    te_i, te_j, te_y = ii[n_tr + n_va :], jj[n_tr + n_va :], yy[n_tr + n_va :]

    def _csr(idx, n_nodes):
        order = np.argsort(idx, kind="stable").astype(np.int32)
        counts = np.bincount(idx, minlength=n_nodes).astype(np.int32)
        indptr = np.concatenate([[0], np.cumsum(counts)]).astype(np.int32)
        return indptr, order, counts

    row_indptr, row_edge_idx, u_cnt = _csr(tr_i, I)
    col_indptr, col_edge_idx, m_cnt = _csr(tr_j, J)
    marg = np.bincount(tr_y - 1, minlength=5).astype(np.float64) / float(n_tr)
    marg = np.maximum(marg, 1e-6)
    marg /= np.sum(marg)
    emp_cnt = np.bincount(jj, minlength=J).astype(np.int32)
    emp_mean = np.array([float(np.mean(yy[jj == j])) for j in range(J)], dtype=np.float64)
    emp_var = np.array([float(np.var(yy[jj == j])) for j in range(J)], dtype=np.float64)
    return MovieLensDataset(
        seed=seed, I=I, J=J, n_all=n_all, n_train=n_tr, n_val=n_va, n_test=len(te_y),
        mu0=float(np.mean(tr_y)),
        marginal_probs=marg,
        marginal_nll_val=float(-np.mean(np.log(marg[va_y - 1]))),
        marginal_nll_test=float(-np.mean(np.log(marg[te_y - 1]))),
        train_i=tr_i, train_j=tr_j, train_y=tr_y,
        row_indptr=row_indptr, row_edge_idx=row_edge_idx,
        col_indptr=col_indptr, col_edge_idx=col_edge_idx,
        val_i=va_i, val_j=va_j, val_y=va_y,
        test_i=te_i, test_j=te_j, test_y=te_y,
        orig_user_ids=np.arange(I, dtype=np.int32),
        orig_movie_ids=np.arange(J, dtype=np.int32),
        movie_titles=[f"M{j}" for j in range(J)],
        movie_genres=["Drama"] * J,
        movie_emp_count=emp_cnt, movie_emp_mean=emp_mean, movie_emp_var=emp_var,
        user_train_count=u_cnt, movie_train_count=m_cnt,
        polarizing_movie_mask=emp_var >= np.quantile(emp_var, 0.75),
        consensus_movie_mask=emp_var <= np.quantile(emp_var, 0.25),
        rhat_probe_idx=np.arange(min(6, len(te_y)), dtype=np.int32),
    )


def test_wrap_padded_sampler_exact_uniformity() -> None:
    """Test 1: Deterministic enumeration over all u in {0..n-1} has exact inclusion count b_tr and zero collisions."""
    n = 1003
    b_tr = 64
    perm_pad = make_wrap_padded_perm(jr.key(42), n, b_tr)
    assert perm_pad.shape == (n + b_tr,)

    slices = np.asarray(jax.vmap(lambda u: slice_wrap_batch(perm_pad, u, b_tr))(jnp.arange(n, dtype=jnp.int32)))
    assert slices.shape == (n, b_tr)

    # Every slice must have 64 unique elements (M_B^2 = M_B)
    for u in range(n):
        assert len(np.unique(slices[u])) == b_tr

    # Every element in 0..n-1 must appear exactly b_tr times across all n starting positions
    counts = np.bincount(slices.ravel(), minlength=n)
    max_err = int(np.max(np.abs(counts - b_tr)))
    assert max_err == 0, f"Inclusion count mismatch: min={counts.min()}, max={counts.max()}"


def test_lazy_polyak_ruppert_bit_exact() -> None:
    """Test 2: O(b_tr) lazy timestamp Polyak-Ruppert matches dense full-vector tail average to < 1e-13."""
    n = 500
    b_tr = 16
    T = 600
    t_tail = 400

    rng = np.random.default_rng(2026)
    z0 = jnp.asarray(rng.uniform(0.05, 0.85, size=n), dtype=jnp.float64)
    perm_pad = make_wrap_padded_perm(jr.key(101), n, b_tr)
    us = jr.randint(jr.key(102), (T,), 0, n, dtype=jnp.int32)
    mus = jnp.asarray(rng.uniform(0.05, 0.85, size=(T, b_tr)), dtype=jnp.float64)
    gammas = jnp.asarray(0.4 / (1.0 + 0.02 * np.arange(T)), dtype=jnp.float64)

    @jax.jit
    def run_both():
        def body(carry, t):
            z_lazy, z_acc, last_t, z_dense, z_dense_sum = carry
            B = slice_wrap_batch(perm_pad, us[t], b_tr)
            mu_B = mus[t]
            gam = gammas[t]

            # Lazy O(b_tr)
            z_B = z_lazy[B]
            last_B = last_t[B]
            dt = jnp.maximum(jnp.int32(0), t - last_B).astype(jnp.float64)
            z_acc_n = z_acc.at[B].add(dt * z_B)
            last_t_n = last_t.at[B].set(jnp.maximum(last_B, t))
            z_lazy_n = z_lazy.at[B].set((1.0 - gam) * z_B + gam * mu_B)

            # Dense reference O(n)
            z_dense_n = z_dense.at[B].set((1.0 - gam) * z_dense[B] + gam * mu_B)
            z_dense_sum_n = jnp.where(t >= t_tail, z_dense_sum + z_dense_n, z_dense_sum)
            return (z_lazy_n, z_acc_n, last_t_n, z_dense_n, z_dense_sum_n), None

        init = (
            z0,
            jnp.zeros((n,), dtype=jnp.float64),
            jnp.full((n,), t_tail, dtype=jnp.int32),
            z0,
            jnp.zeros((n,), dtype=jnp.float64),
        )
        (z_l, z_acc, last_t, z_d, z_d_sum), _ = jax.lax.scan(body, init, jnp.arange(T, dtype=jnp.int32))
        dt_final = (jnp.int32(T) - last_t).astype(jnp.float64)
        z_bar_lazy = (z_acc + dt_final * z_l) / float(T - t_tail)
        z_bar_dense = z_d_sum / float(T - t_tail)
        return z_bar_lazy, z_bar_dense, z_l, z_d

    z_bar_lazy, z_bar_dense, z_l, z_d = run_both()
    assert float(jnp.max(jnp.abs(z_l - z_d))) < 1e-15
    err = float(jnp.max(jnp.abs(z_bar_lazy - z_bar_dense)))
    assert err < 1e-13, f"Lazy Polyak-Ruppert max error {err:.3e} >= 1e-13"


def test_ou_prior_invariance_and_unbiased_cv_grad() -> None:
    """Test 3: (a) OU-Tamed at lam=0 preserves N(0, I_200) at large h=0.50;
    (b) Exact average over all u in {0..n-1} equals full-data grad psi_z to < 1e-12
        for use_map_cv=False, raw MAP CV, and O(2)-Procrustes MAP CV.
    """
    # Part (a): OU prior invariance on R^200 (I=50, J=50, D=1 => 50+50+50+50 = 200 coords)
    I_p, J_p, D_p = 50, 50, 1
    K_p = 256
    rng = np.random.default_rng(7)
    omega_p = BipartiteOmega(
        a=jnp.asarray(rng.uniform(0.3, 1.0, size=I_p), dtype=jnp.float64),
        b=jnp.asarray(rng.uniform(0.3, 1.0, size=J_p), dtype=jnp.float64),
        u=jnp.asarray(rng.uniform(0.3, 1.0, size=I_p), dtype=jnp.float64),
        v=jnp.asarray(rng.uniform(0.3, 1.0, size=J_p), dtype=jnp.float64),
    )
    ou_p = build_ou_precomp(omega_p, h=0.50, c_tame=20.0, dtype=jnp.float64)
    g_zero = OrdinalParams(
        a=jnp.zeros((I_p,), dtype=jnp.float64),
        b=jnp.zeros((J_p,), dtype=jnp.float64),
        U=jnp.zeros((I_p, D_p), dtype=jnp.float64),
        V=jnp.zeros((J_p, D_p), dtype=jnp.float64),
    )

    @jax.jit
    def run_ou_prior(k_in: jax.Array):
        k0, ks = jr.split(k_in)
        z0 = sample_std_normal_params(k0, I_p, J_p, D_p, prefix=(K_p,))

        def body(z_c, i):
            k_i = jr.split(jr.fold_in(ks, i), K_p)
            z_n, _ = jax.vmap(lambda z1, k1: ou_tamed_step_one(z1, g_zero, ou_p, k1))(z_c, k_i)
            return z_n, None

        zf, _ = jax.lax.scan(body, z0, jnp.arange(1_000, dtype=jnp.int32))
        flat = jnp.concatenate([zf.a, zf.b, zf.U.reshape(K_p, -1), zf.V.reshape(K_p, -1)], axis=1)
        return jnp.mean(flat), jnp.var(flat)

    emp_mean, emp_var = run_ou_prior(jr.key(2026))
    assert abs(float(emp_mean)) < 0.02, f"OU prior mean drifted: {float(emp_mean)}"
    assert abs(float(emp_var) - 1.0) < 0.03, f"OU prior var drifted: {float(emp_var)}"

    # Part (b): Exact unbiasedness of minibatch_tilt_gradient over all u in {0..n-1}
    I, J, D, n, c = 6, 5, 2, 37, 10
    ii = rng.integers(0, I, size=n, dtype=np.int32)
    jj = rng.integers(0, J, size=n, dtype=np.int32)
    yy = rng.integers(1, 6, size=n, dtype=np.int32)
    prior = PriorSpec(rank=D, sigma_b=0.5, sigma_lat=0.6, sigma0=0.60, tau1=1.75, tau4=4.55)
    edges = make_device_edges(ii, jj, yy, I, J, mu0=3.5, cutpoints=(prior.tau1, 2.5, 3.5, prior.tau4))
    z_vec = jnp.asarray(rng.uniform(0.05, 0.80, size=n), dtype=jnp.float64)
    lam_over_n = jnp.float64(0.35)
    zeta = sample_std_normal_params(jr.key(31), I, J, D)
    theta_map = sample_std_normal_params(jr.key(32), I, J, D)
    inv_z = lam_over_n / jnp.maximum(z_vec, 1e-3)

    g_exact = jax.grad(lambda z1: _eval_psi_and_phi_zeta(z1, inv_z, edges, prior, "ordinal")[0])(zeta)
    perm_pad = make_wrap_padded_perm(jr.key(33), n, c)
    map_cv = build_map_control_variate(theta_map, edges, prior, z_floor=1e-3, dtype=jnp.float64)
    all_u = jnp.arange(n, dtype=jnp.int32)

    for cv_obj, mode, alpha in [
        (None, "raw", 1.0),
        (map_cv, "raw", 1.0),
        (map_cv, "procrustes_o2", 1.0),
        (map_cv, "procrustes_o2", 0.4),
    ]:
        g_all = jax.vmap(
            lambda u: minibatch_tilt_gradient(
                zeta, slice_wrap_batch(perm_pad, u, c), z_vec, lam_over_n, edges, prior,
                z_floor=1e-3, map_cv=cv_obj, map_cv_mode=mode, map_cv_alpha=alpha,
            )
        )(all_u)
        g_mean = jax.tree_util.tree_map(lambda x: jnp.mean(x, axis=0), g_all)
        for fld in ("a", "b", "U", "V"):
            diff = float(jnp.max(jnp.abs(getattr(g_mean, fld) - getattr(g_exact, fld))))
            assert diff < 1e-12, f"Unbiasedness failed ({mode}, alpha={alpha}, {fld}): diff={diff:.3e}"


def test_synthetic_minibatch_convergence() -> None:
    """Test 4: On synthetic mini-MovieLens (I=7, J=6, D=2), MB-STRIDE (c=b_tr=8) reduces
    D_L(z_bar, z*_IS) by >50x from z_0 and decisively beats shared-batch B_t = C_t (Prop. H.2).
    """
    ds = _make_mini_dataset(I=7, J=6, seed=123)
    prior = PriorSpec(rank=2, sigma_b=0.5, sigma_lat=0.6, sigma0=0.60, tau1=1.7, tau4=4.5)
    tr, _, _ = build_edges_for_prior(ds, prior)
    lam_over_n = 0.20

    # Compute exact z*_IS via damped importance-sampling fixed-point iteration (300k prior draws)
    n_is = 300_000
    k_is = jr.key(999)
    z_is = sample_std_normal_params(k_is, ds.I, ds.J, prior.rank, prefix=(n_is,))

    @jax.jit
    def _phi_chunk(z_chunk: OrdinalParams) -> jnp.ndarray:
        return jax.vmap(
            lambda z1: _feature_from_scores(_latent_scores_zeta(z1, tr, prior), tr, prior.sigma0, "ordinal")
        )(z_chunk)

    # Chunk IS forward eval to keep memory tiny
    phi_chunks = []
    bs = 25_000
    for s0 in range(0, n_is, bs):
        zc = jax.tree_util.tree_map(lambda x: x[s0 : s0 + bs], z_is)
        phi_chunks.append(np.asarray(_phi_chunk(zc), dtype=np.float64))
    phi_is = np.concatenate(phi_chunks, axis=0)  # (n_is, n_train)

    z_star = np.mean(phi_is, axis=0)
    z0_prior = z_star.copy()
    for _ in range(40):
        lw = lam_over_n * (phi_is @ (1.0 / np.maximum(z_star, 1e-6)))
        lw -= np.max(lw)
        w = np.exp(lw)
        w /= np.sum(w)
        mu_next = w @ phi_is
        z_star = 0.5 * z_star + 0.5 * mu_next
    ess_is = float(1.0 / np.sum(w * w))
    assert ess_is > 5_000.0, f"IS ESS too low for exact ground truth: {ess_is:.1f}"

    dl_init = float(bregman_d_l(z0_prior, z_star))
    assert dl_init > 5e-3, f"Initial D_L too small to test 50x reduction: {dl_init:.4e}"

    th_zero = OrdinalParams(
        a=jnp.zeros((ds.I,), dtype=jnp.float64),
        b=jnp.zeros((ds.J,), dtype=jnp.float64),
        U=jnp.zeros((ds.I, prior.rank), dtype=jnp.float64),
        V=jnp.zeros((ds.J, prior.rank), dtype=jnp.float64),
    )
    d_blend = build_movielens_blended_precond(th_zero, tr, prior, likelihood="ordinal", n_prior_mc=16, seed=0)

    # Independent two-batch MB-STRIDE (B_t perp C_t)
    cfg_ind = MinibatchSTRIDEConfig(
        n_particles=16,
        lam_over_n=lam_over_n,
        batch_ker=8,
        batch_tr=8,
        s_it=2,
        n_epochs=450,
        ramp_epochs=10.0,
        gain_a=2.4,
        gain_b_ep=8.0,
        h_ep=0.15,
        c_tame=20.0,
        z_floor=1e-3,
        n_subchunks_per_epoch=3,
        do_gauge=True,
        use_map_cv=False,
        shared_batch_ablation=False,
        fast_f32_particles=False,
        eval_milestones=(450,),
        seed=0,
    )
    res_ind = run_minibatch_stride(ds, prior, d_blend, cfg_ind, z_ref_full=z_star, label="MB-Ind", verbose=False)
    dl_ind = float(bregman_d_l(res_ind["z_bar"], z_star))

    # Shared-batch ablation (B_t = C_t, Prop. H.2 bias!)
    cfg_sh = MinibatchSTRIDEConfig(
        n_particles=16,
        lam_over_n=lam_over_n,
        batch_ker=8,
        batch_tr=8,
        s_it=2,
        n_epochs=450,
        ramp_epochs=10.0,
        gain_a=2.4,
        gain_b_ep=8.0,
        h_ep=0.15,
        c_tame=20.0,
        z_floor=1e-3,
        n_subchunks_per_epoch=3,
        do_gauge=True,
        use_map_cv=False,
        shared_batch_ablation=True,
        fast_f32_particles=False,
        eval_milestones=(450,),
        seed=0,
    )
    res_sh = run_minibatch_stride(ds, prior, d_blend, cfg_sh, z_ref_full=z_star, label="MB-Shared", verbose=False)
    dl_sh = float(bregman_d_l(res_sh["z_bar"], z_star))

    reduction = dl_init / max(dl_ind, 1e-12)
    print(f"Synthetic convergence: dl_init={dl_init:.4e}, dl_ind={dl_ind:.4e} ({reduction:.1f}x), dl_sh={dl_sh:.4e}")
    assert reduction > 50.0, f"Expected >50x D_L reduction, got {reduction:.1f}x (init={dl_init:.4e}, ind={dl_ind:.4e})"
    assert dl_ind < dl_sh, f"Independent batches ({dl_ind:.4e}) did not beat shared batch ({dl_sh:.4e})!"
