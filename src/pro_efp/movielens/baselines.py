"""Reference Bayesian baselines for MovieLens-1M (§3.2):
  1. Ordinal-BPMF-10 (Bayes-10): Exact Albert-Chib Data-Augmented Gibbs (D = 10)
  2. Ordinal-BPMF-20 (Bayes-20): Exact Albert-Chib Data-Augmented Gibbs (D = 20)
  3. Ordinal-BPMF-10-Flex: Rank-10 Bayes + learned sigma_eps & free outer cutpoints (tau_1, tau_4)
  4. Tempered-Bayes-10: Posterior proportional to Pi(theta) * prod p_theta(y_e)^(lam_val/n)
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
import math
import time
from typing import Any, Dict, NamedTuple, Optional, Tuple

import numpy as np

from pro_efp.movielens import configure_jax_movielens

configure_jax_movielens()

import jax
import jax.numpy as jnp
import jax.random as jr

from pro_efp.movielens.data import MovieLensDataset
from pro_efp.movielens.kernels import (
    DualAvgState,
    bipartite_grid_and_gauge_sweep_tempered_bayes,
    hmc_step_tempered_bayes,
    init_dual_avg,
    update_dual_avg,
)
from pro_efp.movielens.model import (
    DEFAULT_SIGMA0,
    DeviceEdges,
    OrdinalParams,
    PriorSpec,
    build_train_val_test_edges,
    latent_scores,
    log_prior,
    ordinal_all_class_probs,
    ordinal_logp_and_dlogp_dm,
    ordinal_prob_dynamic_cuts,
    ordinal_prob_from_scores,
    sample_prior,
    sample_truncnorm_exact_f64,
)


# ---------------------------------------------------------------------------
# Exact Albert-Chib Data-Augmented Gibbs (Bayes-10, Bayes-20, Bayes-10-Flex)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AlbertChibConfig:
    n_chains: int = 4
    n_burnin: int = 2_000
    n_sweeps: int = 4_000
    thin: int = 8              # 4 chains * (4000 / 8) = 2000 draws (§3.2)
    edge_chunks: int = 8       # caps peak VRAM of (n, K1, K1) outer products
    save_n_draws: int = 64     # retain 64 thinned parameter snapshots for two-start / neg-control
    seed: int = 0


def _prepare_chunked_edges(edges: DeviceEdges, n_chunks: int) -> Tuple[jnp.ndarray, jnp.ndarray, int]:
    """Pad edge indices to a multiple of n_chunks; out-of-range sentinel drops cleanly in segment_sum."""
    n = edges.n
    pad = (n_chunks - (n % n_chunks)) % n_chunks
    ch_len = (n + pad) // n_chunks
    i_pad = jnp.concatenate([edges.i_idx, jnp.full((pad,), edges.I, dtype=jnp.int32)]).reshape((n_chunks, ch_len))
    j_pad = jnp.concatenate([edges.j_idx, jnp.full((pad,), edges.J, dtype=jnp.int32)]).reshape((n_chunks, ch_len))
    return i_pad, j_pad, pad


def _albert_chib_block_update(
    factors_other: jnp.ndarray,  # (M_other, D+1) = [1, V] or [1, U]
    bias_other: jnp.ndarray,     # (M_other,) = b or a
    ystar_pad: jnp.ndarray,      # (n_chunks, ch_len)
    seg_pad: jnp.ndarray,        # (n_chunks, ch_len) target entity indices (sentinel = M_self)
    other_pad: jnp.ndarray,      # (n_chunks, ch_len) other entity indices (sentinel = M_other)
    M_self: int,
    inv_sigma_eps2: jnp.ndarray,
    lam0_diag: jnp.ndarray,      # (D+1,)
    mu0: float,
    key: jax.Array,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Parallel conjugate Gaussian draw of (a_i, u_i) or (b_j, v_j) for all M_self entities."""
    K1 = factors_other.shape[1]
    f_ext = jnp.concatenate([factors_other, jnp.zeros((1, K1), dtype=jnp.float64)], axis=0)
    b_ext = jnp.concatenate([bias_other, jnp.zeros((1,), dtype=jnp.float64)], axis=0)

    def body(acc, inp):
        P_acc, r_acc = acc
        seg_c, oth_c, ys_c = inp
        f_c = f_ext[oth_c]                                             # (ch_len, K1)
        res_c = ys_c - mu0 - b_ext[oth_c]                              # (ch_len,)
        # Mask out padded sentinel edges
        valid = (seg_c < M_self).astype(jnp.float64)
        res_c = res_c * valid
        P_c = jax.ops.segment_sum(f_c[:, :, None] * f_c[:, None, :], seg_c, num_segments=M_self)
        r_c = jax.ops.segment_sum(res_c[:, None] * f_c, seg_c, num_segments=M_self)
        return (P_acc + P_c, r_acc + r_c), None

    P0 = jnp.zeros((M_self, K1, K1), dtype=jnp.float64)
    r0 = jnp.zeros((M_self, K1), dtype=jnp.float64)
    (P_sum, r_sum), _ = jax.lax.scan(body, (P0, r0), (seg_pad, other_pad, ystar_pad))

    P = inv_sigma_eps2 * P_sum + jnp.diag(lam0_diag)[None, :, :]
    r = inv_sigma_eps2 * r_sum
    L = jnp.linalg.cholesky(P)
    w = jax.lax.linalg.triangular_solve(L, r[:, :, None], left_side=True, lower=True)[..., 0]
    z = jr.normal(key, shape=(M_self, K1), dtype=jnp.float64)
    sol = jax.lax.linalg.triangular_solve(L, (w + z)[:, :, None], left_side=True, lower=True, transpose_a=True)[..., 0]
    return sol[:, 0], sol[:, 1:]


def run_albert_chib_gibbs(
    ds: MovieLensDataset,
    prior: PriorSpec,
    config: AlbertChibConfig = AlbertChibConfig(),
    flex: bool = False,
    label: str = "Bayes-10",
) -> Dict[str, Any]:
    """Run exact Albert-Chib Data-Augmented Gibbs for Ordinal-BPMF (D=10, D=20, or Flex)."""
    t0 = time.perf_counter()
    tr, va, te = build_train_val_test_edges(ds)
    I, J, D = ds.I, ds.J, prior.rank
    K1 = D + 1
    assert config.n_sweeps % config.thin == 0
    n_keep_per_chain = config.n_sweeps // config.thin

    i_pad, j_pad, pad = _prepare_chunked_edges(tr, config.edge_chunks)
    ch_len = i_pad.shape[1]
    lam0_diag = jnp.concatenate([
        jnp.array([prior.inv_sb2], dtype=jnp.float64),
        jnp.full((D,), prior.inv_g2, dtype=jnp.float64),
    ])

    probe_i = jnp.asarray(ds.test_i[ds.rhat_probe_idx], dtype=jnp.int32)
    probe_j = jnp.asarray(ds.test_j[ds.rhat_probe_idx], dtype=jnp.int32)
    probe_y = jnp.asarray(ds.test_y[ds.rhat_probe_idx], dtype=jnp.int32)

    class _FlexState(NamedTuple):
        log_sigma: jnp.ndarray
        tau1: jnp.ndarray
        tau4: jnp.ndarray

    def _one_gibbs_sweep(theta: OrdinalParams, fstate: _FlexState, key: jax.Array):
        k_mh, k_y, k_u, k_v = jr.split(key, 4)
        acc_flex = jnp.float64(0.0)

        if flex:
            # Collapsed MH-within-Gibbs on (log_sigma, tau1 < 2.5, tau4 > 3.5) marginalizing y*!
            m_cur = latent_scores(theta, tr)
            k_p1, k_p2, k_p3, k_a = jr.split(k_mh, 4)
            ls_prop = fstate.log_sigma + 0.004 * jr.normal(k_p1, dtype=jnp.float64)
            t1_prop = fstate.tau1 + 0.008 * jr.normal(k_p2, dtype=jnp.float64)
            t4_prop = fstate.tau4 + 0.008 * jr.normal(k_p3, dtype=jnp.float64)
            in_bounds = (t1_prop < 2.45) & (t4_prop > 3.55) & (ls_prop > -2.5) & (ls_prop < 1.5)

            _, lp_cur = ordinal_prob_dynamic_cuts(m_cur, tr.y_int, jnp.exp(fstate.log_sigma), fstate.tau1, fstate.tau4)
            _, lp_prop = ordinal_prob_dynamic_cuts(
                m_cur,
                tr.y_int,
                jnp.exp(jnp.clip(ls_prop, -2.5, 1.5)),
                jnp.minimum(t1_prop, 2.45),
                jnp.maximum(t4_prop, 3.55),
            )
            # Prior: log_sigma ~ N(log(0.80), 0.5^2), tau1 ~ N(1.5, 1.0^2) I(tau1<2.5), tau4 ~ N(4.5, 1.0^2) I(tau4>3.5)
            mu_ls = math.log(DEFAULT_SIGMA0)
            lpri_cur = -0.5 * ((fstate.log_sigma - mu_ls) / 0.5) ** 2 - 0.5 * (fstate.tau1 - 1.5) ** 2 - 0.5 * (fstate.tau4 - 4.5) ** 2
            lpri_prop = -0.5 * ((ls_prop - mu_ls) / 0.5) ** 2 - 0.5 * (t1_prop - 1.5) ** 2 - 0.5 * (t4_prop - 4.5) ** 2
            log_a = (jnp.sum(lp_prop) + lpri_prop) - (jnp.sum(lp_cur) + lpri_cur)
            ap = jnp.where(in_bounds & jnp.isfinite(log_a), jnp.minimum(1.0, jnp.exp(jnp.minimum(log_a, 0.0))), 0.0)
            do_acc = jr.uniform(k_a, dtype=jnp.float64) < ap
            fstate = _FlexState(
                log_sigma=jnp.where(do_acc, ls_prop, fstate.log_sigma),
                tau1=jnp.where(do_acc, t1_prop, fstate.tau1),
                tau4=jnp.where(do_acc, t4_prop, fstate.tau4),
            )
            acc_flex = ap
        else:
            m_cur = latent_scores(theta, tr)

        sigma_eps = jnp.exp(fstate.log_sigma)
        inv_s2 = 1.0 / (sigma_eps * sigma_eps)

        # Step 1: Draw y* | theta, y via exact extreme-tail Robert (1995) truncated normal
        if flex:
            lo_tbl = jnp.array([0.0, fstate.tau1, 2.5, 3.5, fstate.tau4], dtype=jnp.float64)
            hi_tbl = jnp.array([fstate.tau1, 2.5, 3.5, fstate.tau4, 0.0], dtype=jnp.float64)
            y0 = tr.y_int - 1
            tlo = lo_tbl[y0]
            thi = hi_tbl[y0]
        else:
            tlo = tr.tau_lo
            thi = tr.tau_hi

        ystar = sample_truncnorm_exact_f64(k_y, m_cur, sigma_eps, tlo, thi, tr.is_c1, tr.is_c5)
        ys_pad = jnp.concatenate([ystar, jnp.zeros((pad,), dtype=jnp.float64)]).reshape((config.edge_chunks, ch_len))

        # Step 2: Update all I users (a_i, u_i) in parallel
        Vf = jnp.concatenate([jnp.ones((J, 1), dtype=jnp.float64), theta.V], axis=1)
        a_new, U_new = _albert_chib_block_update(
            Vf, theta.b, ys_pad, i_pad, j_pad, I, inv_s2, lam0_diag, tr.mu0, k_u
        )

        # Step 3: Update all J movies (b_j, v_j) in parallel
        Uf = jnp.concatenate([jnp.ones((I, 1), dtype=jnp.float64), U_new], axis=1)
        b_new, V_new = _albert_chib_block_update(
            Uf, a_new, ys_pad, j_pad, i_pad, J, inv_s2, lam0_diag, tr.mu0, k_v
        )
        return OrdinalParams(a=a_new, b=b_new, U=U_new, V=V_new), fstate, acc_flex

    @partial(jax.jit, static_argnames=("n_steps",))
    def run_burnin_chunk(theta0: OrdinalParams, fs0: _FlexState, key: jax.Array, n_steps: int = 200):
        def body(carry, idx):
            th, fs = carry
            th_n, fs_n, af = _one_gibbs_sweep(th, fs, jr.fold_in(key, idx))
            return (th_n, fs_n), af

        (th_f, fs_f), afs = jax.lax.scan(body, (theta0, fs0), jnp.arange(n_steps))
        return th_f, fs_f, jnp.mean(afs)

    @jax.jit
    def run_thin_step(theta0: OrdinalParams, fs0: _FlexState, key: jax.Array):
        def body(carry, idx):
            th, fs = carry
            th_n, fs_n, af = _one_gibbs_sweep(th, fs, jr.fold_in(key, idx))
            return (th_n, fs_n), af

        (th_f, fs_f), afs = jax.lax.scan(body, (theta0, fs0), jnp.arange(config.thin))
        sigma_eps = jnp.exp(fs_f.log_sigma)
        # Evaluate test & val 5-class probabilities, training likelihoods, and 32-probe diagnostics
        m_va = latent_scores(th_f, va)
        P_va = ordinal_all_class_probs(m_va, sigma0=sigma_eps, tau1=fs_f.tau1, tau4=fs_f.tau4)
        m_te = latent_scores(th_f, te)
        P_te = ordinal_all_class_probs(m_te, sigma0=sigma_eps, tau1=fs_f.tau1, tau4=fs_f.tau4)
        m_tr = latent_scores(th_f, tr)
        if flex:
            p_tr, lp_tr = ordinal_prob_dynamic_cuts(m_tr, tr.y_int, sigma_eps, fs_f.tau1, fs_f.tau4)
        else:
            p_tr = ordinal_prob_from_scores(m_tr, tr, sigma0=prior.sigma0)
            lp_tr, _ = ordinal_logp_and_dlogp_dm(m_tr, tr, sigma0=prior.sigma0)
        log_post = jnp.sum(lp_tr) + log_prior(th_f, prior)
        # 32 held-out rating probabilities for rotation-invariant R-hat
        m_pr = te.mu0 + th_f.a[probe_i] + th_f.b[probe_j] + jnp.sum(th_f.U[probe_i] * th_f.V[probe_j], axis=-1)
        P_pr = ordinal_all_class_probs(m_pr, sigma0=sigma_eps, tau1=fs_f.tau1, tau4=fs_f.tau4)
        p_pr = P_pr[jnp.arange(32), probe_y - 1]
        diag = jnp.concatenate([jnp.array([log_post, sigma_eps, fs_f.tau1, fs_f.tau4], dtype=jnp.float64), p_pr])
        return th_f, fs_f, P_va, P_te, p_tr, diag, jnp.mean(afs)

    # Accumulators across chains
    P_val_sum = np.zeros((ds.n_val, 5), dtype=np.float64)
    P_test_sum = np.zeros((ds.n_test, 5), dtype=np.float64)
    z_train_sum = np.zeros((ds.n_train,), dtype=np.float64)
    diag_chains = np.empty((config.n_chains, n_keep_per_chain, 36), dtype=np.float64)
    flex_accs = []

    saved_draws = []
    draws_per_chain_to_save = max(1, config.save_n_draws // config.n_chains)
    save_stride = max(1, n_keep_per_chain // draws_per_chain_to_save)

    root_key = jr.key(200_000 + int(config.seed) * 100 + (50 if flex else D))
    for ch in range(config.n_chains):
        k_ch = jr.fold_in(root_key, ch)
        k_init, k_burn, k_prod = jr.split(k_ch, 3)
        th = sample_prior(k_init, I, J, prior)
        fs = _FlexState(
            log_sigma=jnp.float64(math.log(prior.sigma0)),
            tau1=jnp.float64(prior.tau1),
            tau4=jnp.float64(prior.tau4),
        )

        # Burn-in in chunks of 200
        n_b_chunks = config.n_burnin // 200
        rem_b = config.n_burnin - n_b_chunks * 200
        for bc in range(n_b_chunks):
            th, fs, _ = run_burnin_chunk(th, fs, jr.fold_in(k_burn, bc), n_steps=200)
        if rem_b > 0:
            th, fs, _ = run_burnin_chunk(th, fs, jr.fold_in(k_burn, 9999), n_steps=rem_b)
        jax.block_until_ready(th.a)

        # Production sweeps thinned by config.thin
        P_va_ch = jnp.zeros((ds.n_val, 5), dtype=jnp.float64)
        P_te_ch = jnp.zeros((ds.n_test, 5), dtype=jnp.float64)
        z_tr_ch = jnp.zeros((ds.n_train,), dtype=jnp.float64)
        for s_i in range(n_keep_per_chain):
            th, fs, P_va_s, P_te_s, p_tr_s, d_s, af_s = run_thin_step(th, fs, jr.fold_in(k_prod, s_i))
            P_va_ch = P_va_ch + P_va_s
            P_te_ch = P_te_ch + P_te_s
            z_tr_ch = z_tr_ch + p_tr_s
            diag_chains[ch, s_i] = np.asarray(d_s, dtype=np.float64)
            flex_accs.append(float(af_s))
            if (s_i + 1) % save_stride == 0 and len(saved_draws) < config.save_n_draws:
                saved_draws.append(
                    (
                        np.asarray(th.a, dtype=np.float64),
                        np.asarray(th.b, dtype=np.float64),
                        np.asarray(th.U, dtype=np.float64),
                        np.asarray(th.V, dtype=np.float64),
                    )
                )

        jax.block_until_ready(P_te_ch)
        P_val_sum += np.asarray(P_va_ch, dtype=np.float64)
        P_test_sum += np.asarray(P_te_ch, dtype=np.float64)
        z_train_sum += np.asarray(z_tr_ch, dtype=np.float64)
        ch_nll_te = float(-np.mean(np.log(np.maximum(np.asarray(P_te_ch)[np.arange(ds.n_test), ds.test_y - 1] / n_keep_per_chain, 1e-300))))
        print(
            f"  [{label}] chain {ch + 1}/{config.n_chains} done | chain test NLL={ch_nll_te:.5f} | "
            f"sigma_eps={diag_chains[ch, -1, 1]:.4f}, tau1={diag_chains[ch, -1, 2]:.4f}, tau4={diag_chains[ch, -1, 3]:.4f} | "
            f"elapsed={time.perf_counter() - t0:.1f}s",
            flush=True,
        )

    tot_draws = float(config.n_chains * n_keep_per_chain)
    P_val = P_val_sum / tot_draws
    P_test = P_test_sum / tot_draws
    z_train = z_train_sum / tot_draws
    wall = time.perf_counter() - t0

    val_nll = float(-np.mean(np.log(np.maximum(P_val[np.arange(ds.n_val), ds.val_y - 1], 1e-300))))
    test_nll = float(-np.mean(np.log(np.maximum(P_test[np.arange(ds.n_test), ds.test_y - 1], 1e-300))))
    print(
        f"[{label}] DONE ({int(tot_draws)} draws) | val NLL={val_nll:.5f} | test NLL={test_nll:.5f} | wall={wall:.1f}s",
        flush=True,
    )

    out: Dict[str, Any] = {
        "method": label,
        "rank": D,
        "flex": bool(flex),
        "n_chains": config.n_chains,
        "total_draws": int(tot_draws),
        "P_val": P_val,
        "P_test": P_test,
        "z_train": z_train,
        "val_nll": val_nll,
        "test_nll": test_nll,
        "diag_chains": diag_chains,
        "wall_seconds": float(wall),
        "saved_draws": saved_draws,
    }
    if flex:
        out["flex_accept_rate"] = float(np.mean(flex_accs))
        out["sigma_eps_mean"] = float(np.mean(diag_chains[:, :, 1]))
        out["sigma_eps_sd"] = float(np.std(diag_chains[:, :, 1]))
        out["tau1_mean"] = float(np.mean(diag_chains[:, :, 2]))
        out["tau1_sd"] = float(np.std(diag_chains[:, :, 2]))
        out["tau4_mean"] = float(np.mean(diag_chains[:, :, 3]))
        out["tau4_sd"] = float(np.std(diag_chains[:, :, 3]))
    return out


# ---------------------------------------------------------------------------
# Tempered-Bayes-10: 4 Chains of HMC + Moves 1--4 at alpha = lam_val / n (§3.2)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TemperedBayesConfig:
    n_chains: int = 4
    n_warmup: int = 1_500
    n_sweeps: int = 3_000
    thin: int = 6             # 4 * 500 = 2000 draws
    hmc_leapfrog: int = 4
    k_grid: int = 4
    target_accept: float = 0.65
    eps_init: float = 0.25
    n_grid: int = 96
    grid_chunk: int = 48
    seed: int = 0


def run_tempered_bayes(
    ds: MovieLensDataset,
    prior: PriorSpec,
    sigma_metric: OrdinalParams,
    alpha: float,
    config: TemperedBayesConfig = TemperedBayesConfig(),
    label: str = "Tempered-Bayes-10",
) -> Dict[str, Any]:
    """Sample Tempered-Bayes-10 posterior proportional to Pi(theta) * prod p_theta(y_e)^alpha
    using 4 independent chains of preconditioned HMC + Moves 1--4 (§3.2).
    """
    t0 = time.perf_counter()
    tr, va, te = build_train_val_test_edges(ds)
    I, J = ds.I, ds.J
    assert config.n_sweeps % config.thin == 0
    n_keep = config.n_sweeps // config.thin

    probe_i = jnp.asarray(ds.test_i[ds.rhat_probe_idx], dtype=jnp.int32)
    probe_j = jnp.asarray(ds.test_j[ds.rhat_probe_idx], dtype=jnp.int32)
    probe_y = jnp.asarray(ds.test_y[ds.rhat_probe_idx], dtype=jnp.int32)

    @partial(jax.jit, static_argnames=("n_steps",))
    def run_warmup_chunk(th0, da0, key, step_offset, n_steps: int = 100):
        def body(carry, local_i):
            th, da = carry
            step_t = step_offset + local_i
            k_h, k_g = jr.split(jr.fold_in(key, local_i))
            eps = jnp.exp(da.log_eps)
            th, m, lp, ap = hmc_step_tempered_bayes(
                th, alpha, sigma_metric, eps, tr, prior, k_h, n_leapfrog=config.hmc_leapfrog
            )
            da = update_dual_avg(da, ap, target_accept=config.target_accept)
            do_grid = ((step_t + 1) % config.k_grid) == 0
            th, m, lp, _ = jax.lax.cond(
                do_grid,
                lambda x: bipartite_grid_and_gauge_sweep_tempered_bayes(
                    x[0], x[1], x[2], alpha, tr, prior, k_g, n_grid=config.n_grid, grid_chunk=config.grid_chunk
                ),
                lambda x: (x[0], x[1], x[2], jnp.zeros(5, dtype=jnp.float64)),
                (th, m, lp),
            )
            return (th, da), ap

        (th_f, da_f), aps = jax.lax.scan(body, (th0, da0), jnp.arange(n_steps))
        return th_f, da_f, jnp.mean(aps)

    @jax.jit
    def run_prod_thin(th0, eps_frozen, key, step_offset):
        def body(th, local_i):
            step_t = step_offset + local_i
            k_h, k_g = jr.split(jr.fold_in(key, local_i))
            th, m, lp, ap = hmc_step_tempered_bayes(
                th, alpha, sigma_metric, eps_frozen, tr, prior, k_h, n_leapfrog=config.hmc_leapfrog
            )
            do_grid = ((step_t + 1) % config.k_grid) == 0
            th, m, lp, _ = jax.lax.cond(
                do_grid,
                lambda x: bipartite_grid_and_gauge_sweep_tempered_bayes(
                    x[0], x[1], x[2], alpha, tr, prior, k_g, n_grid=config.n_grid, grid_chunk=config.grid_chunk
                ),
                lambda x: (x[0], x[1], x[2], jnp.zeros(5, dtype=jnp.float64)),
                (th, m, lp),
            )
            return th, ap

        th_f, aps = jax.lax.scan(body, th0, jnp.arange(config.thin))
        P_va = ordinal_all_class_probs(latent_scores(th_f, va), sigma0=prior.sigma0)
        P_te = ordinal_all_class_probs(latent_scores(th_f, te), sigma0=prior.sigma0)
        m_tr = latent_scores(th_f, tr)
        lp_tr, _ = ordinal_logp_and_dlogp_dm(m_tr, tr, sigma0=prior.sigma0)
        lq = alpha * jnp.sum(lp_tr) + log_prior(th_f, prior)
        m_pr = te.mu0 + th_f.a[probe_i] + th_f.b[probe_j] + jnp.sum(th_f.U[probe_i] * th_f.V[probe_j], axis=-1)
        P_pr = ordinal_all_class_probs(m_pr, sigma0=prior.sigma0)
        p_pr = P_pr[jnp.arange(32), probe_y - 1]
        diag = jnp.concatenate([jnp.array([lq], dtype=jnp.float64), p_pr])
        return th_f, P_va, P_te, diag, jnp.mean(aps)

    P_val_sum = np.zeros((ds.n_val, 5), dtype=np.float64)
    P_test_sum = np.zeros((ds.n_test, 5), dtype=np.float64)
    diag_chains = np.empty((config.n_chains, n_keep, 33), dtype=np.float64)
    hmc_accs = []
    eps_list = []

    root_key = jr.key(250_000 + int(config.seed) * 100)
    for ch in range(config.n_chains):
        k_init, k_w, k_p = jr.split(jr.fold_in(root_key, ch), 3)
        th = sample_prior(k_init, I, J, prior)
        da = init_dual_avg(config.eps_init)
        n_wc = config.n_warmup // 100
        for wc in range(n_wc):
            th, da, _ = run_warmup_chunk(th, da, jr.fold_in(k_w, wc), jnp.int32(wc * 100), n_steps=100)
        eps_frozen = jnp.exp(da.log_eps_bar)
        eps_list.append(float(eps_frozen))

        P_va_ch = jnp.zeros((ds.n_val, 5), dtype=jnp.float64)
        P_te_ch = jnp.zeros((ds.n_test, 5), dtype=jnp.float64)
        for s_i in range(n_keep):
            th, P_va_s, P_te_s, d_s, ap_s = run_prod_thin(
                th, eps_frozen, jr.fold_in(k_p, s_i), jnp.int32(config.n_warmup + s_i * config.thin)
            )
            P_va_ch = P_va_ch + P_va_s
            P_te_ch = P_te_ch + P_te_s
            diag_chains[ch, s_i] = np.asarray(d_s, dtype=np.float64)
            hmc_accs.append(float(ap_s))
        jax.block_until_ready(P_te_ch)
        P_val_sum += np.asarray(P_va_ch, dtype=np.float64)
        P_test_sum += np.asarray(P_te_ch, dtype=jnp.float64)
        print(
            f"  [{label}] chain {ch + 1}/{config.n_chains} | eps={float(eps_frozen):.4f} "
            f"acc={np.mean(hmc_accs[-n_keep:]):.3f} | elapsed={time.perf_counter() - t0:.1f}s",
            flush=True,
        )

    tot = float(config.n_chains * n_keep)
    P_val = P_val_sum / tot
    P_test = P_test_sum / tot
    val_nll = float(-np.mean(np.log(np.maximum(P_val[np.arange(ds.n_val), ds.val_y - 1], 1e-300))))
    test_nll = float(-np.mean(np.log(np.maximum(P_test[np.arange(ds.n_test), ds.test_y - 1], 1e-300))))
    wall = time.perf_counter() - t0
    print(f"[{label}] DONE (alpha={alpha}) | val NLL={val_nll:.5f} | test NLL={test_nll:.5f} | wall={wall:.1f}s", flush=True)
    return {
        "method": label,
        "alpha": float(alpha),
        "n_chains": config.n_chains,
        "total_draws": int(tot),
        "P_val": P_val,
        "P_test": P_test,
        "val_nll": val_nll,
        "test_nll": test_nll,
        "hmc_accept": float(np.mean(hmc_accs)),
        "eps_frozen_mean": float(np.mean(eps_list)),
        "diag_chains": diag_chains,
        "wall_seconds": float(wall),
    }
