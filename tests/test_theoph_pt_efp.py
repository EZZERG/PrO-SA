"""Exactness, detailed-balance, and smoke tests for Theophylline Adaptive-Ladder
DEO-NRPT-GHMC (`EFP-NRPT-GHMC`) and matched untempered `EFP-inf-GHMC`.
"""

from __future__ import annotations

import math
import pro_efp.config  # noqa: F401
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np

from pro_efp.exp_theoph import make_theoph_model_and_ref
from pro_efp.theoph_pt_efp import (
    TheophEFPGHMCConfig,
    TheophPTEFPConfig,
    adapt_ladder_syed_jnp,
    build_theoph_diag_precond,
    eval_tilt_and_grad_zeta_theoph,
    inf_ghmc_step_theoph,
    make_theoph_efp_inf_ghmc_single_fn,
    make_theoph_pt_efp_single_fn,
)


def test_theoph_tilt_grad_and_n1_barrier_exactness() -> None:
    """Verify analytic whitened tilt gradient matches JAX autodiff and N=1 barrier is exact."""
    rng = np.random.default_rng(7)
    for tier in ("bateman", "mm_ode"):
        model, _, ref, _ = make_theoph_model_and_ref(tier=tier, mode="pointwise")
        z_tilde = np.exp(ref["log_z_star"] - model._log_norm_phi)
        inv_z = jnp.asarray((model.lam / float(model.n)) / np.maximum(z_tilde, 1e-4), dtype=jnp.float64)

        for zeta_np in [
            np.zeros(3, dtype=np.float64),
            np.array([1.2, -0.5, 0.4], dtype=np.float64),
            rng.normal(size=3),
        ]:
            zeta = jnp.asarray(zeta_np, dtype=jnp.float64)

            def _psi_only(z):
                psi, _, _ = eval_tilt_and_grad_zeta_theoph(z, inv_z, model, use_barrier=False)
                return psi

            g_ad = jax.grad(_psi_only)(zeta)
            psi_f, g_f, phi_f = eval_tilt_and_grad_zeta_theoph(zeta, inv_z, model, use_barrier=False)
            psi_t, g_t, phi_t = eval_tilt_and_grad_zeta_theoph(zeta, inv_z, model, use_barrier=True)

            assert float(jnp.max(jnp.abs(g_ad - g_f))) < 1e-11, f"tier={tier} grad mismatch"
            assert float(jnp.abs(psi_f - psi_t)) == 0.0
            assert float(jnp.max(jnp.abs(g_f - g_t))) < 1e-14
            assert float(jnp.max(jnp.abs(phi_f - phi_t))) == 0.0


def test_syed_ladder_jnp_matches_numpy() -> None:
    """Pure-JAX Syed ladder update matches the numpy reference implementation."""
    from pro_efp.rollcall.qz_samplers import _adapt_ladder_syed

    taus = np.linspace(0.0, 1.0, 6) ** 2.5
    sw = np.array([0.35, 0.55, 0.72, 0.85, 0.90], dtype=np.float64)
    ref_out = _adapt_ladder_syed(taus, sw)
    jnp_out = np.asarray(adapt_ladder_syed_jnp(jnp.asarray(taus), jnp.asarray(sw)), dtype=np.float64)
    assert np.allclose(jnp_out, ref_out, atol=1e-14, rtol=1e-14)
    assert jnp_out[0] == 0.0 and jnp_out[-1] == 1.0
    assert np.all(np.diff(jnp_out) >= 1e-6)


def test_inf_ghmc_exact_detailed_balance_vs_gl_reference() -> None:
    """Validate exact detailed balance of exact-prior-split diagonal `inf-GHMC`
    with heterogeneous omega_k (spanning <1 and >1), step_jitter=0.15, and gamma_mom=0.0
    against the converged 3D GL reference Q* on Theophylline Bateman.
    """
    model, _, ref, _ = make_theoph_model_and_ref(tier="bateman", mode="pointwise")
    z_tilde_star = np.exp(ref["log_z_star"] - model._log_norm_phi)
    inv_z = jnp.asarray((model.lam / float(model.n)) / z_tilde_star, dtype=jnp.float64)

    # Compute exact Q* mean, variance, and fast-absorber mass w*(A) on the GL grid
    nodes = ref["nodes_1d"]
    p_margs = [ref["p_ka_star"], ref["p_ke_star"], ref["p_V_star"]]
    mean_true = np.array([np.sum(p * x) for p, x in zip(p_margs, nodes)], dtype=np.float64)
    var_true = np.array(
        [np.sum(p * (x - m) ** 2) for p, x, m in zip(p_margs, nodes, mean_true)],
        dtype=np.float64,
    )
    wA_true = float(ref["w_star_A"])

    # Heterogeneous omega_k spanning both <1 and >1 to test exact H_0 rotation invariance
    omega = jnp.asarray([1.15, 0.65, 0.45], dtype=jnp.float64)
    delta = jnp.float64(0.30)
    tau = jnp.float64(1.0)
    K = 64

    @jax.jit
    def run_chains(z0, p0, key):
        def step_one(carry, idx):
            z, p = carry
            ks = jr.split(jr.fold_in(key, idx), K)
            zn, pn, _, _, ap = jax.vmap(
                lambda zi, pi, ki: inf_ghmc_step_theoph(
                    zi, pi, inv_z, tau, delta, omega, ki, model,
                    l_lf=5, gamma_mom=0.0, step_jitter=0.15, use_barrier=False,
                )
            )(z, p, ks)
            return (zn, pn), (zn, jnp.mean(ap))

        _, (zs, aps) = jax.lax.scan(step_one, (z0, p0), jnp.arange(2500))
        return zs[500:], jnp.mean(aps)

    z0 = jr.normal(jr.PRNGKey(1), shape=(K, 3), dtype=jnp.float64)
    p0 = jr.normal(jr.PRNGKey(2), shape=(K, 3), dtype=jnp.float64)
    zs_out, mean_acc = run_chains(z0, p0, jr.PRNGKey(2026))
    th_samples = (
        np.asarray(model.mu_0)[None, :]
        + np.asarray(zs_out, dtype=np.float64).reshape((-1, 3)) * np.asarray(model.sigma_0)[None, :]
    )

    mean_mc = np.mean(th_samples, axis=0)
    var_mc = np.var(th_samples, axis=0)
    wA_mc = float(np.mean(th_samples[:, 0] > math.log(3.0)))

    assert float(mean_acc) > 0.55
    assert float(np.max(np.abs(mean_mc - mean_true))) < 0.02, f"mean {mean_mc} vs {mean_true}"
    assert float(np.max(np.abs(var_mc - var_true))) < 0.02, f"var {var_mc} vs {var_true}"
    assert abs(wA_mc - wA_true) < 0.015, f"wA {wA_mc} vs {wA_true}"


def test_theoph_pt_efp_and_inf_ghmc_smoke() -> None:
    """End-to-end smoke test for both tiers, N=1 and N=2, with and without N=1 barrier."""
    for tier in ("bateman", "mm_ode"):
        model, _, ref, _ = make_theoph_model_and_ref(tier=tier, mode="pointwise")
        pc = build_theoph_diag_precond(model)
        d_blend = pc["d_blend"]
        assert d_blend.shape == (3,)
        assert np.all(d_blend > 0.0)

        cfg_pt = TheophPTEFPConfig(
            n_cold=1, n_rungs=4, n_iters=300, n_inner=1, l_lf=3,
            gain_c=2.0, gain_beta=1.0, gain_b=50.0, use_n1_barrier=True,
        )
        fn_pt = jax.jit(make_theoph_pt_efp_single_fn(model, d_blend, cfg_pt, checkpoints=(150, 300)))
        out_pt = fn_pt(jr.PRNGKey(10))
        assert not bool(out_pt["failed"])
        assert np.all(np.isfinite(np.asarray(out_pt["log_z_bar_final"])))
        assert int(out_pt["n_z_bar_floored"]) == 0
        assert float(out_pt["min_swap_tail"]) > 0.30
        assert int(out_pt["round_trips_tail"]) > 0

        cfg_inf = TheophEFPGHMCConfig(
            n_particles=2, n_iters=300, n_inner=1, l_lf=3,
            gain_c=2.0, gain_beta=1.0, gain_b=50.0, use_n1_barrier=False,
        )
        fn_inf = jax.jit(make_theoph_efp_inf_ghmc_single_fn(model, d_blend, cfg_inf, checkpoints=(150, 300)))
        out_inf = fn_inf(jr.PRNGKey(11))
        assert not bool(out_inf["failed"])
        assert np.all(np.isfinite(np.asarray(out_inf["log_z_bar_final"])))
        assert int(out_inf["n_z_bar_floored"]) == 0
