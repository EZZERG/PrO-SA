"""Unit and Stage 0 verification tests for the Theophylline PK & ODE experiments."""

from __future__ import annotations

import math
import pro_efp.config  # noqa: F401
import jax
import jax.numpy as jnp
import numpy as np

from pro_efp.data import get_theoph_dataset
from pro_efp.models import TheophModel
from pro_efp.metrics import bregman_div_from_log_np, theoph_evaluate_tilt_metrics_batched
from pro_efp.exp_theoph import make_theoph_model_and_ref


def test_theoph_dataset_and_filtering():
    ds = get_theoph_dataset()
    assert int(ds["S"]) == 12
    assert int(ds["M"]) == 10
    assert int(ds["n"]) == 120
    assert np.all(ds["time"] > 0.0), "All filtered observation times must be strictly positive (t > 0)"
    assert ds["block_weights"].shape == (36, 120)
    assert np.allclose(np.sum(ds["block_weights"], axis=1), 1.0)
    assert ds["theta_nls_bateman"].shape == (12, 3)
    assert ds["theta_nls_mm_ode"].shape == (12, 3)
    # Check physiological ordering ka > ke on all 12 NLS fits
    assert np.all(ds["theta_nls_bateman"][:, 0] > ds["theta_nls_bateman"][:, 1])
    assert np.all(ds["theta_nls_mm_ode"][:, 0] > ds["theta_nls_mm_ode"][:, 1])


def test_theoph_models_gradients_and_limit():
    ds = get_theoph_dataset()
    test_points = [
        jnp.array([math.log(1.5), math.log(0.08), math.log(0.45)], dtype=jnp.float64),
        jnp.array([1.2, -2.2, -0.6], dtype=jnp.float64),
        jnp.array([-1.2, -1.2 + 2e-6, -0.8], dtype=jnp.float64),  # inside |t1 - t2| < 1e-5 limit
    ]
    for tier in ("bateman", "mm_ode"):
        for mode in ("pointwise", "windowed"):
            model = TheophModel(ds, tier=tier, mode=mode)
            for th in test_points:
                lp, glp = model.log_phi_and_grad(th)
                glp_auto = jax.jacrev(model.log_phi)(th)
                assert lp.shape == (model.n,)
                assert glp.shape == (model.n, 3)
                assert jnp.all(jnp.isfinite(lp))
                assert jnp.all(jnp.isfinite(glp))
                max_err = float(jnp.max(jnp.abs(glp - glp_auto)))
                assert max_err < 1e-11, f"tier={tier} mode={mode} grad error {max_err}"


def test_theoph_3d_quadrature_reference_and_g_decomposition():
    for tier in ("bateman", "mm_ode"):
        _, _, ref, pre = make_theoph_model_and_ref(tier=tier, mode="pointwise")
        assert float(ref["rel_residual"]) < 1e-13
        assert abs(float(ref["cov_90_star"]) - 0.90) <= 0.05
        assert float(ref["cov_90_star"]) > float(ref["cov_90_temp"]) + 0.15

        # Verify exact G-decomposition identity at a perturbed log_z on the 3D quadrature grid:
        # G(z) = KL(Q_z || Q*) + KL(Q* || Q_z) + lam D_L(mu(z), z*) + lam D_L(z*, z)
        log_z_star = ref["log_z_star"]
        rng = np.random.default_rng(42)
        log_z_pert = log_z_star + rng.normal(0.0, 0.25, size=log_z_star.shape)
        m = theoph_evaluate_tilt_metrics_batched(log_z_pert[None, :], ref, pre)[0]

        lam = float(ref["lam"])
        # Recompute log_mu(z) on grid to check D_L(mu(z), z*)
        ratios = np.exp(pre["log_Phi"] - log_z_pert[None, :])
        ell = (lam / float(log_z_star.shape[0])) * np.sum(ratios, axis=1)
        log_wq = pre["log_w"] + ell - float(jax.nn.logsumexp(pre["log_w"] + ell))
        log_mu_z = np.asarray(jax.nn.logsumexp(log_wq[:, None] + pre["log_Phi"], axis=0))

        d_mu_zstar = bregman_div_from_log_np(log_mu_z, log_z_star)
        d_zstar_z = bregman_div_from_log_np(log_z_star, log_z_pert)
        rhs = m["kl_fwd"] + m["kl_rev"] + lam * d_mu_zstar + lam * d_zstar_z
        rel_err = abs(m["G"] - rhs) / max(abs(m["G"]), 1e-30)
        assert rel_err < 1e-12, f"G-decomposition relative error {rel_err}"
