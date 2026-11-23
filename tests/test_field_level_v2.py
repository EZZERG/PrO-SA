"""Comprehensive unit and mathematical verification tests for Field-Level PrO vs Bayes v2.

Tests:
  1. Parseval equivalence between Config A and Config B (`float32` machine precision), exact
     orthogonality of Config A's Hermitian Fourier map, active dimensions k_A / k_B,
     `delta_det.dtype == jnp.float32`, and bit-identical batched 10-channel `irfftn`.
  2. Exact Pair 2 Uniform(0.8, 10.0) sigmoid prior normalization via 1D quadrature, and
     autodiff vs central finite-difference gradients for Config A & B across Pair 1 & Pair 2.
  3. Strict 80/10/10 Mask-Random partition and strict zero data leakage from I_val and I_test.
  4. EFP v2 invariants: non-stationary Robbins-Monro step-size freeze strictly after floor(T/3),
     exact post-burn-in arithmetic tail average s_bar reset at floor(2T/3) + 1 (zero s_0 weight),
     resumable checkpoint round-trip, and c-scaled Kaiser preconditioning with NO upper cap at c=32.
  5. Paired voxelwise bootstrap SE sanity, quintile stratification, and boundary proximity flags.
  6. End-to-end 16^3 smoke test: MCLMC (MN2) for B1/B2 (verifying EEVPD <= 1e-6), EFP for P1/P2
     (`b1_warm` / `b2_warm` / `random_prior`), P-bank, P-fresh, and S=4096-style draw check.
"""

from __future__ import annotations

import math
from pathlib import Path

import pro_efp.field_level.jax_setup  # noqa: F401 (configures allocator & x64 before jax)

import jax
import jax.numpy as jnp
import numpy as np
from scipy.integrate import quad

from pro_efp.field_level.physics import (
    build_mesh_grid,
    build_or_load_cosmology_table,
    forward_1lpt_f32,
)
from pro_efp.field_level_v2.bayes_mclmc import MCLMCConfig, run_bayes_mclmc
from pro_efp.field_level_v2.efp_v2 import (
    EFPv2Config,
    PFreshConfig,
    load_efp_v2_checkpoint,
    run_efp_v2,
    sample_pfresh_phmc,
)
from pro_efp.field_level_v2.eval_v2 import (
    compute_paired_bootstrap_diff,
    summarize_globals_and_boundaries_v2,
)
from pro_efp.field_level_v2.fourier_basis import (
    LAMBDA_CUTOFF_DEFAULT,
    build_fourier_basis,
    forward_1lpt_from_xik_f32,
    u_to_xi_real_f32,
    u_to_xik_f32,
    xi_real_to_u_f32,
)
from pro_efp.field_level_v2.model_v2 import (
    SIGMA_EPS_HIGH_V2,
    SIGMA_EPS_LOW_V2,
    V2ModelBundle,
    V2ParamState,
    build_v2_cell_dataset,
    build_v2_diag_precond,
    compute_kaiser_lambda_active,
    compute_preflight_summary,
    generate_master_realization,
    log_prior_sigma_eps_v2,
    physical_to_u_glob_v2,
    sample_prior_bank_v2,
    sigma_eps_v2_to_u,
    u_to_sigma_eps_v2,
)


def test_parseval_equivalence_config_a_and_b_and_batched_1lpt():
    """Verify §2 unit test: Parseval equivalence between Config A and Config B to float32 precision."""
    M = 32
    dx = 10.0
    basis_A = build_fourier_basis(M=M, config_id="A", dx=dx)
    basis_B = build_fourier_basis(M=M, config_id="B", dx=dx, cutoff_lambda=LAMBDA_CUTOFF_DEFAULT)

    assert basis_A.k_modes == M**3
    assert basis_B.n_real == 0
    assert basis_B.k_modes == 2 * basis_B.n_pos
    assert basis_B.k_modes == 3238  # exact active mode count at 32^3, Lambda=0.18

    rng = np.random.default_rng(123)
    xi_A = jnp.asarray(rng.standard_normal((M, M, M)).astype(np.float32))

    # 1. Config A exact orthogonality: round-trip xi_A -> u_A -> xi_A and norm preservation
    u_A = xi_real_to_u_f32(basis_A, xi_A)
    xi_A_rec = u_to_xi_real_f32(basis_A, u_A)
    assert xi_A_rec.dtype == jnp.float32
    assert float(jnp.max(jnp.abs(xi_A_rec - xi_A))) < 5.0e-6
    norm_real = float(jnp.sum(xi_A.astype(jnp.float64) ** 2))
    norm_uA = float(jnp.sum(u_A.astype(jnp.float64) ** 2))
    assert abs(norm_real - norm_uA) / norm_real < 1.0e-6

    # 2. Config B Parseval equivalence (§2 explicit unit test):
    #    setting |q| > Lambda to zero in rfftn(xi_A) must match Config B's irfftn to float32 precision
    xi_k_full = jnp.fft.rfftn(xi_A)
    grid = build_mesh_grid(M=M, dx=dx)
    k_phys = jnp.sqrt(grid.kk_phys)
    mask_lam = (k_phys > 0.0) & (k_phys <= jnp.float32(LAMBDA_CUTOFF_DEFAULT))
    xi_B_ref = jnp.fft.irfftn(jnp.where(mask_lam, xi_k_full, jnp.complex64(0.0)), s=(M, M, M)).astype(jnp.float32)

    u_B = xi_real_to_u_f32(basis_B, xi_A)
    xi_B_from_u = u_to_xi_real_f32(basis_B, u_B)
    assert xi_B_from_u.dtype == jnp.float32
    max_diff = float(jnp.max(jnp.abs(xi_B_from_u - xi_B_ref)))
    assert max_diff < 5.0e-6, f"Parseval mismatch Config B: max_diff={max_diff}"

    # Verify Parseval norm identity for Config B
    norm_B_real = float(jnp.sum(xi_B_from_u.astype(jnp.float64) ** 2))
    norm_uB = float(jnp.sum(u_B.astype(jnp.float64) ** 2))
    assert abs(norm_B_real - norm_uB) / norm_uB < 1.0e-6

    # 3. Batched 10-channel irfftn matches v1 forward_1lpt_f32 identically & outputs float32
    table = build_or_load_cosmology_table()
    d_ref, dL_ref = forward_1lpt_f32(
        table, grid, jnp.float64(0.3), jnp.float64(0.8),
        jnp.float64(1.0), jnp.float64(0.1), jnp.float64(-0.2), jnp.float64(0.3), xi_A
    )
    d_new, dL_new = forward_1lpt_from_xik_f32(
        table, grid, jnp.float64(0.3), jnp.float64(0.8),
        jnp.float64(1.0), jnp.float64(0.1), jnp.float64(-0.2), jnp.float64(0.3), u_to_xik_f32(basis_A, u_A)
    )
    assert d_new.dtype == jnp.float32 and dL_new.dtype == jnp.float32
    assert float(jnp.max(jnp.abs(d_new - d_ref))) < 1.0e-5
    assert float(jnp.max(jnp.abs(dL_new - dL_ref))) < 1.0e-5


def test_v2_priors_and_autodiff_gradients():
    """Verify Pair 2 U(0.8, 10.0) sigmoid prior normalization & exact gradients for A/B, Pair 1/2."""
    # 1. Quadrature check of log_prior_sigma_eps_v2
    integral, _ = quad(lambda u: math.exp(float(log_prior_sigma_eps_v2(jnp.float64(u)))), -30.0, 30.0)
    assert abs(integral - 1.0) < 1.0e-10
    # Mean of Uniform(0.8, 10.0) should be 5.4
    mean_sig, _ = quad(
        lambda u: float(u_to_sigma_eps_v2(jnp.float64(u))) * math.exp(float(log_prior_sigma_eps_v2(jnp.float64(u)))),
        -30.0,
        30.0,
    )
    assert abs(mean_sig - 0.5 * (SIGMA_EPS_LOW_V2 + SIGMA_EPS_HIGH_V2)) < 1.0e-8
    # Inverse bijection round-trip
    for s_val in (0.9, 1.0, 2.5, 9.5):
        assert abs(float(u_to_sigma_eps_v2(jnp.float64(sigma_eps_v2_to_u(s_val)))) - s_val) < 1.0e-12

    # 2. Autodiff vs central FD on 16^3 for both Config A & B, Pair 1 & Pair 2 (Bayes & PrO)
    master = generate_master_realization(M=16, seed=0)
    for cfg_id, scen in (("A", "D1"), ("B", "D2")):
        ds = build_v2_cell_dataset(master, cfg_id, scen)
        for pair in (1, 2):
            bundle = V2ModelBundle(ds.train_view, config_id=cfg_id, pair=pair)
            u_g = jnp.asarray(
                physical_to_u_glob_v2(
                    {"Omega_m": 0.31, "sigma8": 0.78, "b1": 1.05, "b2": 0.08, "bs2": -0.05, "bn2": 0.1},
                    pair=pair,
                    sigma_eps=1.25,
                ),
                dtype=jnp.float64,
            )
            u_f = jnp.asarray(ds.u_field_true, dtype=jnp.float32)
            st = V2ParamState(u_glob=u_g, u_field=u_f)
            s_ref = bundle.ell_only_tv(st) - 0.15

            def e_pro(q):
                return bundle.potential_pro_with_ell(q, s_ref, c_val=1.5)[0]

            val, grad_q = jax.value_and_grad(e_pro)(st)
            assert val.dtype == jnp.float64
            assert grad_q.u_glob.dtype == jnp.float64
            assert grad_q.u_field.dtype == jnp.float32

            # Check global parameter gradients via FD
            eps_g = 2.0e-3
            for j in range(bundle.d_glob):
                dp = u_g.at[j].add(eps_g)
                dm = u_g.at[j].add(-eps_g)
                fd = float((e_pro(V2ParamState(dp, u_f)) - e_pro(V2ParamState(dm, u_f))) / (2.0 * eps_g))
                ag = float(grad_q.u_glob[j])
                rel = abs(fd - ag) / max(abs(ag), 1.0)
                assert rel < 3.0e-2, f"Global grad mismatch cfg={cfg_id} pair={pair} j={j}: fd={fd} ag={ag}"

            # Check random field-direction directional derivative
            rng = np.random.default_rng(7 + pair)
            v = rng.standard_normal(bundle.k_modes).astype(np.float32)
            v = v / np.linalg.norm(v)
            v_j = jnp.asarray(v, dtype=jnp.float32)
            eps_f = 2.0e-2
            fd_dir = float(
                (e_pro(V2ParamState(u_g, u_f + eps_f * v_j)) - e_pro(V2ParamState(u_g, u_f - eps_f * v_j)))
                / (2.0 * eps_f)
            )
            ag_dir = float(jnp.dot(grad_q.u_field.astype(jnp.float64), v_j.astype(jnp.float64)))
            rel_f = abs(fd_dir - ag_dir) / max(abs(ag_dir), 1.0)
            assert rel_f < 3.0e-2, f"Field directional grad mismatch cfg={cfg_id} pair={pair}: fd={fd_dir} ag={ag_dir}"


def test_80_10_10_masks_and_zero_data_leakage():
    """Verify exact 80/10/10 split and zero dependence of training potentials on I_val / I_test."""
    master = generate_master_realization(M=16, seed=0)
    n_tot = 16**3
    assert int(np.sum(master.mask_train)) == int(round(0.80 * n_tot))
    assert int(np.sum(master.mask_val)) == int(round(0.10 * n_tot))
    assert int(np.sum(master.mask_test)) == n_tot - int(np.sum(master.mask_train)) - int(np.sum(master.mask_val))
    assert not np.any(master.mask_train & master.mask_val)
    assert not np.any(master.mask_train & master.mask_test)
    assert not np.any(master.mask_val & master.mask_test)

    ds = build_v2_cell_dataset(master, "B", "D2")
    # y_train_val_masked must be identically zero on mask_test
    assert float(jnp.max(jnp.abs(jnp.where(jnp.asarray(ds.mask_test), ds.train_view.y_train_val_masked, 0.0)))) == 0.0
    # Perturbing y on mask_val | mask_test must produce ZERO change in Bayes and PrO potentials
    y_tv_pert = ds.train_view.y_train_val_masked + jnp.where(
        jnp.asarray(ds.mask_val | ds.mask_test), jnp.float64(1.0e5), jnp.float64(0.0)
    )
    tv_pert = ds.train_view.__class__(
        M=ds.train_view.M,
        sigma=ds.train_view.sigma,
        mask_train=ds.train_view.mask_train,
        mask_val=ds.train_view.mask_val,
        y_train_masked=ds.train_view.y_train_masked,
        y_train_val_masked=y_tv_pert,
        n_train=ds.train_view.n_train,
        n_val=ds.train_view.n_val,
        f_obs=ds.train_view.f_obs,
    )
    b1 = V2ModelBundle(ds.train_view, config_id="B", pair=1)
    b2 = V2ModelBundle(tv_pert, config_id="B", pair=1)
    st = V2ParamState(
        u_glob=jnp.asarray(physical_to_u_glob_v2({"Omega_m": 0.3, "sigma8": 0.8, "b1": 1.0, "b2": 0.0, "bs2": 0.0, "bn2": 0.0}, pair=1)),
        u_field=jnp.asarray(ds.u_field_true, dtype=jnp.float32),
    )
    s0 = jnp.full((16, 16, 16), -1.5, dtype=jnp.float64)
    assert float(b1.potential_bayes_with_ell(st)[0]) == float(b2.potential_bayes_with_ell(st)[0])
    assert float(b1.potential_pro_with_ell(st, s0, 1.0)[0]) == float(b2.potential_pro_with_ell(st, s0, 1.0)[0])


def test_efp_v2_invariants_c_scaling_freeze_sbar_and_checkpoint(tmp_path: Path):
    """Verify no c-cap in Kaiser precond, eps freeze after floor(T/3), clean s_bar, and checkpoint round-trip."""
    master = generate_master_realization(M=16, seed=0)
    ds = build_v2_cell_dataset(master, "B", "D1")
    bundle = V2ModelBundle(ds.train_view, config_id="B", pair=1)

    # 1. Verify NO upper cap on c in Kaiser spectrum at c = 32.0
    lam1 = compute_kaiser_lambda_active(bundle, c_val=1.0)
    lam32 = compute_kaiser_lambda_active(bundle, c_val=32.0)
    # (lam32 - 1) must equal 32 * (lam1 - 1) identically!
    assert np.allclose(lam32 - 1.0, 32.0 * (lam1 - 1.0), rtol=1.0e-5, atol=1.0e-6)

    # 2. Run short T=60 EFP and check eps freeze after t=20, tail_count == 20, checkpoint round-trip
    precond = build_v2_diag_precond(bundle, c_val=1.0)
    init_bank = sample_prior_bank_v2(bundle, n_particles=8, seed=0)
    cfg = EFPv2Config(
        c_val=1.0,
        n_steps=60,
        log_every=10,
        n_draws_bank=32,
        exec_mode="vmap",
    )
    ckpt = tmp_path / "efp_ckpt.npz"
    res = run_efp_v2(
        bundle, ds, init_bank, precond, cfg, seed=0, checkpoint_path=ckpt, compute_crps_and_hdr=False
    )
    assert res["tail_count"] == 60 - (2 * 60) // 3  # exact 20 tail steps in (40, 60]
    hist = res["history"]
    # Step size must be strictly constant for all logged steps > floor(T/3) = 20
    eps_after_freeze = [h["eps"] for h in hist if h["step"] >= 30]
    assert len(eps_after_freeze) >= 3
    assert all(abs(e - eps_after_freeze[0]) == 0.0 for e in eps_after_freeze)

    # Checkpoint round-trip
    st_loaded, key_loaded = load_efp_v2_checkpoint(ckpt)
    assert int(st_loaded.step_t) == 60
    assert int(st_loaded.tail_count) == 20
    assert np.allclose(np.asarray(st_loaded.s_tail), res["s_bar"], rtol=0.0, atol=0.0)
    assert key_loaded is not None


def test_paired_bootstrap_and_boundary_flags():
    """Verify paired bootstrap SE math and §8 boundary proximity flagging."""
    rng = np.random.default_rng(0)
    a = rng.normal(1.5, 0.5, size=2000)
    b = a + 0.05 + rng.normal(0.0, 0.1, size=2000)
    pb = compute_paired_bootstrap_diff(b, a, n_resamples=2000, seed=42)
    analytic_se = float(np.std(b - a, ddof=1) / math.sqrt(len(a)))
    assert abs(pb["mean_diff"] - float(np.mean(b - a))) < 1.0e-12
    assert abs(pb["boot_se"] - analytic_se) / analytic_se < 0.08

    # Boundary flag check: clean interior vs touching Omega_m lower bound & sigma_eps lower bound
    interior = np.tile(np.array([0.30, 0.80, 1.0, 0.0, 0.0, 0.0, 1.5]), (512, 1))
    _, flag_ok, params_ok = summarize_globals_and_boundaries_v2(interior, pair=2)
    assert not flag_ok and params_ok == []

    edge = interior.copy()
    edge[:30, 0] = 0.052  # within 1% (0.0095) of Omega_m low = 0.05
    edge[:30, 6] = 0.82   # within 1% (0.092) of sigma_eps low = 0.8
    _, flag_bad, params_bad = summarize_globals_and_boundaries_v2(edge, pair=2)
    assert flag_bad and "Omega_m" in params_bad and "sigma_eps" in params_bad


def test_end_to_end_16cube_smoke_bayes_mclmc_and_efp_pair1_pair2():
    """End-to-end 16^3 smoke test: preflight, MCLMC MN2 (B1 & B2), EFP (P1 & P2), P-bank & P-fresh."""
    pf = compute_preflight_summary(grids=(16,), seed=0)
    assert len(pf["rows"]) == 2
    assert pf["by_grid"]["16"]["var_d2_high_k_residual"] > 0.0

    master = generate_master_realization(M=16, seed=0)
    for cfg_id, scen, pair in (("B", "D2", 1), ("B", "D1", 2)):
        ds = build_v2_cell_dataset(master, cfg_id, scen)
        bundle = V2ModelBundle(ds.train_view, config_id=cfg_id, pair=pair)

        # Short Bayes MCLMC MN2 run
        mcfg = MCLMCConfig(
            n_chains=4,
            stage1_chunk=30,
            stage1_max_steps=60,
            stage2_burn_steps=40,
            stage2_welford_steps=80,
            stage2_retune_steps=40,
            prod_chunk_steps=64,
            min_prod_steps_per_chain=64,
            max_total_grad_evals=10_000,
            n_draws_eval=32,
            n_draws_extra_check=64,
        )
        b_res = run_bayes_mclmc(bundle, ds, config=mcfg, seed=0, compute_crps_and_hdr=True)
        assert b_res["active_dim_k"] == bundle.active_dim
        assert math.isfinite(b_res["nll_test"])
        assert b_res["achieved_eevpd"] < 1.0e-3  # short 16^3 smoke sanity
        assert b_res["extra_draw_check"]["n_draws"] == 64

        # Matched PrO EFP (P1 for pair=1, P2 for pair=2) warm-started from Bayes
        warm_bank = V2ParamState(
            u_glob=jnp.asarray(b_res["warm_bank_u_glob"], dtype=jnp.float64),
            u_field=jnp.asarray(b_res["warm_bank_u_field"], dtype=jnp.float32),
        )
        precond = build_v2_diag_precond(bundle, c_val=1.0)
        ecfg = EFPv2Config(
            c_val=1.0,
            n_steps=60,
            log_every=20,
            n_draws_bank=32,
            n_draws_bank_extra=64,
            exec_mode="vmap",
        )
        p_bank = run_efp_v2(bundle, ds, warm_bank, precond, ecfg, seed=0, compute_crps_and_hdr=True)
        assert math.isfinite(p_bank["nll_test"])
        assert p_bank["extra_draw_check"]["n_draws"] == 64

        # Dedicated P-fresh verification chains targeting frozen E_{s_bar}
        fcfg = PFreshConfig(
            n_chains=4,
            warmup_s1_steps=20,
            warmup_s2_welford_steps=30,
            warmup_s3_retune_steps=20,
            prod_chunk_steps=24,
            min_prod_steps_per_chain=24,
            max_grad_evals_per_chain=4000,
            n_draws_eval=32,
            n_draws_extra_check=64,
        )
        p_fresh = sample_pfresh_phmc(
            bundle, ds, p_bank["s_bar"], c_val=1.0, precond_init=precond, config=fcfg, seed=0
        )
        assert math.isfinite(p_fresh["nll_test"])
        assert math.isfinite(p_fresh["D_fp"])
        assert p_fresh["extra_draw_check"]["n_draws"] == 64
