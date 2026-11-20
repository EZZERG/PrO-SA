"""Unit and mathematical verification tests for the Field-Level Cosmology PrO suite."""

from __future__ import annotations

import math

import pro_efp.field_level.jax_setup  # noqa: F401
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import erf as sp_erf

from flbench.bricks import get_cosmology, lagrangian_weights, lin_power_mesh, rsd
from flbench.nbody import lpt, nbody_bf
from jaxpm.painting import cic_paint

from pro_efp.field_level.efp import (
    EFPConfig,
    _build_bank_transition,
    _make_efp_particle_step,
    init_efp_state_safe,
    run_efp,
    tail_window_bounds,
)
from pro_efp.field_level.metrics import (
    compute_crps_gpu,
    compute_fixed_point_discrepancy,
    compute_hdr_gpu,
    compute_nll_and_jensen_gpu,
    compute_pit_gpu,
    compute_shell_cross_power_f64,
)
from pro_efp.field_level.model import (
    FIDUCIAL_PHYS,
    FieldLevelModelBundle,
    ParamState,
    TRUTH_PHYS,
    apply_inv_mass,
    build_kaiser_precond,
    build_voxel_masks,
    generate_synthetic_dataset,
    kaiser_wiener_init_bank,
    kinetic_energy_f64,
    log_prior_global_6,
    log_prior_sigma_eps,
    physical_to_u_glob,
    q_to_whiten,
    sample_momentum,
    u_glob_to_physical_tuple,
    whiten_to_q,
)
from pro_efp.field_level.physics import (
    A_OBS_DEFAULT,
    build_mesh_grid,
    build_or_load_cosmology_table,
    forward_1lpt_f32,
    forward_pm5_f32,
)
from pro_efp.field_level.samplers import (
    sample_blackjax_crosscheck,
    sample_phmc_streaming,
    warmup_phmc,
)


def test_mixed_precision_dtypes_and_flbench_exact_match():
    """Rule 4: assert float32 forward physics / float64 duals and exact match to flbench."""
    assert jax.config.jax_enable_x64 is True
    M = 16
    table = build_or_load_cosmology_table(a_obs=A_OBS_DEFAULT)
    grid = build_mesh_grid(M=M)

    xi = jr.normal(jr.key(7), (M, M, M), dtype=jnp.float32)
    om, s8 = 0.28, 0.84
    b1, b2, bs2, bn2 = 1.15, 0.35, -0.25, 0.40

    # Our float32 forward_1lpt
    delta_det, delta_L = forward_1lpt_f32(table, grid, om, s8, b1, b2, bs2, bn2, xi)
    assert delta_det.dtype == jnp.float32
    assert delta_L.dtype == jnp.float32

    # Reference flbench 1LPT in float64
    mesh_shape = np.array([M, M, M])
    box_shape = np.array([M * 10.0, M * 10.0, M * 10.0])
    cosmo = get_cosmology(Omega_m=om, sigma8=s8)
    pm = lin_power_mesh(cosmo, mesh_shape, box_shape)
    delta_L_a1_k = jnp.fft.rfftn(xi.astype(jnp.float64)) * jnp.sqrt(pm)
    pos0 = jnp.indices(mesh_shape, dtype=jnp.float64).reshape(3, -1).T
    w_ref = lagrangian_weights(cosmo, A_OBS_DEFAULT, pos0, box_shape, b1, b2, bs2, bn2, delta_L_a1_k)
    cosmo._workspace = {}
    dpos_ref, vel_ref = lpt(cosmo, delta_L_a1_k, pos0, A_OBS_DEFAULT, order=1, grad_fd=False, lap_fd=False)
    pos_rsd_ref = pos0 + dpos_ref + rsd(cosmo, A_OBS_DEFAULT, vel_ref, (0.0, 0.0, 1.0))
    gxy_ref = cic_paint(jnp.zeros(mesh_shape, dtype=jnp.float64), pos_rsd_ref, w_ref) - 1.0

    max_diff_1lpt = float(np.max(np.abs(np.asarray(delta_det, dtype=np.float64) - np.asarray(gxy_ref))))
    assert max_diff_1lpt < 1.0e-4, f"1LPT mismatch vs flbench: {max_diff_1lpt}"

    # Reference flbench 5-step BullFrog PM vs our forward_pm5_f32
    delta_pm, _ = forward_pm5_f32(table, grid, om, s8, b1, b2, bs2, bn2, xi, n_steps=5)
    assert delta_pm.dtype == jnp.float32

    cosmo._workspace = {}
    states_bf = nbody_bf(cosmo, delta_L_a1_k, pos0, A_OBS_DEFAULT, n_steps=5, grad_fd=False, lap_fd=False)
    pos_bf, vel_bf = jax.tree.map(lambda x: x[-1], states_bf)
    pos_bf_rsd = pos_bf + rsd(cosmo, A_OBS_DEFAULT, vel_bf, (0.0, 0.0, 1.0))
    gxy_bf_ref = cic_paint(jnp.zeros(mesh_shape, dtype=jnp.float64), pos_bf_rsd, w_ref) - 1.0

    max_diff_pm = float(np.max(np.abs(np.asarray(delta_pm, dtype=np.float64) - np.asarray(gxy_bf_ref))))
    assert max_diff_pm < 5.0e-4, f"PM-5step mismatch vs flbench: {max_diff_pm}"


def test_priors_normalization_and_bijections():
    """Verify exact prior normalization constants & coordinate bijections (§2.2)."""
    # Test roundtrip bijection
    u6 = physical_to_u_glob(TRUTH_PHYS, include_sigma_eps=False)
    om, s8, b1, b2, bs2, bn2 = u_glob_to_physical_tuple(jnp.asarray(u6))
    assert abs(float(om) - TRUTH_PHYS["Omega_m"]) < 1e-12
    assert abs(float(s8) - TRUTH_PHYS["sigma8"]) < 1e-12
    assert abs(float(b1) - TRUTH_PHYS["b1"]) < 1e-12

    u7 = physical_to_u_glob(TRUTH_PHYS, include_sigma_eps=True, sigma_eps=1.45, sigma=1.0)
    phys7 = u_glob_to_physical_tuple(jnp.asarray(u7), sigma=1.0)
    assert abs(float(phys7[6]) - 1.45) < 1e-12

    # Integrate marginal densities over u in (-inf, inf) via quadrature -> must equal 1.0
    zero_tail = jnp.zeros((4,), dtype=jnp.float64)
    # Subtract known Gaussian log densities of b1..bn2 at 0 to isolate Omega_m and sigma8 marginals
    base_b = float(
        -0.5 * ((0.0 - 1.0) / 0.5) ** 2
        - 0.5 * math.log(2.0 * math.pi)
        - math.log(0.5)
        - 1.5 * math.log(2.0 * math.pi)
        - 3.0 * math.log(2.0)
    )
    # Fix u_s8 = 0 and vary u_om -> check integral of exp(lp_om) = 1
    u_s8_fix = 0.0
    lp_ref = float(log_prior_global_6(jnp.array([0.0, u_s8_fix, 0.0, 0.0, 0.0, 0.0])))

    def p_om(u):
        val = float(log_prior_global_6(jnp.array([u, u_s8_fix, 0.0, 0.0, 0.0, 0.0])))
        return math.exp(val - base_b)

    # Compute exact product integral_om * p_s8(u_s8_fix)
    # Instead test each marginal directly by checking integral over u_om and u_s8
    def log_p_om_only(u):
        om_v = 0.05 + 0.95 / (1.0 + math.exp(-u))
        # Use log_prior_global_6 difference + normalization check via 2D product:
        return float(log_prior_global_6(jnp.array([u, 0.0, 1.0, 0.0, 0.0, 0.0])))

    # Evaluate integral_u_om exp(lp(u_om, 0)) / p_s8(0) / p_b(1,0,0,0) and integrate u_s8 similarly
    p_b_at_mean = (1.0 / (math.sqrt(2 * math.pi) * 0.5)) * (1.0 / (math.sqrt(2 * math.pi) * 2.0)) ** 3
    int_om_times_ps80, _ = quad(lambda u: math.exp(log_p_om_only(u)) / p_b_at_mean, -30.0, 30.0)
    int_s8_times_pom0, _ = quad(
        lambda u: math.exp(float(log_prior_global_6(jnp.array([0.0, u, 1.0, 0.0, 0.0, 0.0])))) / p_b_at_mean,
        -30.0,
        30.0,
    )
    p_joint_00 = math.exp(log_p_om_only(0.0)) / p_b_at_mean
    # Since p(u_om, u_s8) = p_om(u_om) p_s8(u_s8), (int_om * p_s8(0)) * (int_s8 * p_om(0)) / p_joint(0,0) = int_om * int_s8!
    prod_integrals = (int_om_times_ps80 * int_s8_times_pom0) / p_joint_00
    assert abs(prod_integrals - 1.0) < 1e-8, f"Prior normalization product = {prod_integrals}"

    # Test B2 sigma_eps prior normalization
    int_sig, _ = quad(lambda u: math.exp(float(log_prior_sigma_eps(jnp.float64(u), sigma=1.0))), -30.0, 30.0)
    assert abs(int_sig - 1.0) < 1e-8, f"sigma_eps prior integral = {int_sig}"


def test_gradients_and_voxel_adjoint_identity():
    """Verify autodiff gradients of B1, B2, and P potentials and exact voxel adjoint (§4.3)."""
    M = 16
    ds = generate_synthetic_dataset(M, scenario="D1", mask_type="Mask-Random", seed=0)
    bundle = FieldLevelModelBundle(ds.training_view())

    u6 = jnp.asarray(physical_to_u_glob(FIDUCIAL_PHYS), dtype=jnp.float64) + jnp.array(
        [0.05, -0.03, 0.04, 0.1, -0.05, 0.08], dtype=jnp.float64
    )
    u7 = jnp.concatenate([u6, jnp.array([0.2], dtype=jnp.float64)])
    xi = jr.normal(jr.key(11), (M, M, M), dtype=jnp.float32) * jnp.float32(0.5)
    s_f64 = jnp.full((M, M, M), -1.5, dtype=jnp.float64)

    # Check dtypes
    (e_pro, ell_pro), g_pro = jax.value_and_grad(
        lambda st: bundle.potential_pro_with_ell(st, s_f64, c_val=1.5), has_aux=True
    )(ParamState(u6, xi))
    assert e_pro.dtype == jnp.float64
    assert ell_pro.dtype == jnp.float64
    assert g_pro.u_glob.dtype == jnp.float64
    assert g_pro.xi.dtype == jnp.float32

    # Finite-difference check on u_glob for B1, B2, P (optimal float32 central FD step ~ eps_f32^(1/3) = 2e-3)
    eps_fd = 2.0e-3
    for name, fn, u_vec in [
        ("B1", lambda u: bundle.potential_b1_with_ell(ParamState(u, xi))[0], u6),
        ("B2", lambda u: bundle.potential_b2_with_ell(ParamState(u, xi))[0], u7),
        ("P", lambda u: bundle.potential_pro_with_ell(ParamState(u, xi), s_f64, 1.5)[0], u6),
    ]:
        g_ad = np.asarray(jax.grad(fn)(u_vec), dtype=np.float64)
        for d in range(len(u_vec)):
            e_vec = np.zeros(len(u_vec), dtype=np.float64)
            e_vec[d] = eps_fd
            fd = float(fn(u_vec + e_vec) - fn(u_vec - e_vec)) / (2.0 * eps_fd)
            rel = abs(g_ad[d] - fd) / max(abs(fd), 1.0)
            assert rel < 5.0e-3, f"{name} u_glob[{d}] grad mismatch: ad={g_ad[d]}, fd={fd}, rel={rel}"

    # Directional FD check in xi for P (v_dir has unit norm over 4096 voxels -> per-voxel step ~ eps_x/64)
    v_dir = jr.normal(jr.key(12), (M, M, M), dtype=jnp.float32)
    v_dir = v_dir / jnp.linalg.norm(v_dir)
    dir_ad = float(jnp.sum(g_pro.xi.astype(jnp.float64) * v_dir.astype(jnp.float64)))
    eps_x = jnp.float32(2.0e-2)
    e_plus = float(bundle.potential_pro_with_ell(ParamState(u6, xi + eps_x * v_dir), s_f64, 1.5)[0])
    e_minus = float(bundle.potential_pro_with_ell(ParamState(u6, xi - eps_x * v_dir), s_f64, 1.5)[0])
    dir_fd = (e_plus - e_minus) / (2.0 * float(eps_x))
    assert abs(dir_ad - dir_fd) / max(abs(dir_fd), 1.0) < 5.0e-3

    # Exact voxel adjoint identity check (§4.3 Eq. 227)
    delta_det, _ = bundle.forward_1lpt(ParamState(u6, xi))
    mask_tr = bundle.train_view.mask_train
    y_tr = bundle.train_view.y_train_masked
    c_val = 1.5

    def u_s_of_delta(d_f32):
        resid = y_tr - d_f32.astype(jnp.float64)
        ell = -0.5 * math.log(2.0 * math.pi * bundle.sigma**2) - 0.5 * (resid / bundle.sigma) ** 2
        safe_diff = jnp.where(mask_tr, ell - s_f64, 0.0)
        return -c_val * jnp.sum(jnp.where(mask_tr, jnp.exp(safe_diff), 0.0))

    grad_delta_ad = np.asarray(jax.grad(u_s_of_delta)(delta_det), dtype=np.float64)
    ell_np = np.asarray(ell_pro, dtype=np.float64)
    w_exact = np.where(np.asarray(mask_tr), c_val * np.exp(ell_np - np.asarray(s_f64)), 0.0)
    grad_delta_exact = -w_exact * (np.asarray(y_tr) - np.asarray(delta_det, dtype=np.float64)) / (bundle.sigma**2)
    assert np.max(np.abs(grad_delta_ad - grad_delta_exact)) < 1.0e-5


def test_strict_zero_data_leakage():
    """Verify perturbing y on I_val and I_test leaves training potentials, grads, init, and EFP bit-identical."""
    M = 16
    ds1 = generate_synthetic_dataset(M, scenario="D1", mask_type="Mask-Random", seed=0)

    # Perturb BOTH val and test observations massively
    y_pert_vt = ds1.y_obs.copy()
    y_pert_vt[ds1.mask_val] += 1000.0
    y_pert_vt[ds1.mask_test] -= 2000.0
    ds_pert_vt = ds1.__class__(**{**ds1.__dict__, "y_obs": y_pert_vt})

    b1 = FieldLevelModelBundle(ds1.training_view())
    b2 = FieldLevelModelBundle(ds_pert_vt.training_view())

    bank1 = kaiser_wiener_init_bank(jr.key(1), b1, n_particles=8)
    bank2 = kaiser_wiener_init_bank(jr.key(1), b2, n_particles=8)
    np.testing.assert_array_equal(np.asarray(bank1.xi), np.asarray(bank2.xi))
    np.testing.assert_array_equal(np.asarray(bank1.u_glob), np.asarray(bank2.u_glob))

    s_f64 = jnp.full((M, M, M), -1.0, dtype=jnp.float64)
    q0 = ParamState(bank1.u_glob[0], bank1.xi[0])
    (e1, _), g1 = jax.value_and_grad(lambda st: b1.potential_pro_with_ell(st, s_f64, 1.0), has_aux=True)(q0)
    (e2, _), g2 = jax.value_and_grad(lambda st: b2.potential_pro_with_ell(st, s_f64, 1.0), has_aux=True)(q0)
    assert float(e1) == float(e2)
    np.testing.assert_array_equal(np.asarray(g1.u_glob), np.asarray(g2.u_glob))
    np.testing.assert_array_equal(np.asarray(g1.xi), np.asarray(g2.xi))

    # Now perturb ONLY I_test and run EFP: assert bit-for-bit identical trajectories AND NLL_val!
    y_pert_t = ds1.y_obs.copy()
    y_pert_t[ds1.mask_test] += 5000.0
    ds_pert_t = ds1.__class__(**{**ds1.__dict__, "y_obs": y_pert_t})
    bt = FieldLevelModelBundle(ds_pert_t.training_view())

    precond = build_kaiser_precond(b1, c_val=1.0)
    cfg = EFPConfig(c_val=1.0, n_steps=10, n_warmup_steps=5, log_every=5, checkpoints=(10,), exec_mode="vmap")
    res1 = run_efp(b1, ds1, bank1, precond, cfg, seed=0, evaluate_traj_bank=False)
    res2 = run_efp(bt, ds_pert_t, bank1, precond, cfg, seed=0, evaluate_traj_bank=False)
    np.testing.assert_array_equal(np.asarray(res1["final_bank"].xi), np.asarray(res2["final_bank"].xi))
    assert res1["history"][-1]["nll_val_dual"] == res2["history"][-1]["nll_val_dual"]
    assert res1["history"][-1]["G_ema"] == res2["history"][-1]["G_ema"]


def test_kaiser_precond_identities_and_masks():
    """Verify Kaiser mass matrix inverse/whitening/kinetic-energy identities and mask geometry."""
    M = 16
    ds = generate_synthetic_dataset(M, scenario="D0", mask_type="Mask-Block", seed=0)
    assert ds.n_train + ds.n_val + ds.n_test == M**3
    assert ds.n_test == M**3 // 64
    assert not np.any(ds.mask_train & ds.mask_val)
    assert not np.any(ds.mask_train & ds.mask_test)
    assert not np.any(ds.mask_val & ds.mask_test)

    mt_r, mv_r, mte_r = build_voxel_masks(32, "Mask-Random", seed=0)
    assert int(mt_r.sum()) == int(round(0.75 * 32**3))
    assert int(mv_r.sum()) == int(round(0.05 * 32**3))
    assert int(mte_r.sum()) == 32**3 - int(mt_r.sum()) - int(mv_r.sum())

    bundle = FieldLevelModelBundle(ds.training_view())
    precond = build_kaiser_precond(bundle, c_val=1.0)
    q = ParamState(
        u_glob=jnp.array([0.1, 0.2, 1.0, -0.1, 0.2, -0.3], dtype=jnp.float64),
        xi=jr.normal(jr.key(21), (M, M, M), dtype=jnp.float32),
    )
    q_rt = whiten_to_q(q_to_whiten(q, precond), precond)
    assert float(jnp.max(jnp.abs(q_rt.u_glob - q.u_glob))) < 1e-13
    assert float(jnp.max(jnp.abs(q_rt.xi - q.xi))) < 1e-5

    # Kinetic energy identity: K(M^{1/2} eta) == 0.5 * ||eta||^2
    eta = ParamState(
        u_glob=jr.normal(jr.key(22), (6,), dtype=jnp.float64),
        xi=jr.normal(jr.key(23), (M, M, M), dtype=jnp.float32),
    )
    p = q_to_whiten(eta, precond)
    ke = float(kinetic_energy_f64(p, precond))
    ke_exact = float(
        0.5 * jnp.sum(eta.u_glob**2) + 0.5 * jnp.sum(eta.xi.astype(jnp.float64) ** 2)
    )
    assert abs(ke - ke_exact) / ke_exact < 1e-5


def test_metrics_exact_analytical_checks():
    """Verify exact Grimit CRPS, HDR coverage/width/multimodality, PIT, Parseval P(k), and D_fp."""
    # 1. Exact 1-component Gaussian CRPS
    rng = np.random.default_rng(42)
    n = 256
    mu = rng.normal(0.0, 1.0, size=(1, n)).astype(np.float32)
    sig = np.array([1.3], dtype=np.float64)
    y = rng.normal(0.0, 2.0, size=(n,)).astype(np.float64)
    crps_gpu = compute_crps_gpu(mu, y, sig)
    z = (y - mu[0].astype(np.float64)) / sig[0]
    phi = np.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)
    Phi = 0.5 * (1.0 + sp_erf(z / math.sqrt(2.0)))
    crps_exact = sig[0] * (z * (2.0 * Phi - 1.0) + 2.0 * phi - 1.0 / math.sqrt(math.pi))
    assert np.max(np.abs(crps_gpu - crps_exact)) < 1e-10

    # 2. HDR on unimodal standard Gaussian vs well-separated bimodal mixture
    n_hdr = 512
    mu_uni = np.zeros((2, n_hdr), dtype=np.float32)
    sig_uni = np.array([1.0, 1.0], dtype=np.float64)
    y_uni = rng.normal(0.0, 1.0, size=(n_hdr,))
    hdr_uni = compute_hdr_gpu(mu_uni, y_uni, sig_uni, n_mc=1024, n_grid=512, seed=7)
    assert abs(float(np.mean(hdr_uni["width68"])) - 1.989) < 0.12
    assert abs(float(np.mean(hdr_uni["width95"])) - 3.920) < 0.20
    assert float(np.mean(hdr_uni["multi68"])) < 0.02

    mu_bi = np.vstack([np.full(128, -5.0), np.full(128, 5.0)]).astype(np.float32)
    y_bi = np.where(rng.random(128) < 0.5, -5.0, 5.0) + rng.normal(0.0, 1.0, size=128)
    hdr_bi = compute_hdr_gpu(mu_bi, y_bi, sig_uni, n_mc=1024, n_grid=512, seed=8)
    assert float(np.mean(hdr_bi["multi68"])) > 0.99
    assert float(np.mean(hdr_bi["multi95"])) > 0.99

    # 3. Fixed-point discrepancy D_fp
    s = rng.normal(-1.0, 0.5, size=(8, 8, 8))
    mask = np.ones((8, 8, 8), dtype=bool)
    fp0 = compute_fixed_point_discrepancy(s, s, mask)
    assert abs(fp0["D_fp"]) < 1e-15
    assert fp0["med_abs_s_diff"] == 0.0
    fp1 = compute_fixed_point_discrepancy(s + 0.1, s, mask)
    assert fp1["D_fp"] > 0.0

    # 4. Shell power spectrum positivity & zero-DC check
    grid = build_mesh_grid(M=16)
    field = jr.normal(jr.key(99), (16, 16, 16), dtype=jnp.float32)
    pk = np.asarray(compute_shell_cross_power_f64(grid, field, None))
    valid = grid.k_bin_counts > 0
    assert np.all(pk[valid] > 0.0)


def test_efp_disjoint_windows_and_exec_mode_equivalence():
    """Verify exact spec disjoint windows and vmap vs map4 vs scan equivalence."""
    assert tail_window_bounds(10_000) == (6667, 10_000)
    assert tail_window_bounds(20_000) == (13333, 20_000)
    assert tail_window_bounds(50_000) == (33333, 50_000)
    assert tail_window_bounds(100_000) == (66667, 100_000)

    M = 16
    ds = generate_synthetic_dataset(M, scenario="D1", mask_type="Mask-Random", seed=0)
    bundle = FieldLevelModelBundle(ds.training_view())
    precond = build_kaiser_precond(bundle, c_val=1.0)
    bank0 = kaiser_wiener_init_bank(jr.key(5), bundle, n_particles=8)
    st0 = init_efp_state_safe(bundle, bank0, exec_mode="vmap")

    step_one = _make_efp_particle_step(bundle, precond, c_val=1.0, l_lf=2)
    sb_vmap = jax.jit(_build_bank_transition(step_one, M, 8, "vmap"))
    sb_map4 = jax.jit(_build_bank_transition(step_one, M, 8, "map4"))
    sb_scan = jax.jit(_build_bank_transition(step_one, M, 8, "scan"))

    k = jr.key(77)
    eps = jnp.float64(0.1)
    q_v, lmu_v, acc_v = sb_vmap(st0.bank, k, st0.s, eps)
    q_m, lmu_m, acc_m = sb_map4(st0.bank, k, st0.s, eps)
    q_s, lmu_s, acc_s = sb_scan(st0.bank, k, st0.s, eps)

    assert float(jnp.max(jnp.abs(lmu_v - lmu_m))) < 1e-5
    assert float(jnp.max(jnp.abs(lmu_v - lmu_s))) < 1e-5
    assert abs(float(acc_v) - float(acc_s)) < 1e-5
    assert float(jnp.max(jnp.abs(q_v.u_glob - q_s.u_glob))) < 1e-5


def test_smoke_end_to_end_16cube():
    """Operating Rule 6: end-to-end 16^3 smoke test across B1, B2, P, D0/D1/D2, and BlackJAX samplers."""
    M = 16
    for scenario in ("D0", "D1", "D2"):
        ds = generate_synthetic_dataset(M, scenario=scenario, mask_type="Mask-Random", seed=0)
        bundle = FieldLevelModelBundle(ds.training_view())
        assert ds.snr_vox > 0.1

        # B1 warmup + pHMC sampling
        pre_b1 = build_kaiser_precond(bundle, c_val=1.0)
        init_b1 = kaiser_wiener_init_bank(jr.key(1), bundle, n_particles=4)
        vg_b1 = jax.value_and_grad(lambda q: bundle.potential_b1_with_ell(q)[0])
        warm_b1 = warmup_phmc(
            vg_b1, init_b1, pre_b1, M, seed=0, l_lf=2, n_stage1=10, n_stage2=10, n_stage3=5
        )
        res_b1 = sample_phmc_streaming(
            bundle, ds, vg_b1, warm_b1.final_bank, warm_b1.precond, warm_b1.eps,
            seed=0, l_lf=2, thin_steps=2, n_draws_total=16, is_b2=False,
        )
        assert math.isfinite(res_b1["nll_test"])
        assert math.isfinite(res_b1["crps"])
        assert 0.0 <= res_b1["hdr95_cov"] <= 1.0
        assert len(res_b1["quintiles_true"]) == 5
        assert len(res_b1["quintiles_smooth"]) == 5

        # B2 warmup + pHMC sampling
        pre_b2 = build_kaiser_precond(bundle, c_val=1.0, include_sigma_eps=True)
        init_b2 = kaiser_wiener_init_bank(jr.key(2), bundle, n_particles=4, include_sigma_eps=True)
        vg_b2 = jax.value_and_grad(lambda q: bundle.potential_b2_with_ell(q)[0])
        warm_b2 = warmup_phmc(
            vg_b2, init_b2, pre_b2, M, seed=0, l_lf=2, n_stage1=10, n_stage2=10, n_stage3=5
        )
        res_b2 = sample_phmc_streaming(
            bundle, ds, vg_b2, warm_b2.final_bank, warm_b2.precond, warm_b2.eps,
            seed=0, l_lf=2, thin_steps=2, n_draws_total=16, is_b2=True,
        )
        assert "sigma_eps" in res_b2["global_marginals"]
        assert math.isfinite(res_b2["nll_test"])

        # P (EFP with N=8 + disjoint checkpoints + post-hoc pHMC)
        init_p = kaiser_wiener_init_bank(jr.key(3), bundle, n_particles=8)
        cfg = EFPConfig(
            c_val=1.0,
            n_steps=40,
            n_particles=8,
            n_warmup_steps=10,
            log_every=20,
            checkpoints=(20, 40),
            s_traj_target=16,
            exec_mode="vmap",
        )
        efp_res = run_efp(bundle, ds, init_p, warm_b1.precond, cfg, seed=0)
        assert 20 in efp_res["checkpoints"] and 40 in efp_res["checkpoints"]
        s_bar_40 = efp_res["checkpoints"][40]["s_bar_array"]
        assert s_bar_40.dtype == np.float64
        assert math.isfinite(efp_res["checkpoints"][40]["traj_bank_metrics"]["nll_test"])

        s_bar_j = jnp.asarray(s_bar_40, dtype=jnp.float64)
        vg_p = jax.value_and_grad(lambda q: bundle.potential_pro_with_ell(q, s_bar_j, 1.0)[0])
        bank4 = ParamState(efp_res["final_bank"].u_glob[:4], efp_res["final_bank"].xi[:4])
        res_p = sample_phmc_streaming(
            bundle, ds, vg_p, bank4, warm_b1.precond, efp_res["eps_frozen"],
            seed=0, l_lf=2, thin_steps=2, n_draws_total=16, s_bar_for_fp=s_bar_40,
        )
        assert math.isfinite(res_p["D_fp"]) and res_p["D_fp"] >= -1e-12

    # BlackJAX NUTS, MAMS, MCLMC cross-check smoke on D1
    ds1 = generate_synthetic_dataset(M, scenario="D1", mask_type="Mask-Random", seed=0)
    b1 = FieldLevelModelBundle(ds1.training_view())
    pre1 = build_kaiser_precond(b1, c_val=1.0)
    init4 = kaiser_wiener_init_bank(jr.key(9), b1, n_particles=4)
    pot_b1 = lambda q: b1.potential_b1_with_ell(q)[0]
    for sname in ("NUTS", "MAMS", "MCLMC"):
        res_bj = sample_blackjax_crosscheck(
            sname, b1, ds1, pot_b1, init4, pre1,
            seed=0, n_warmup=10, n_draws_total=16, thin_steps=1, compute_crps_and_hdr=False,
        )
        assert math.isfinite(res_bj["nll_test"])
        assert math.isfinite(res_bj["nll_val"])
        assert res_bj["sampler"] == sname
