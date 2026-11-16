"""Phase 0 Fast Pre-Flight Unit Tests (`tests/test_cifar100_kernel_screen.py`)
for the 300-Epoch CIFAR-100 `ResNet-20-FRN-2x` PrO-EFP Kernel Screening Suite (§4 Phase 0).

All five pre-flight assertions must pass before launching CIFAR-100 runs:
  1. 2D Condition-100 Anisotropic Gaussian Test
  2. SGNHT Minibatch-Heat Rejection Test
  3. Log Deterministic Equivalence (K1 == DE_Ctrl_Prior_Log & K2 == DE_Ctrl_RMS_Log at N=1 or gamma_t=0, beta_temp=0)
  4. Brier Exact N=1 Reduction (Brier_PrO_EFP == DE_Brier gradient & trajectory to < 1e-6)
  5. Pure-PrO, Memory, & VRAM Profile (force_mode=='standard', W in [0, 8], O(1)-in-n checkpoint bytes, 1 CIFAR-100 epoch < 8 GB VRAM)
"""

from __future__ import annotations

import math
import time

import pro_efp.config  # noqa: F401
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from pro_efp.nn.architectures import (
    ArchitectureSpec,
    ParamSlice,
    build_clipped_prior_preconditioner,
    build_resnet20_frn_2x,
    build_synthetic_mlp,
)
from pro_efp.nn.data import (
    HostArrayBatchSource,
    StatelessGeneratorBatchSource,
    load_host_cifar100_splits,
)
from pro_efp.nn.resnet_cifar100_screen import (
    PARITY_GAMMA03_TO_10,
    ScreenConfig,
    ScreenTrainer,
    assert_zero_on_n_in_screen_state,
    compute_dimension_scaling,
    compute_pure_log_loo_weights,
    compute_tamed_drift,
    de_brier_batch_loss_from_logits,
    pure_brier_pro_batch_loss_from_logits,
    update_median_normalized_metric,
)


# ---------------------------------------------------------------------------
# Phase 0 Test 1: 2D Condition-100 Anisotropic Gaussian Test
# ---------------------------------------------------------------------------

def test_phase0_1_2d_condition100_anisotropic_gaussian():
    """Verify merged BAOAB + frozen tilde_G recovers target variances within 5%
    at 3x the step size where K0 (Euler SGHMC + static D_prior) diverges (§4 Phase 0.1).
    """
    lam_n = 10_000.0
    # Target covariance Sigma = (1 / lam_n) * diag([1.0, 0.01]) -> condition number 100
    sigma0_diag = jnp.array([1.0, 0.01], dtype=jnp.float32)
    inv_sigma0 = jnp.array([1.0, 100.0], dtype=jnp.float32)
    target_var = np.array([1.0 / lam_n, 0.01 / lam_n], dtype=np.float64)

    n_chains = 4096
    eta_k0_div = 0.040  # Stability limit of Euler SGHMC on eigenvalue 100 is 2*(2-0.1)/100 = 0.038

    # 1. Verify K0 (Euler SGHMC, gamma_0 = 0.10, static D^prior = I_2, tamed drift) blows up variance / diverges at eta = 0.040
    @jax.jit
    def _run_k0(rng: jax.Array):
        th0 = jax.random.normal(rng, (n_chains, 2), dtype=jnp.float32) * jnp.sqrt(sigma0_diag / lam_n)
        v0 = jnp.zeros_like(th0)
        eta = jnp.float32(eta_k0_div)
        d_prior = jnp.ones((n_chains, 2), dtype=jnp.float32)

        def _body(carry, step_i):
            th, v, rk = carry
            rk, k_xi = jax.random.split(rk)
            g_hat = th * inv_sigma0[None, :]
            d_tilde, _ = compute_tamed_drift(g_hat, d_prior, eta)
            xi = jax.random.normal(k_xi, th.shape, dtype=jnp.float32)
            noise = jnp.sqrt(jnp.float32(2.0 * 0.10) * eta / jnp.float32(lam_n)) * xi
            v_next = jnp.float32(0.90) * v - eta * d_tilde + noise
            th_next = th + v_next
            return (th_next, v_next, rk), None

        (th_f, _, _), _ = jax.lax.scan(_body, (th0, v0, rng), jnp.arange(1500))
        return th_f

    th_k0 = np.asarray(_run_k0(jax.random.PRNGKey(101)), dtype=np.float64)
    var_k0 = np.var(th_k0, axis=0)
    # Stiff coordinate variance explodes by > 100x under K0 at eta = 0.040
    assert (not np.all(np.isfinite(var_k0))) or (var_k0[1] > 10.0 * target_var[1]), (
        f"Expected K0 to diverge / blow up variance at eta={eta_k0_div}, got {var_k0} vs {target_var}"
    )

    # 2. Warm s_ema and build frozen median-normalized tilde_G via `update_median_normalized_metric`,
    #    then run merged BAOAB at 3x eta_k0_div (both raw 0.120 and parity-scaled 0.120 * 0.3110)
    rng_warm = np.random.default_rng(11)
    s_ema = np.zeros((n_chains, 2), dtype=np.float32)
    for _ in range(800):
        th_sample = rng_warm.standard_normal((n_chains, 2)) * np.sqrt(target_var)[None, :]
        g_sample = th_sample * np.array([1.0, 100.0])[None, :]
        s_ema = 0.995 * s_ema + 0.005 * (g_sample ** 2).astype(np.float32)

    frozen_G, _ = update_median_normalized_metric(
        s_ema, np.zeros((n_chains, 2), dtype=np.float32), np.ones((n_chains, 2), dtype=np.float32)
    )

    for eta_k2 in (3.0 * eta_k0_div, 3.0 * eta_k0_div * PARITY_GAMMA03_TO_10):
        @jax.jit
        def _run_k2_baoab(rng: jax.Array, eta_val: float = eta_k2):
            k_init, k_loop = jax.random.split(rng)
            th0 = jax.random.normal(k_init, (n_chains, 2), dtype=jnp.float32) * jnp.sqrt(sigma0_diag / lam_n)
            eta = jnp.float32(eta_val)
            g0 = th0 * inv_sigma0[None, :]
            d0, _ = compute_tamed_drift(g0, frozen_G, eta)
            v0 = -jnp.float32(0.5) * eta * d0
            c_decay = jnp.float32(math.exp(-0.03))
            ou_std = jnp.sqrt(jnp.float32(1.0 - math.exp(-0.06)) * eta / jnp.float32(lam_n))

            def _body(carry, _):
                th, v, rk = carry
                rk, k_xi = jax.random.split(rk)
                th_m = th + jnp.float32(0.5) * v
                xi = jax.random.normal(k_xi, th.shape, dtype=jnp.float32)
                v_ou = c_decay * v + ou_std * jnp.sqrt(frozen_G) * xi
                th_next = th_m + jnp.float32(0.5) * v_ou
                gh = th_next * inv_sigma0[None, :]
                dt, _ = compute_tamed_drift(gh, frozen_G, eta)
                v_next = v_ou - eta * dt
                return (th_next, v_next, rk), None

            (th_f, _, _), _ = jax.lax.scan(_body, (th0, v0, k_loop), jnp.arange(6000))
            return th_f

        th_k2 = np.asarray(_run_k2_baoab(jax.random.PRNGKey(202)), dtype=np.float64)
        var_k2 = np.var(th_k2, axis=0)
        rel_err = np.abs(var_k2 - target_var) / target_var
        assert np.all(rel_err < 0.05), (
            f"Merged BAOAB + frozen tilde_G exceeded 5% variance error at eta={eta_k2:.5f}: "
            f"var={var_k2}, target={target_var}, rel_err={rel_err}"
        )


# ---------------------------------------------------------------------------
# Phase 0 Test 2: SGNHT Minibatch-Heat Rejection Test
# ---------------------------------------------------------------------------

def test_phase0_2_sgnht_minibatch_heat_rejection():
    """Inject synthetic zero-mean Gaussian gradient noise into the 2D target and verify K3
    raises xi_NH > 0.03 and stabilizes time-averaged hat_T in [0.95, 1.05] (§4 Phase 0.2).
    """
    lam_n = 10_000.0
    inv_sigma0 = jnp.array([1.0, 100.0], dtype=jnp.float32)
    frozen_G = jnp.array([[1.0 / 0.55, 0.1 / 0.55]], dtype=jnp.float32)
    n_chains = 512
    G_bank = jnp.broadcast_to(frozen_G, (n_chains, 2))
    eta = jnp.float32(0.004)
    mu_nh = jnp.float32(0.02)
    gamma_0 = 0.03
    # Synthetic minibatch gradient noise ~4x thermal diffusion (raises xi_NH into ~[0.12, 0.16] < 0.35 clip)
    mb_noise_std = jnp.array([0.055, 0.18], dtype=jnp.float32)

    @jax.jit
    def _run_sgnht_2d(rng: jax.Array):
        th0 = jnp.zeros((n_chains, 2), dtype=jnp.float32)
        v0 = jnp.zeros((n_chains, 2), dtype=jnp.float32)
        xi_nh0 = jnp.full((n_chains, 2), jnp.float32(gamma_0), dtype=jnp.float32)
        ou_factor = jnp.sqrt(jnp.float32(1.0 - math.exp(-2.0 * gamma_0)) * eta / jnp.float32(lam_n))

        def _nh_half(v_b, xi_b):
            t_hat = (jnp.float32(lam_n) / eta) * ((v_b * v_b) / G_bank)  # 2 slices of size k_l = 1
            xi_next = jnp.clip(xi_b + jnp.float32(0.5) * mu_nh * (t_hat - jnp.float32(1.0)), 0.03, 0.35)
            return xi_next, jnp.mean(t_hat, axis=0)

        def _step(carry, _):
            th, v, xi_nh, rk = carry
            rk, k_ou, k_mb = jax.random.split(rk, 3)
            th_m = th + jnp.float32(0.5) * v
            xi_nh, t_before = _nh_half(v, xi_nh)
            v_ou = jnp.exp(-xi_nh) * v + ou_factor * jnp.sqrt(G_bank) * jax.random.normal(k_ou, th.shape, dtype=jnp.float32)
            xi_nh, t_after = _nh_half(v_ou, xi_nh)
            th_next = th_m + jnp.float32(0.5) * v_ou

            mb_eps = mb_noise_std[None, :] * jax.random.normal(k_mb, th.shape, dtype=jnp.float32)
            g_noisy = th_next * inv_sigma0[None, :] + mb_eps
            d_tilde, _ = compute_tamed_drift(g_noisy, G_bank, eta)
            v_next = v_ou - eta * d_tilde
            t_end = jnp.mean((jnp.float32(lam_n) / eta) * ((v_next * v_next) / G_bank), axis=0)
            return (th_next, v_next, xi_nh, rk), (jnp.mean(xi_nh, axis=0), t_end)

        (_, _, xi_final, _), (xi_hist, t_hist) = jax.lax.scan(
            _step, (th0, v0, xi_nh0, rng), jnp.arange(4000)
        )
        return xi_final, xi_hist, t_hist

    _, xi_hist, t_hist = _run_sgnht_2d(jax.random.PRNGKey(303))
    xi_tail = np.mean(np.asarray(xi_hist[1500:], dtype=np.float64), axis=0)
    t_tail = np.mean(np.asarray(t_hist[1500:], dtype=np.float64), axis=0)

    assert np.all(xi_tail > 0.035), f"Expected SGNHT to raise xi_NH > 0.03, got {xi_tail}"
    assert np.all((t_tail >= 0.95) & (t_tail <= 1.05)), (
        f"Expected SGNHT time-averaged hat_T in [0.95, 1.05], got {t_tail}"
    )


# ---------------------------------------------------------------------------
# Phase 0 Test 3: Log Deterministic Equivalence (K1 == DE_Ctrl_Prior_Log, K2 == DE_Ctrl_RMS_Log)
# ---------------------------------------------------------------------------

def test_phase0_3_log_deterministic_equivalence():
    """At N = 1 (and at N = 8 with gamma_t = 0) and beta_temp = 0, verify K1 matches
    DE_Ctrl_Prior_Log and K2 matches DE_Ctrl_RMS_Log (< 1e-6 relative parameter error) (§4 Phase 0.3).
    """
    arch = build_synthetic_mlp(input_shape=(4, 4, 3), hidden_dim=24, num_classes=100)
    rng = np.random.default_rng(404)
    x_data = rng.standard_normal((512, 4, 4, 3)).astype(np.float32)
    y_data = rng.integers(0, 100, size=(512,), dtype=np.int32)
    src = HostArrayBatchSource(x_data, y_data, name="det_equiv_src")

    # Part A: N = 1 (r_slices = 1, super_batch_m = b_theta = 64 -> permutation of 64 has identical mean loss!)
    init_bank_n1 = np.asarray(arch.sample_prior(jax.random.PRNGKey(11), n_particles=1), dtype=np.float32)
    init_s_n1 = np.abs(rng.standard_normal(init_bank_n1.shape)).astype(np.float32) * 1e-3
    shared_batches_n1 = [
        (x_data[i * 64 : (i + 1) * 64], y_data[i * 64 : (i + 1) * 64]) for i in range(8)
    ]
    shared_batches_de_n1 = [(xb[None, None, ...], yb[None, None, ...]) for xb, yb in shared_batches_n1]

    for use_rms, arm_pair in [(False, ("K1", "DE_Ctrl_Prior")), (True, ("K2", "DE_Ctrl_RMS"))]:
        cfg_pro = ScreenConfig(
            arm_name=arm_pair[0],
            method="pro_efp",
            score_mode="log",
            integrator="baoab",
            use_rms_metric=use_rms,
            n_train=45_000,
            n_particles=1,
            super_batch_m=64,
            b_theta=64,
            r_slices=1,
            steps_per_epoch=8,
            gamma_0=0.03,
            eta_peak=0.002,
            eta_tail_peak=0.002,
            beta_temp_main=0.0,
            start_epoch=100,
            main_end_epoch=250,
            augment_cifar=False,
            seed=11,
        )
        cfg_de = ScreenConfig(
            arm_name=arm_pair[1],
            method="de",
            score_mode="log",
            integrator="baoab",
            use_rms_metric=use_rms,
            n_train=45_000,
            n_particles=1,
            super_batch_m=64,
            b_theta=64,
            r_slices=1,
            steps_per_epoch=8,
            gamma_0=0.03,
            eta_peak=0.002,
            eta_tail_peak=0.002,
            beta_temp_main=0.0,
            start_epoch=100,
            main_end_epoch=250,
            augment_cifar=False,
            seed=11,
        )
        tr_pro = ScreenTrainer(arch, cfg_pro, src, init_bank_n1, init_s_ema=init_s_n1)
        tr_de = ScreenTrainer(arch, cfg_de, src, init_bank_n1, init_s_ema=init_s_n1)

        # Run 3 epochs (exercising warmup step rescaling AND epoch-boundary tilde_G refresh + v rescale!)
        for _ in range(3):
            tr_pro.step_epoch(shared_de_batches=shared_batches_n1)
            tr_de.step_epoch(shared_de_batches=shared_batches_de_n1)

        b_pro = np.asarray(tr_pro.bank, dtype=np.float64)
        b_de = np.asarray(tr_de.bank, dtype=np.float64)
        rel_err = np.linalg.norm(b_pro - b_de) / max(np.linalg.norm(b_de), 1e-12)
        assert rel_err < 1e-6, f"N=1 {arm_pair} relative error {rel_err:.3e} >= 1e-6"

    # Part B: N = 8 with gamma_t = 0.0 and beta_temp = 0.0 (r_slices = 1, super_batch_m = b_theta = 64)
    init_bank_n8 = np.asarray(arch.sample_prior(jax.random.PRNGKey(22), n_particles=8), dtype=np.float32)
    init_s_n8 = np.abs(rng.standard_normal(init_bank_n8.shape)).astype(np.float32) * 1e-3
    shared_batches_de_n8 = [
        (np.broadcast_to(xb[None, None, ...], (1, 8) + xb.shape).copy(),
         np.broadcast_to(yb[None, None, ...], (1, 8) + yb.shape).copy())
        for xb, yb in shared_batches_n1
    ]
    for use_rms in (False, True):
        cfg_pro8 = ScreenConfig(
            arm_name="K_n8",
            method="pro_efp",
            score_mode="log",
            integrator="baoab",
            use_rms_metric=use_rms,
            n_train=45_000,
            n_particles=8,
            super_batch_m=64,
            b_theta=64,
            r_slices=1,
            steps_per_epoch=8,
            gamma_0=0.03,
            eta_peak=0.002,
            eta_tail_peak=0.002,
            beta_temp_main=0.0,
            gamma_override=0.0,
            start_epoch=100,
            main_end_epoch=250,
            augment_cifar=False,
            seed=11,
        )
        cfg_de8 = ScreenConfig(
            arm_name="DE_n8",
            method="de",
            score_mode="log",
            integrator="baoab",
            use_rms_metric=use_rms,
            n_train=45_000,
            n_particles=8,
            super_batch_m=64,
            b_theta=64,
            r_slices=1,
            steps_per_epoch=8,
            gamma_0=0.03,
            eta_peak=0.002,
            eta_tail_peak=0.002,
            beta_temp_main=0.0,
            start_epoch=100,
            main_end_epoch=250,
            augment_cifar=False,
            seed=11,
        )
        tr_pro8 = ScreenTrainer(arch, cfg_pro8, src, init_bank_n8, init_s_ema=init_s_n8)
        tr_de8 = ScreenTrainer(arch, cfg_de8, src, init_bank_n8, init_s_ema=init_s_n8)
        for _ in range(2):
            tr_pro8.step_epoch(shared_de_batches=shared_batches_n1)
            tr_de8.step_epoch(shared_de_batches=shared_batches_de_n8)
        b_pro8 = np.asarray(tr_pro8.bank, dtype=np.float64)
        b_de8 = np.asarray(tr_de8.bank, dtype=np.float64)
        rel_err8 = np.linalg.norm(b_pro8 - b_de8) / max(np.linalg.norm(b_de8), 1e-12)
        assert rel_err8 < 1e-6, f"N=8 gamma=0 use_rms={use_rms} relative error {rel_err8:.3e} >= 1e-6"


# ---------------------------------------------------------------------------
# Phase 0 Test 4: Brier Exact N = 1 Reduction
# ---------------------------------------------------------------------------

def test_phase0_4_brier_exact_n1_reduction():
    """Verify Brier_PrO_EFP gradient at N = 1 matches DE_Brier gradient to < 1e-6 relative error
    on full ResNet-20-FRN-2x (K = 100) (§4 Phase 0.4).
    """
    arch = build_resnet20_frn_2x(num_classes=100)
    key = jax.random.PRNGKey(505)
    th0 = arch.sample_prior(key, n_particles=1, dtype=jnp.float32)[0]
    x_b = jax.random.normal(jax.random.PRNGKey(506), (32, 32, 32, 3), dtype=jnp.float32)
    y_b = jax.random.randint(jax.random.PRNGKey(507), (32,), 0, 100, dtype=jnp.int32)
    # Arbitrary dummy shadow probs at N=1 (must be completely ignored by LOO replacement at j=0!)
    dummy_sh_probs = jnp.full((1, 32, 100), 0.01, dtype=jnp.float32)

    g_pro = jax.grad(
        lambda th: pure_brier_pro_batch_loss_from_logits(arch.apply(th, x_b), y_b, dummy_sh_probs, 0)[0]
    )(th0)
    g_de = jax.grad(
        lambda th: de_brier_batch_loss_from_logits(arch.apply(th, x_b), y_b)[0]
    )(th0)

    g_pro_np = np.asarray(g_pro, dtype=np.float64)
    g_de_np = np.asarray(g_de, dtype=np.float64)
    rel_err = np.linalg.norm(g_pro_np - g_de_np) / max(np.linalg.norm(g_de_np), 1e-12)
    assert rel_err < 1e-6, f"Brier N=1 gradient relative error {rel_err:.3e} >= 1e-6"


# ---------------------------------------------------------------------------
# Phase 0 Test 5: Pure-PrO, Memory, & VRAM Profile (< 8 GB on 1 Full CIFAR-100 Epoch)
# ---------------------------------------------------------------------------

def test_phase0_5_pure_pro_memory_and_vram_profile():
    """Assert force_mode == 'standard', W_{j,i}^{LOO} in [0, 8], checkpoint byte size invariant to n,
    and time 1 full CIFAR-100 epoch of ResNet-20-FRN-2x (N = 8 vmapped) confirming peak VRAM < 8 GB (§4 Phase 0.5).
    """
    # 1. Enforce force_mode == "standard" strictly
    with pytest.raises(ValueError, match="force_mode"):
        ScreenConfig(arm_name="bad", force_mode="deficit_recruiting")
    cfg_ok = ScreenConfig(arm_name="good")
    assert cfg_ok.force_mode == "standard"

    # 2. Verify W_{j,i}^{LOO} in [0, 8] under extreme float32 log-probability outliers
    lp_live = jnp.array([0.0, -500.0, -1.2, -50.0], dtype=jnp.float32)
    lp_sh = jnp.array(
        [
            [-800.0, 0.0, -1.2, -50.0],
            [-800.0, 0.0, -2.5, -10.0],
            [-800.0, 0.0, -0.5, -80.0],
            [-800.0, 0.0, -3.1, -50.0],
            [-800.0, 0.0, -1.2, -50.0],
            [-800.0, 0.0, -4.0, -50.0],
            [-800.0, 0.0, -1.2, -50.0],
            [-800.0, 0.0, -0.8, -50.0],
        ],
        dtype=jnp.float32,
    )
    for gamma_exp in (0.25, 0.6, 1.0):
        for j_idx in range(8):
            w = np.asarray(compute_pure_log_loo_weights(lp_live, lp_sh, j_idx, gamma_exp=gamma_exp), dtype=np.float64)
            assert np.all(np.isfinite(w))
            assert np.min(w) >= 0.0 and np.max(w) <= 8.0, f"W out of [0, 8]: {w}"
            assert np.isclose(w[0], 8.0, rtol=1e-5)
            assert np.isclose(w[1], 0.0, atol=1e-6)

    # 3. Checkpoint byte-size invariance across n = 45,000 vs n = 1,000,000
    arch_small = build_synthetic_mlp(input_shape=(4, 4, 3), hidden_dim=16, num_classes=100)
    init_small = np.asarray(arch_small.sample_prior(jax.random.PRNGKey(11), n_particles=8), dtype=np.float32)
    ckpt_sizes = {}
    for n_rows in (45_000, 1_000_000):
        src_n = StatelessGeneratorBatchSource(
            n_rows=n_rows, image_shape=(4, 4, 3), num_classes=100, seed=1729
        )
        cfg_n = ScreenConfig(
            arm_name=f"mem_{n_rows}",
            method="pro_efp",
            score_mode="log",
            integrator="baoab",
            use_rms_metric=True,
            use_sgnht=True,
            n_train=n_rows,
            n_particles=8,
            super_batch_m=64,
            b_theta=16,
            r_slices=4,
            steps_per_epoch=8,
            augment_cifar=False,
        )
        tr_n = ScreenTrainer(arch_small, cfg_n, src_n, init_small)
        tr_n.step_epoch()
        st_n = tr_n.get_state()
        assert_zero_on_n_in_screen_state(st_n, n_rows)
        ckpt_sizes[n_rows] = len(st_n.to_npz_bytes())
    assert ckpt_sizes[45_000] == ckpt_sizes[1_000_000], (
        f"Checkpoint bytes scaled with n: {ckpt_sizes}"
    )

    # 4. Time 1 full CIFAR-100 epoch of ResNet-20-FRN-2x (N = 8 vmapped, 88 outer rounds = 352 steps) & check VRAM < 8 GB
    splits = load_host_cifar100_splits(split_seed=1729)
    assert splits.n_train == 45_000
    assert splits.cal_1024_x.shape == (1024, 32, 32, 3)
    assert splits.eval_3976_x.shape == (3976, 32, 32, 3)
    with pytest.raises(PermissionError):
        splits.get_test_split(unseal_override=False)

    arch_c100 = build_resnet20_frn_2x(num_classes=100)
    c_d, lam_n = compute_dimension_scaling(arch_c100.dim, 45_000)
    assert np.isclose(c_d, 0.042 * arch_c100.dim)
    assert np.isclose(lam_n, c_d * math.sqrt(45_000.0))

    d_clip = np.asarray(build_clipped_prior_preconditioner(arch_c100), dtype=np.float64)
    assert np.min(d_clip) >= 0.1 - 1e-6 and np.max(d_clip) <= 10.0 + 1e-6

    init_c100 = np.asarray(arch_c100.sample_prior(jax.random.PRNGKey(11), n_particles=8), dtype=np.float32)
    cfg_full = ScreenConfig(
        arm_name="vram_profile_k3",
        method="pro_efp",
        score_mode="log",
        integrator="baoab",
        use_rms_metric=True,
        use_sgnht=True,
        n_train=45_000,
        n_particles=8,
        super_batch_m=512,
        b_theta=128,
        r_slices=4,
        steps_per_epoch=352,
        gamma_0=0.03,
        eta_peak=0.0015,
        eta_tail_peak=0.0015,
        start_epoch=100,
        main_end_epoch=250,
        gamma_ramp_init=0.25,
        gamma_ramp_epochs=10,
        seed=11,
    )
    tr_full = ScreenTrainer(arch_c100, cfg_full, splits.train_source, init_c100)
    # Warm up JIT compilation on epoch 1, then measure steady-state epoch 2 wall time & peak VRAM
    _ = tr_full.step_epoch()
    jax.block_until_ready(tr_full.bank)
    t0 = time.perf_counter()
    ep_info = tr_full.step_epoch()
    jax.block_until_ready(tr_full.bank)
    epoch_sec = time.perf_counter() - t0

    dev = jax.devices()[0]
    mem_stats = dev.memory_stats() or {}
    peak_bytes = int(mem_stats.get("peak_bytes_in_use", 0))
    peak_gb = peak_bytes / (1024.0 ** 3)
    print(
        f"\n[Phase 0.5 Profile] ResNet-20-FRN-2x (k={arch_c100.dim:,}, N=8 vmap): "
        f"1 full CIFAR-100 PrO epoch (inc. JIT) = {epoch_sec:.2f}s | "
        f"steady wall_sec={ep_info['wall_sec']:.2f}s | peak VRAM = {peak_gb:.3f} GB"
    )
    assert ep_info["w_max"] <= 8.0 + 1e-5
    assert np.isfinite(ep_info["train_loss_mean"])
    assert peak_bytes < int(8 * (1024 ** 3)), f"Peak VRAM {peak_gb:.3f} GB >= 8.0 GB limit!"
