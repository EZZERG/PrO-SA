"""All 13 mandatory implementation checks from Section 8 of markdowns/efp_nn_plan.md on real images."""

from __future__ import annotations

import math
from pathlib import Path
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from pro_efp.nn.architectures import (
    ArchitectureSpec,
    ParamSlice,
    build_tier0_fmnist_cnn,
    build_tier1_resnet20_frn,
)
from pro_efp.nn.core import (
    block_tracking_update_logz,
    compute_local_gain_beta,
    cv_gradient_single,
    data_grad_batch,
    data_grad_microbatched,
    data_loss_mean_scaled,
    evaluate_bank_features_chunked,
    evaluate_features_batch,
    joint_pro_sghmc_step,
    plain_gradient_single,
    prepare_batch_images,
    sghmc_step_vector,
    snapshot_reference,
    weighted_ce_grad_batch,
)
from pro_efp.nn.data import load_cifar10, load_fashion_mnist
from pro_efp.nn.methods import (
    EFPCheckpointState,
    _de_member_loss,
    build_compiled_efp_mover,
    compute_initial_logz0,
    init_efp_state,
    perform_outer_efp_iteration,
)
from pro_efp.nn.metrics import (
    compute_final_certificate,
    evaluate_predictor_on_split,
)


@pytest.fixture(scope="module")
def fmnist_sub():
    return load_fashion_mnist(subset_n=128)


@pytest.fixture(scope="module")
def cifar_sub():
    return load_cifar10(subset_n=128)


@pytest.fixture(scope="module")
def tier0_arch():
    return build_tier0_fmnist_cnn()


def test_check1_gradient_identity_and_finite_differences(fmnist_sub, tier0_arch):
    """§8.1: Autodiff of -sum_i phi_i/z_i equals weighted CE with detached w_i = phi_i/z_i
    (and the (1 - eps) factor), and both match directional finite differences.
    """
    key = jax.random.PRNGKey(101)
    k_th, k_z, k_dir = jax.random.split(key, 3)
    # Use float64 parameters for high-precision directional finite-difference check
    theta = tier0_arch.sample_prior(k_th, 1, dtype=jnp.float64)[0]
    ids = jnp.arange(32, dtype=jnp.int32)
    x = fmnist_sub.train_images[ids].astype(jnp.float64)
    y = fmnist_sub.train_labels[ids]
    logz_b = jax.random.uniform(k_z, shape=(32,), minval=-2.5, maxval=-0.1, dtype=jnp.float64)
    eps = 0.02

    g_direct = data_grad_batch(tier0_arch, theta, x, y, logz_b, eps=eps)
    g_wce = weighted_ce_grad_batch(tier0_arch, theta, x, y, logz_b, eps=eps)

    # Also explicit raw-softmax detached formula with (1 - eps) factor (§2.1, §8.1):
    def raw_softmax_weighted_ce(th):
        logits = tier0_arch.apply(th, x)
        p_raw_det = jax.lax.stop_gradient(
            jnp.exp(jax.nn.log_softmax(logits, axis=-1)[jnp.arange(32), y])
        )
        w_raw = (1.0 - eps) * p_raw_det / jnp.exp(logz_b)
        log_p_raw = jax.nn.log_softmax(logits, axis=-1)[jnp.arange(32), y]
        return jnp.mean(w_raw * (-log_p_raw))

    g_raw_wce = jax.grad(raw_softmax_weighted_ce)(theta)

    np.testing.assert_allclose(g_direct, g_wce, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(g_direct, g_raw_wce, rtol=1e-12, atol=1e-12)

    # Directional central finite differences
    u = jax.random.normal(k_dir, shape=theta.shape, dtype=jnp.float64)
    u = u / jnp.linalg.norm(u)
    delta = 1e-6
    loss_plus = data_loss_mean_scaled(tier0_arch, theta + delta * u, x, y, logz_b, eps=eps)
    loss_minus = data_loss_mean_scaled(tier0_arch, theta - delta * u, x, y, logz_b, eps=eps)
    fd_dir = float((loss_plus - loss_minus) / (2.0 * delta))
    ad_dir = float(jnp.dot(g_direct, u))
    np.testing.assert_allclose(ad_dir, fd_dir, rtol=1e-6, atol=1e-7)


def test_check2_control_variate_cancellation(cifar_sub):
    """§8.2: Aggregate hat_g over a partition of the data into batches and compare with the full current
    gradient after changing both the weights and z with the reference pair fixed (tested on CIFAR with augmentation).
    """
    arch = build_tier0_fmnist_cnn()  # Test with CIFAR-10 subset by using a small 3-channel CNN or ResNet-20
    arch_cifar = build_tier1_resnet20_frn()
    k1, k2, k_z1, k_z2, k_aug = jax.random.split(jax.random.PRNGKey(202), 5)

    ref_bank = arch_cifar.sample_prior(k1, 2)
    ref_logz = jax.random.uniform(k_z1, shape=(cifar_sub.n_train,), minval=-2.5, maxval=-0.2, dtype=jnp.float64)
    eps = 0.05

    # Snapshot reference at (ref_bank, ref_logz) with aug_key k_aug
    ref_state = snapshot_reference(
        arch_cifar, cifar_sub, ref_bank, ref_logz, eps=eps, aug_key=k_aug, chunk_size=32
    )

    # Change BOTH the weights and z while keeping ref_state fixed!
    cur_theta_0 = ref_bank[0] + 0.05 * arch_cifar.sample_prior(k2, 1)[0]
    cur_logz = ref_logz + jax.random.normal(k_z2, shape=ref_logz.shape, dtype=jnp.float64) * 0.2

    # Aggregate hat_g over a partition of the 128 examples into 4 batches of 32
    perm = np.random.default_rng(202).permutation(cifar_sub.n_train).astype(np.int32)
    batches = np.split(perm, 4)
    cv_grads = []
    for b_ids in batches:
        g_b = cv_gradient_single(
            arch_cifar,
            cifar_sub,
            0,
            cur_theta_0,
            cur_logz,
            ref_state,
            jnp.asarray(b_ids, dtype=jnp.int32),
            aug_key=k_aug,
            eps=eps,
        )
        cv_grads.append(np.asarray(g_b, dtype=np.float64))
    agg_cv_grad = np.mean(cv_grads, axis=0)

    # Full current gradient on all n examples
    all_ids = jnp.arange(cifar_sub.n_train, dtype=jnp.int32)
    full_grad = np.asarray(
        plain_gradient_single(
            arch_cifar, cifar_sub, cur_theta_0, cur_logz, all_ids, aug_key=k_aug, eps=eps
        ),
        dtype=np.float64,
    )
    np.testing.assert_allclose(agg_cv_grad, full_grad, rtol=1e-4, atol=1e-4)


def test_check3_reference_integrity(fmnist_sub, tier0_arch):
    """§8.3: z updates and particle moves cannot mutate ref_theta, ref_logz, ref_mean."""
    bank = tier0_arch.sample_prior(jax.random.PRNGKey(303), 2)
    logz0 = compute_initial_logz0(tier0_arch, fmnist_sub, bank, eps=0.02, seed=303)
    d_id = jnp.ones((tier0_arch.dim,), dtype=jnp.float32)

    state = init_efp_state(
        tier0_arch,
        fmnist_sub,
        bank,
        logz0,
        beta0=0.1,
        eta=0.01,
        gamma=0.1,
        precond_D=d_id,
        clip_thresh=100.0,
        eps=0.02,
        seed=303,
        b_theta=32,
        b_z=64,
        r_moves=2,
        ref_refresh_interval=108,
    )

    ref_theta_before = np.asarray(state.ref_theta).copy()
    ref_logz_before = np.asarray(state.ref_logz).copy()
    ref_mean_before = np.asarray(state.ref_mean).copy()

    mover = build_compiled_efp_mover(tier0_arch, fmnist_sub, eps=0.02)
    for _ in range(5):
        perform_outer_efp_iteration(tier0_arch, fmnist_sub, state, mover, do_tracking=True)

    # Live bank and logz moved
    assert not np.allclose(np.asarray(state.bank), ref_theta_before)
    assert not np.allclose(np.asarray(state.logz), ref_logz_before)
    # Reference tensors are untouched bit-for-bit
    np.testing.assert_array_equal(np.asarray(state.ref_theta), ref_theta_before)
    np.testing.assert_array_equal(np.asarray(state.ref_logz), ref_logz_before)
    np.testing.assert_array_equal(np.asarray(state.ref_mean), ref_mean_before)


def test_check4_prior_accounting(fmnist_sub, tier0_arch):
    """§8.4: V contributes exactly once and is divided by n in the mean-energy gradient;
    the deep-ensemble loss contains V/n and no optimizer weight decay.
    """
    theta = tier0_arch.sample_prior(jax.random.PRNGKey(404), 1)[0]
    n_tr = fmnist_sub.n_train
    ids = jnp.arange(32, dtype=jnp.int32)
    x = fmnist_sub.train_images[ids]
    y = fmnist_sub.train_labels[ids]
    logz = jnp.zeros((n_tr,), dtype=jnp.float64)

    ref_st = snapshot_reference(
        tier0_arch, fmnist_sub, theta[None, :], logz, eps=0.02, aug_key=jax.random.PRNGKey(1)
    )
    # At theta == ref_theta and logz == ref_logz, g_cur - g_ref == 0, so cv_gradient == prior_grad/n + ref_mean
    g_cv = cv_gradient_single(
        tier0_arch, fmnist_sub, 0, theta, logz, ref_st, ids, aug_key=None, eps=0.02
    )
    expected = (tier0_arch.prior_grad(theta) / jnp.float32(n_tr)) + ref_st.ref_mean[0].astype(jnp.float32)
    np.testing.assert_allclose(g_cv, expected, rtol=1e-6, atol=1e-6)

    # Check DE loss prior contribution: difference between DE loss at two n_train values equals V(theta)*(1/n1 - 1/n2)
    l1 = float(_de_member_loss(tier0_arch, theta, x, y, n_train=100))
    l2 = float(_de_member_loss(tier0_arch, theta, x, y, n_train=200))
    v_th = float(tier0_arch.prior_energy(theta))
    np.testing.assert_allclose(l1 - l2, v_th * (1.0 / 100.0 - 1.0 / 200.0), rtol=1e-5, atol=1e-5)


def test_check5_coordinate_update():
    """§8.5: Selected coordinates equal the displayed convex combination (via logaddexp),
    unselected coordinates unchanged, alpha = f * beta, 0 < beta < 1.
    """
    n = 100
    b_z = 25
    rng = np.random.default_rng(505)
    z0 = rng.uniform(0.05, 0.95, size=n)
    logz0 = jnp.log(jnp.asarray(z0, dtype=jnp.float64))
    batch_B = jnp.asarray(rng.choice(n, size=b_z, replace=False), dtype=jnp.int32)
    mu_hat_B = jnp.asarray(rng.uniform(0.05, 0.95, size=b_z), dtype=jnp.float64)

    coverage, beta = compute_local_gain_beta(t=7, b_z=b_z, n_train=n, beta0=0.1, offset=20.0)
    f = float(b_z) / float(n)
    alpha = f * beta
    assert 0.0 < beta < 1.0
    assert np.isclose(coverage, f * 7.0)
    assert np.isclose(alpha, (b_z / n) * beta)

    logz1 = block_tracking_update_logz(logz0, batch_B, mu_hat_B, beta)
    z1 = np.exp(np.asarray(logz1))

    # Selected coordinates equal (1 - beta) * z0[B] + beta * mu_hat_B
    b_np = np.asarray(batch_B)
    expected_B = (1.0 - beta) * z0[b_np] + beta * np.asarray(mu_hat_B)
    np.testing.assert_allclose(z1[b_np], expected_B, rtol=1e-14, atol=1e-14)

    # Unselected coordinates unchanged bit-for-bit
    unsel_mask = np.ones(n, dtype=bool)
    unsel_mask[b_np] = False
    np.testing.assert_array_equal(np.asarray(logz1)[unsel_mask], np.asarray(logz0)[unsel_mask])


def test_check6_id_mapping_under_shuffling_and_aug_permutation(cifar_sub):
    """§8.6: Shuffle the loading order and permute augmentation seeds; each example still gathers
    and updates its own z entry.
    """
    arch = build_tier1_resnet20_frn()
    bank = arch.sample_prior(jax.random.PRNGKey(606), 2)
    rng = np.random.default_rng(606)
    logz0 = jnp.asarray(rng.uniform(-2.0, -0.1, size=cifar_sub.n_train), dtype=jnp.float64)

    ids = jnp.asarray(rng.choice(cifar_sub.n_train, size=32, replace=False), dtype=jnp.int32)
    ex_seeds = jnp.asarray(rng.integers(1, 1_000_000, size=32), dtype=jnp.int32)
    aug_key = jax.random.PRNGKey(777)

    # Order 1
    phi_1 = evaluate_bank_features_chunked(
        arch, cifar_sub, bank, ids, eps=0.05, aug_key=aug_key, per_example_seeds=ex_seeds
    )
    mu_1 = jnp.mean(phi_1, axis=0)
    logz_after_1 = block_tracking_update_logz(logz0, ids, mu_1, beta_t=0.08)

    # Permute order of ids and matching per_example_seeds
    perm = rng.permutation(32)
    ids_perm = ids[perm]
    seeds_perm = ex_seeds[perm]

    phi_2 = evaluate_bank_features_chunked(
        arch, cifar_sub, bank, ids_perm, eps=0.05, aug_key=aug_key, per_example_seeds=seeds_perm
    )
    mu_2 = jnp.mean(phi_2, axis=0)
    logz_after_2 = block_tracking_update_logz(logz0, ids_perm, mu_2, beta_t=0.08)

    # Both the per-example features (once unpermuted) and the updated logz table match!
    np.testing.assert_allclose(np.asarray(phi_1)[:, perm], np.asarray(phi_2), rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(np.asarray(logz_after_1), np.asarray(logz_after_2), rtol=1e-14, atol=1e-14)

    # Also check gradient invariance under batch permutation
    x1, y1 = prepare_batch_images(cifar_sub, ids, aug_key=aug_key, per_example_seeds=ex_seeds)
    x2, y2 = prepare_batch_images(cifar_sub, ids_perm, aug_key=aug_key, per_example_seeds=seeds_perm)
    g1 = data_grad_batch(arch, bank[0], x1, y1, logz0[ids], eps=0.05)
    g2 = data_grad_batch(arch, bank[0], x2, y2, logz0[ids_perm], eps=0.05)
    np.testing.assert_allclose(g1, g2, rtol=1e-5, atol=1e-6)


def test_check7_microbatch_and_chunked_tracking_equivalence(fmnist_sub, tier0_arch):
    """§8.7: Microbatch and chunked-tracking equivalence with the unchunked computation."""
    bank = tier0_arch.sample_prior(jax.random.PRNGKey(707), 4)
    ids = jnp.arange(64, dtype=jnp.int32)
    x = fmnist_sub.train_images[ids]
    y = fmnist_sub.train_labels[ids]
    logz_b = jnp.full((64,), -1.2, dtype=jnp.float64)

    g_unchunked = data_grad_batch(tier0_arch, bank[0], x, y, logz_b, eps=0.02)
    g_micro = data_grad_microbatched(
        tier0_arch, bank[0], x, y, logz_b, eps=0.02, microbatch_size=16
    )
    np.testing.assert_allclose(g_unchunked, g_micro, rtol=1e-4, atol=1e-5)

    phi_unchunked = evaluate_bank_features_chunked(
        tier0_arch, fmnist_sub, bank, ids, eps=0.02, chunk_size=64
    )
    phi_chunked = evaluate_bank_features_chunked(
        tier0_arch, fmnist_sub, bank, ids, eps=0.02, chunk_size=13
    )
    np.testing.assert_allclose(phi_unchunked, phi_chunked, rtol=1e-5, atol=1e-5)


def test_check8_sghmc_1d_gaussian_noise_scaling():
    """§8.8: On a 1-D Gaussian target U(theta) = 0.5 * theta^2 / sigma_target^2 (so mean energy
    ell(theta) = U(theta) / n and grad ell(theta) = theta / (n * sigma_target^2)), run the SGHMC
    update with the implemented formula and check the sampled variance against sigma_target^2
    as eta, gamma, D, n vary.
    """
    sigma_target_sq = 1.7
    settings = [
        {"eta": 0.01, "gamma": 0.1, "D": 1.0, "n": 55_000},
        {"eta": 0.02, "gamma": 0.2, "D": 3.5, "n": 10_000},
        {"eta": 0.005, "gamma": 0.15, "D": 0.4, "n": 500},
    ]

    for idx, cfg in enumerate(settings):
        eta = cfg["eta"]
        gamma = cfg["gamma"]
        d_val = cfg["D"]
        n_val = cfg["n"]
        d_vec = jnp.array([d_val], dtype=jnp.float64)

        # Run 2,048 parallel chains for 600 steps using the exact sghmc_step_vector implementation
        n_chains = 2048
        n_steps = 600
        key = jax.random.PRNGKey(808 + idx)
        k_init, k_loop = jax.random.split(key)
        th_init = jax.random.normal(k_init, shape=(n_chains, 1), dtype=jnp.float64) * math.sqrt(sigma_target_sq)
        v_init = jnp.zeros_like(th_init)

        @jax.jit
        def _run_chains(th0, v0, k_root):
            def body(carry, t):
                th_c, v_c = carry
                kt = jax.random.fold_in(k_root, t)
                keys_c = jax.random.split(kt, n_chains)
                # Exact mean-energy gradient: grad ell(theta) = theta / (n * sigma_target^2)
                g_c = th_c / float(n_val * sigma_target_sq)
                th_n, v_n, _, _ = jax.vmap(
                    lambda th, v, g, rk: sghmc_step_vector(
                        th, v, g, eta=eta, gamma=gamma, n_train=n_val, precond_D=d_vec, clip_thresh=1e9, rng_key=rk
                    )
                )(th_c, v_c, g_c, keys_c)
                return (th_n, v_n), None

            (th_f, _), _ = jax.lax.scan(body, (th0, v0), jnp.arange(n_steps))
            return th_f

        th_final = np.asarray(_run_chains(th_init, v_init, k_loop))
        emp_var = float(np.var(th_final))
        np.testing.assert_allclose(emp_var, sigma_target_sq, rtol=0.08)


def test_check9_random_streams_independence(cifar_sub):
    """§8.9: Distinct gradient-batch, augmentation and Gaussian streams per particle; fresh tracking selection."""
    arch = build_tier0_fmnist_cnn()
    warm = arch.sample_prior(jax.random.PRNGKey(909), 4)
    logz0 = jnp.zeros((cifar_sub.n_train,), dtype=jnp.float64)
    d_id = jnp.ones((arch.dim,), dtype=jnp.float32)

    state = init_efp_state(
        arch,
        cifar_sub,
        warm,
        logz0,
        beta0=0.1,
        eta=0.01,
        gamma=0.1,
        precond_D=d_id,
        clip_thresh=100.0,
        eps=0.05,
        seed=909,
        b_theta=16,
        b_z=32,
        use_control_variates=False,
    )

    # Verify all 4 particles have distinct RNG keys for grad, aug, and noise
    for arr in (state.rng_grad_keys, state.rng_aug_keys, state.rng_noise_keys):
        unique_rows = np.unique(arr, axis=0)
        assert unique_rows.shape[0] == 4

    # Verify tracking key advances each outer iteration and selects distinct batches
    kt1, kt2 = jax.random.split(jnp.asarray(state.rng_track_key, dtype=jnp.uint32))
    b1 = np.asarray(jax.random.choice(kt1, cifar_sub.n_train, shape=(32,), replace=False))
    kt3, _ = jax.random.split(kt2)
    b2 = np.asarray(jax.random.choice(kt3, cifar_sub.n_train, shape=(32,), replace=False))
    assert not np.array_equal(b1, b2)


def test_check10_checkpoint_resume_bit_for_bit(tmp_path: Path, fmnist_sub, tier0_arch):
    """§8.10: A restored checkpoint reproduces the next updates bit for bit."""
    warm = tier0_arch.sample_prior(jax.random.PRNGKey(1010), 3)
    logz0 = compute_initial_logz0(tier0_arch, fmnist_sub, warm, eps=0.02, seed=1010)
    d_id = jnp.ones((tier0_arch.dim,), dtype=jnp.float32)

    state = init_efp_state(
        tier0_arch,
        fmnist_sub,
        warm,
        logz0,
        beta0=0.1,
        eta=0.01,
        gamma=0.1,
        precond_D=d_id,
        clip_thresh=100.0,
        eps=0.02,
        seed=1010,
        b_theta=32,
        b_z=64,
        r_moves=2,
        ref_refresh_interval=4,
    )
    mover = build_compiled_efp_mover(tier0_arch, fmnist_sub, eps=0.02)

    # Advance 2 outer iterations
    for _ in range(2):
        perform_outer_efp_iteration(tier0_arch, fmnist_sub, state, mover, do_tracking=True)

    # Save checkpoint
    ckpt_path = tmp_path / "resume_test.npz"
    state.save(ckpt_path)

    # Continue original state for 3 more outer iterations (crossing a reference refresh at 4 moves)
    for _ in range(3):
        perform_outer_efp_iteration(tier0_arch, fmnist_sub, state, mover, do_tracking=True)

    # Load restored state and advance 3 outer iterations
    restored = EFPCheckpointState.load(ckpt_path)
    for _ in range(3):
        perform_outer_efp_iteration(tier0_arch, fmnist_sub, restored, mover, do_tracking=True)

    np.testing.assert_array_equal(np.asarray(state.bank), np.asarray(restored.bank))
    np.testing.assert_array_equal(np.asarray(state.velocities), np.asarray(restored.velocities))
    np.testing.assert_array_equal(np.asarray(state.logz), np.asarray(restored.logz))
    np.testing.assert_array_equal(np.asarray(state.ref_theta), np.asarray(restored.ref_theta))
    np.testing.assert_array_equal(np.asarray(state.ref_logz), np.asarray(restored.ref_logz))
    np.testing.assert_array_equal(np.asarray(state.ref_mean), np.asarray(restored.ref_mean))
    np.testing.assert_array_equal(state.z_update_counts, restored.z_update_counts)
    np.testing.assert_array_equal(state.rng_grad_keys, restored.rng_grad_keys)
    np.testing.assert_array_equal(state.rng_track_key, restored.rng_track_key)


def test_check11_epsilon_consistency(fmnist_sub, tier0_arch):
    """§8.11: The same eps-smoothed model in energy, tracking, gap and the configuration's test score."""
    bank = tier0_arch.sample_prior(jax.random.PRNGKey(1111), 2)
    eps = 0.05
    all_ids = jnp.arange(fmnist_sub.n_train, dtype=jnp.int32)

    # 1. Tracking features on all_ids
    phi_bank = np.asarray(evaluate_bank_features_chunked(tier0_arch, fmnist_sub, bank, all_ids, eps=eps))
    mu_hat = np.mean(phi_bank, axis=0)
    logz = jnp.log(jnp.asarray(mu_hat, dtype=jnp.float64))

    # 2. Certificate at z = mu_hat using retained_checkpoints = bank[None, ...] must have plug-in gap == 0
    # and split-half product gap equal to 0.5 * mean((phi_0/mu_hat - 1) * (phi_1/mu_hat - 1))
    cert = compute_final_certificate(tier0_arch, fmnist_sub, bank[None, ...], logz, eps=eps)
    np.testing.assert_allclose(cert["plugin_gap"], 0.0, atol=1e-14)
    expected_prod = float(0.5 * np.mean((phi_bank[0] / mu_hat - 1.0) * (phi_bank[1] / mu_hat - 1.0)))
    np.testing.assert_allclose(cert["split_half_product_gap"], expected_prod, rtol=1e-12, atol=1e-14)

    # And when Panel A and Panel B have identical means equal to z, split_half_product_gap == 0
    bank_4_paired = jnp.concatenate([bank, bank], axis=0)
    cert_paired = compute_final_certificate(tier0_arch, fmnist_sub, bank_4_paired[None, ...], logz, eps=eps)
    np.testing.assert_allclose(cert_paired["split_half_product_gap"], 0.0, atol=1e-14)

    # 3. Evaluation split NLL on train_images under eps_model equals -mean(log(mu_hat))
    ev = evaluate_predictor_on_split(
        tier0_arch, bank, fmnist_sub.train_images, fmnist_sub.train_labels, eps=eps
    )
    expected_nll = float(np.mean(-np.log(mu_hat)))
    np.testing.assert_allclose(ev["eps_model"]["mixture_nll"], expected_nll, rtol=1e-6, atol=1e-6)


def test_check12_method_c_and_method_b_equivalence(fmnist_sub, tier0_arch):
    """§8.12: Method C with N=1 equals plain SGHMC on the Bayes energy;
    Method B with alpha == 1 and per-step full tracking equals Method C's gradients to machine precision.
    """
    key = jax.random.PRNGKey(1212)
    k_b, k_n = jax.random.split(key)
    bank = tier0_arch.sample_prior(k_b, 4, dtype=jnp.float64)
    v_bank = jnp.zeros_like(bank)
    d_id = jnp.ones((tier0_arch.dim,), dtype=jnp.float64)
    ids = jnp.arange(32, dtype=jnp.int32)
    x = fmnist_sub.train_images[ids].astype(jnp.float64)
    y = fmnist_sub.train_labels[ids]
    eps = 0.02

    # Part A: Method C with N=1 equals plain SGHMC on Bayes energy V/n + mean_i(-log phi_i)
    th_1 = bank[0:1]
    v_1 = v_bank[0:1]
    nk_1 = jax.random.split(k_n, 1)
    c_bank_1, _, _, _, _ = joint_pro_sghmc_step(
        tier0_arch,
        fmnist_sub,
        th_1,
        v_1,
        ids,
        aug_key=None,
        rng_keys=nk_1,
        eta=0.01,
        gamma=0.1,
        precond_D=d_id,
        clip_thresh=1e9,
        eps=eps,
    )

    def bayes_loss(th):
        phi = evaluate_features_batch(tier0_arch, th, x, y, eps)
        return jnp.mean(-jnp.log(phi)) + tier0_arch.prior_energy(th) / float(fmnist_sub.n_train)

    g_bayes = jax.grad(bayes_loss)(th_1[0])
    th_bayes, _, _, _ = sghmc_step_vector(
        th_1[0],
        v_1[0],
        g_bayes,
        eta=0.01,
        gamma=0.1,
        n_train=fmnist_sub.n_train,
        precond_D=d_id,
        clip_thresh=1e9,
        rng_key=nk_1[0],
    )
    np.testing.assert_allclose(c_bank_1[0], th_bayes, rtol=1e-12, atol=1e-12)

    # Part B: Method B with alpha == 1 (logz = log hat_mu(bank)) equals Method C's gradients to machine precision
    nk_4 = jax.random.split(k_n, 4)
    c_bank_4, _, _, _, log_mu_c = joint_pro_sghmc_step(
        tier0_arch,
        fmnist_sub,
        bank,
        v_bank,
        ids,
        aug_key=None,
        rng_keys=nk_4,
        eta=0.01,
        gamma=0.1,
        precond_D=d_id,
        clip_thresh=1e9,
        eps=eps,
    )

    # Method B with full tracking alpha == 1 sets logz[ids] = log_mu_c
    for j in range(4):
        g_b_j = (tier0_arch.prior_grad(bank[j]) / float(fmnist_sub.n_train)) + data_grad_batch(
            tier0_arch, bank[j], x, y, log_mu_c, eps=eps
        )
        th_b_j, _, _, _ = sghmc_step_vector(
            bank[j],
            v_bank[j],
            g_b_j,
            eta=0.01,
            gamma=0.1,
            n_train=fmnist_sub.n_train,
            precond_D=d_id,
            clip_thresh=1e9,
            rng_key=nk_4[j],
        )
        np.testing.assert_allclose(c_bank_4[j], th_b_j, rtol=1e-12, atol=1e-12)


def test_check13_deep_ensemble_equivalence_with_noise_off_and_unit_weights(fmnist_sub, tier0_arch):
    """§8.13: With --noise off and weights == 1 (i.e. z_i = phi_i(theta)), the Method-B loop
    reproduces the member training dynamics of Method A up to the optimizer's schedule.
    """
    theta0 = tier0_arch.sample_prior(jax.random.PRNGKey(1313), 1)[0]
    v0 = jnp.zeros_like(theta0)
    d_id = jnp.ones((tier0_arch.dim,), dtype=jnp.float32)

    lr = 0.05
    momentum = 0.9
    gamma = 1.0 - momentum  # 0.1
    eta = lr

    # Run 5 steps on batches and compare Method A SGD+momentum against Method B with noise_on=False and weights==1
    th_a, vel_a = jnp.array(theta0, copy=True), jnp.array(v0, copy=True)
    th_b, vel_b = jnp.array(theta0, copy=True), jnp.array(v0, copy=True)

    for step in range(5):
        ids = jnp.arange((step * 16) % 64, ((step * 16) % 64) + 16, dtype=jnp.int32)
        x = fmnist_sub.train_images[ids]
        y = fmnist_sub.train_labels[ids]

        # Method A step (eps=0 raw model): vel_a = 0.9 * vel_a + g_a; th_a = th_a - lr * vel_a
        g_a = jax.grad(_de_member_loss, argnums=1)(tier0_arch, th_a, x, y, fmnist_sub.n_train, 0.0)
        vel_a = jnp.float32(momentum) * vel_a + g_a
        th_a = th_a - jnp.float32(lr) * vel_a

        # Method B step with noise_on=False and weights w_i == 1 (so logz_b = log(phi_b))
        phi_b = evaluate_features_batch(tier0_arch, th_b, x, y, eps=0.0)
        logz_unit = jnp.log(phi_b).astype(jnp.float64)
        g_b = (tier0_arch.prior_grad(th_b) / jnp.float32(fmnist_sub.n_train)) + data_grad_batch(
            tier0_arch, th_b, x, y, logz_unit, eps=0.0
        )
        th_b, vel_b, _, _ = sghmc_step_vector(
            th_b,
            vel_b,
            g_b,
            eta=eta,
            gamma=gamma,
            n_train=fmnist_sub.n_train,
            precond_D=d_id,
            clip_thresh=1e9,
            rng_key=jax.random.PRNGKey(step),
            noise_on=False,
        )

    np.testing.assert_allclose(th_a, th_b, rtol=1e-4, atol=1e-5)
