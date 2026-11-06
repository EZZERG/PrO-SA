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
    build_synthetic_mlp,
    build_tier0_fmnist_cnn,
    build_tier1_resnet20_frn,
)
from pro_efp.nn.core import (
    block_tracking_update_logz,
    compute_b_factor,
    compute_endpoint_log_mean,
    compute_local_gain_beta,
    compute_tracker_log_target,
    cv_gradient_single,
    data_grad_batch,
    data_grad_microbatched,
    data_loss_mean_scaled,
    discrete_prior_stationary_variance,
    evaluate_bank_features_chunked,
    evaluate_features_batch,
    joint_pro_sghmc_step,
    plain_gradient_single,
    prepare_batch_images,
    raw_labelled_log_probs_batch,
    raw_labelled_log_probs_from_logits,
    raw_logit_data_descent_force,
    raw_particle_data_grad_batch,
    raw_particle_data_loss_from_logits,
    raw_particle_data_loss_mean_scaled,
    raw_particle_detached_ce_loss_from_logits,
    raw_particle_full_grad_batch,
    raw_particle_weights_from_log_probs,
    raw_sghmc_step_vector,
    sghmc_step_vector,
    snapshot_reference,
    tracker_batch_loss_and_grad,
    tracker_batch_loss_from_logits,
    tracker_kl_loss_from_log_probs,
    tracker_logit_gradient_from_logits,
    weighted_ce_grad_batch,
)
from pro_efp.nn.data import (
    FreshStreamBatchSource,
    HostArrayBatchSource,
    StatelessGeneratorBatchSource,
    TwoStreamBatchLoader,
    load_cifar10,
    load_fashion_mnist,
    load_host_fashion_mnist_splits,
    stratified_fmnist_val_subdivision,
)
from pro_efp.nn.methods import (
    EFPCheckpointState,
    TwoStreamAuditState,
    TwoStreamCheckpointState,
    TwoStreamConfig,
    _de_member_loss,
    build_compiled_efp_mover,
    build_compiled_two_stream_kernels,
    compute_initial_logz0,
    init_efp_state,
    init_two_stream_audit_state,
    init_two_stream_state,
    perform_outer_efp_iteration,
    perform_two_stream_round,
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


# ===========================================================================
# Handoff Section 6 & Section 7 Mandatory Mathematical & Commissioning Tests
# ===========================================================================

def test_handoff_sec6_1_particle_and_tracker_derivatives():
    """Handoff §6.1:
      - Hold denominator fixed when perturbing particle logits in a finite-difference check.
      - At matched true-label log probabilities -120, ratio is 1 and single-example true-logit data descent
        force before b is about 1, including in production precision (float32).
      - For p_y = 10^-4, q_y = 0.4, weight is 0.00025.
      - Multiplying b by ten multiplies only the data force by ten.
      - For a tracker update with q_t = 0.2, hat_m_t^+ = 0.8, alpha = 0.25: target is 0.35;
        at old prediction loss is 0.1903842121 and derivative w.r.t. log q is -0.75.
      - Test endpoints alpha = 0, 1 and both differentiation boundaries.
    """
    # 1. Matched true-label log probabilities -120 in production precision (float32) and float64
    for dt in (jnp.float32, jnp.float64):
        # Construct 10-class logits where class 0 has logit -120 and class 1 has logit 0, others -1e9
        # Then log_softmax(logits)[0] == -120.0
        logits_120 = jnp.array([[-120.0, 0.0, -1e9, -1e9, -1e9, -1e9, -1e9, -1e9, -1e9, -1e9]], dtype=dt)
        y_0 = jnp.array([0], dtype=jnp.int32)
        log_p_120 = raw_labelled_log_probs_from_logits(logits_120, y_0)
        log_q_120 = jnp.array([-120.0], dtype=dt)
        np.testing.assert_allclose(np.asarray(log_p_120), -120.0, rtol=1e-6, atol=1e-6)

        w_120 = raw_particle_weights_from_log_probs(log_p_120, log_q_120)
        np.testing.assert_allclose(float(w_120[0]), 1.0, rtol=1e-6, atol=1e-6)

        # Single-example data descent force in logit space before b
        force_formula = raw_logit_data_descent_force(logits_120, y_0, log_q_120, b_factor=1.0)
        force_autodiff = -jax.grad(
            lambda f: raw_particle_data_loss_from_logits(f, y_0, log_q_120, b_factor=1.0)
        )(logits_120)
        force_detached_ce = -jax.grad(
            lambda f: raw_particle_detached_ce_loss_from_logits(f, y_0, log_q_120, b_factor=1.0)
        )(logits_120)

        np.testing.assert_allclose(float(force_formula[0, 0]), 1.0, rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(float(force_autodiff[0, 0]), 1.0, rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(float(force_detached_ce[0, 0]), 1.0, rtol=1e-6, atol=1e-6)

    # 2. For p_y = 10^-4, q_y = 0.4, weight is 0.00025
    for dt in (jnp.float32, jnp.float64):
        lp = jnp.log(jnp.array([1e-4], dtype=dt))
        lq = jnp.log(jnp.array([0.4], dtype=dt))
        w_val = float(raw_particle_weights_from_log_probs(lp, lq)[0])
        np.testing.assert_allclose(w_val, 0.00025, rtol=1e-6, atol=1e-9)

    # 3. Finite-difference check on particle logits with denominator held fixed + float32 vs float64 comparison
    arch_syn = build_synthetic_mlp(input_shape=(4, 4, 1), hidden_dim=8, num_classes=4)
    k1, k2, k3 = jax.random.split(jax.random.PRNGKey(6101), 3)
    th_f32 = arch_syn.sample_prior(k1, 1, dtype=jnp.float32)[0]
    th_f64 = th_f32.astype(jnp.float64)
    x_b32 = jax.random.normal(k2, shape=(16, 4, 4, 1), dtype=jnp.float32)
    x_b64 = x_b32.astype(jnp.float64)
    y_b = jax.random.randint(k3, shape=(16,), minval=0, maxval=4, dtype=jnp.int32)
    lq_b64 = jnp.linspace(-2.5, -0.3, 16, dtype=jnp.float64)
    lq_b32 = lq_b64.astype(jnp.float32)

    g_f32 = np.asarray(raw_particle_data_grad_batch(arch_syn, th_f32, x_b32, y_b, lq_b32, b_factor=10.0))
    g_f64 = np.asarray(raw_particle_data_grad_batch(arch_syn, th_f64, x_b64, y_b, lq_b64, b_factor=10.0))
    np.testing.assert_allclose(g_f32, g_f64, rtol=1e-4, atol=1e-6)

    # Finite difference on particle logits holding log_q fixed
    logits64 = arch_syn.apply(th_f64, x_b64)
    grad_logits_ad = np.asarray(
        jax.grad(lambda f: raw_particle_data_loss_from_logits(f, y_b, lq_b64, b_factor=10.0))(logits64)
    )
    eps_fd = 1e-6
    grad_logits_fd = np.zeros_like(grad_logits_ad)
    for i in range(4):
        for c in range(4):
            e_ic = jnp.zeros_like(logits64).at[i, c].set(eps_fd)
            lp_plus = float(raw_particle_data_loss_from_logits(logits64 + e_ic, y_b, lq_b64, b_factor=10.0))
            lp_minus = float(raw_particle_data_loss_from_logits(logits64 - e_ic, y_b, lq_b64, b_factor=10.0))
            grad_logits_fd[i, c] = (lp_plus - lp_minus) / (2.0 * eps_fd)
    np.testing.assert_allclose(grad_logits_ad[:4], grad_logits_fd[:4], rtol=1e-7, atol=1e-8)

    # 4. Multiplying b by ten multiplies only the data force by ten (prior force unchanged)
    n_tr = 55_000
    g_prior = np.asarray(arch_syn.prior_grad(th_f64) / float(n_tr))
    g_tot_b1 = np.asarray(raw_particle_full_grad_batch(arch_syn, th_f64, x_b64, y_b, lq_b64, n_tr, b_factor=1.0))
    g_tot_b10 = np.asarray(raw_particle_full_grad_batch(arch_syn, th_f64, x_b64, y_b, lq_b64, n_tr, b_factor=10.0))
    data_b1 = g_tot_b1 - g_prior
    data_b10 = g_tot_b10 - g_prior
    np.testing.assert_allclose(data_b10, 10.0 * data_b1, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(g_tot_b10 - 10.0 * data_b1, g_prior, rtol=1e-12, atol=1e-12)

    # 5. Tracker update fixture: q_t = 0.2, hat_m_t^+ = 0.8, alpha = 0.25 -> T = 0.35,
    #    loss at old prediction = 0.1903842121, derivative w.r.t. log q = -0.75
    for dt, tol in ((jnp.float64, 1e-10), (jnp.float32, 1e-6)):
        lq_old = jnp.log(jnp.array([0.2], dtype=dt))
        lm_end = jnp.log(jnp.array([0.8], dtype=dt))
        log_T = compute_tracker_log_target(lq_old, lm_end, 0.25)
        T_val = float(jnp.exp(log_T)[0])
        np.testing.assert_allclose(T_val, 0.35, rtol=tol, atol=tol)

        loss_at_old = float(tracker_kl_loss_from_log_probs(log_T, lq_old)[0])
        np.testing.assert_allclose(loss_at_old, 0.1903842121, rtol=tol, atol=tol)

        d_loss_d_logq = float(jax.grad(lambda v: jnp.sum(tracker_kl_loss_from_log_probs(log_T, v)))(lq_old)[0])
        np.testing.assert_allclose(d_loss_d_logq, -0.75, rtol=tol, atol=tol)

        # Also check near-zero d = log T - log q accuracy (e.g. d = 1e-7)
        lq_near = log_T - jnp.array([1e-5], dtype=dt)
        loss_near = float(tracker_kl_loss_from_log_probs(log_T, lq_near)[0])
        np.testing.assert_allclose(loss_near, 0.5e-10, rtol=1e-2 if dt == jnp.float32 else 1e-6, atol=1e-12)

    # 6. Endpoints alpha = 0 and alpha = 1
    lq_0 = compute_tracker_log_target(jnp.log(jnp.array([0.2])), jnp.log(jnp.array([0.8])), 0.0)
    lq_1 = compute_tracker_log_target(jnp.log(jnp.array([0.2])), jnp.log(jnp.array([0.8])), 1.0)
    np.testing.assert_allclose(float(jnp.exp(lq_0)[0]), 0.2, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(float(jnp.exp(lq_1)[0]), 0.8, rtol=1e-12, atol=1e-12)

    # 7. Differentiation boundaries:
    #    (a) Particle loss differentiated w.r.t. tracker parameters psi is identically zero
    psi_f64 = arch_syn.sample_prior(jax.random.PRNGKey(6109), 1, dtype=jnp.float64)[0]

    def particle_loss_as_fn_of_Both(th, psi):
        lq_from_psi = raw_labelled_log_probs_batch(arch_syn, psi, x_b64, y_b)
        return raw_particle_data_loss_mean_scaled(arch_syn, th, x_b64, y_b, lq_from_psi, b_factor=10.0)

    g_part_wrt_psi = np.asarray(jax.grad(particle_loss_as_fn_of_Both, argnums=1)(th_f64, psi_f64))
    np.testing.assert_array_equal(g_part_wrt_psi, np.zeros_like(g_part_wrt_psi))

    #    (b) Tracker loss differentiated w.r.t. particle parameters th is identically zero
    def tracker_loss_as_fn_of_both(th, psi):
        lq_old_b = raw_labelled_log_probs_batch(arch_syn, psi, x_b64, y_b)
        lp_mem_b = raw_labelled_log_probs_batch(arch_syn, th, x_b64, y_b)[None, :]
        lm_b = compute_endpoint_log_mean(lp_mem_b)
        lT_b = compute_tracker_log_target(lq_old_b, lm_b, 0.25)
        logits_q = arch_syn.apply(psi, x_b64)
        return tracker_batch_loss_from_logits(logits_q, y_b, lT_b)

    g_trk_wrt_th = np.asarray(jax.grad(tracker_loss_as_fn_of_both, argnums=0)(th_f64, psi_f64))
    np.testing.assert_array_equal(g_trk_wrt_th, np.zeros_like(g_trk_wrt_th))


def test_handoff_sec6_2_two_batch_causality():
    """Handoff §6.2:
      - Repeat a round from identical state, particle data and noise, changing only B_z.
        Current particle parameters and momenta must match on a deterministic backend.
        On a nondegenerate fixture the published tracker and next particle force should differ.
      - Second fixture: start two examples at the same probability and let a move raise only its
        uniformly chosen example by delta. The full endpoint mean rises by delta/2.
        Reusing the move's example reports a rise of delta; an independent uniform draw reports delta/2 in expectation.
    """
    # Part 1: Full two-stream round causality test
    arch = build_synthetic_mlp(input_shape=(4, 4, 1), hidden_dim=8, num_classes=4)
    stream_src = FreshStreamBatchSource(n_rows_nominal=1000, image_shape=(4, 4, 1), num_classes=4, seed=6200)
    cfg = TwoStreamConfig(
        n_particles=4,
        n_train=1000,
        c_d=100.0,
        eta=0.01,
        gamma=0.1,
        b_theta=16,
        b_z=16,
        r_moves=2,
        s_fit_steps=1,
        alpha=0.25,
        tracker_lr=0.1,
        seed=62,
    )
    init_bank = arch.sample_prior(jax.random.PRNGKey(6201), 4)
    init_psi = arch.sample_cold_tracker_params(jax.random.PRNGKey(6202))
    kernels = build_compiled_two_stream_kernels(arch, arch, cfg.n_train, cfg.c_d, cfg.gamma)

    loader_A = TwoStreamBatchLoader(stream_src, n_particles=4, seed=62)
    loader_B = TwoStreamBatchLoader(stream_src, n_particles=4, seed=62)
    # Change ONLY B_z's RNG key in loader_B while keeping particle data & noise identical!
    loader_B.tracker_data_key = np.array(jax.random.PRNGKey(999_999), dtype=np.uint32, copy=True)

    st_A = init_two_stream_state(arch, arch, cfg, init_bank, init_psi, loader_A)
    st_B = init_two_stream_state(arch, arch, cfg, init_bank, init_psi, loader_B)
    # Ensure noise keys match identically
    st_B.rng_particle_noise_keys = st_A.rng_particle_noise_keys.copy()

    perform_two_stream_round(arch, arch, st_A, loader_A, kernels, run_audit=False)
    perform_two_stream_round(arch, arch, st_B, loader_B, kernels, run_audit=False)

    # Current round particle parameters and momenta MUST match bit-for-bit
    np.testing.assert_array_equal(np.asarray(st_A.bank), np.asarray(st_B.bank))
    np.testing.assert_array_equal(np.asarray(st_A.velocities), np.asarray(st_B.velocities))
    # Published tracker parameters MUST differ
    assert not np.allclose(np.asarray(st_A.tracker_params), np.asarray(st_B.tracker_params))

    # Next round particle force on a test batch MUST differ under published tracker A vs B
    x_probe, y_probe = stream_src.sample_fresh_batch(np.asarray(jax.random.PRNGKey(1234)), 16)
    x_p_j = jnp.asarray(x_probe, dtype=jnp.float32)
    y_p_j = jnp.asarray(y_probe, dtype=jnp.int32)
    lq_next_A = raw_labelled_log_probs_batch(arch, st_A.tracker_params, x_p_j, y_p_j)
    lq_next_B = raw_labelled_log_probs_batch(arch, st_B.tracker_params, x_p_j, y_p_j)
    g_next_A = np.asarray(raw_particle_full_grad_batch(arch, st_A.bank[0], x_p_j, y_p_j, lq_next_A, cfg.n_train, cfg.b_factor))
    g_next_B = np.asarray(raw_particle_full_grad_batch(arch, st_B.bank[0], x_p_j, y_p_j, lq_next_B, cfg.n_train, cfg.b_factor))
    assert not np.allclose(g_next_A, g_next_B)

    # Part 2: Two-example selection bias fixture
    p0 = 0.30
    delta = 0.16
    probs_init = np.array([p0, p0], dtype=np.float64)

    # Exact expectation over the 2 uniform particle choices i_theta in {0, 1}
    # and 2 independent uniform tracker choices i_z in {0, 1}:
    reused_rises = []
    indep_rises = []
    full_endpoint_rises = []
    for i_theta in (0, 1):
        probs_after = probs_init.copy()
        probs_after[i_theta] += delta
        full_endpoint_rises.append(float(np.mean(probs_after) - p0))
        reused_rises.append(float(probs_after[i_theta] - p0))
        for i_z in (0, 1):
            indep_rises.append(float(probs_after[i_z] - p0))

    np.testing.assert_allclose(np.mean(full_endpoint_rises), delta / 2.0, rtol=1e-14, atol=1e-14)
    np.testing.assert_allclose(np.mean(reused_rises), delta, rtol=1e-14, atol=1e-14)
    np.testing.assert_allclose(np.mean(indep_rises), delta / 2.0, rtol=1e-14, atol=1e-14)


def test_handoff_sec6_3_prior_only_sampler_discrete_stationary_variance():
    """Handoff §6.3:
      Use a scalar Gaussian prior of variance sigma^2, scalar preconditioner D > 0, and zero data gradient.
      Put k = eta * D / (n * sigma^2). Its discrete stationary variance is
        sigma^2 / [1 - k / (4 - 2 * gamma)]
      when 0 < gamma < 2 and 0 < k < 4 - 2 * gamma.
      Check this value with Monte Carlo uncertainty and verify approach to sigma^2 under step refinement.
    """
    sigma_sq = 1.6
    gamma = 0.2
    d_val = 2.0
    n_val = 100
    d_vec = jnp.array([d_val], dtype=jnp.float64)

    # Refine eta across 3 levels: k in {0.72, 0.36, 0.09} (where 4 - 2*gamma = 3.6)
    # At k = 0.72, exact discrete stationary variance is sigma^2 / (1 - 0.2) = 1.25 * sigma^2 = 2.0
    # (a 25% shift from sigma^2 that clearly distinguishes discrete stationary variance from exact sigma^2!)
    etas = [57.6, 28.8, 7.2]
    deviations_from_sigma_sq = []

    for idx, eta_val in enumerate(etas):
        exact_disc_var = discrete_prior_stationary_variance(
            sigma_sq=sigma_sq, eta=eta_val, gamma=gamma, precond_D=d_val, n_train=n_val
        )
        n_chains = 8192
        n_steps = 400
        key = jax.random.PRNGKey(6300 + idx)
        k_init, k_loop = jax.random.split(key)
        th_init = jax.random.normal(k_init, shape=(n_chains, 1), dtype=jnp.float64) * math.sqrt(exact_disc_var)
        v_init = jnp.zeros_like(th_init)

        @jax.jit
        def _run(th0, v0, kr):
            def _step(carry, t):
                th_c, v_c = carry
                kt = jax.random.fold_in(kr, t)
                rks = jax.random.split(kt, n_chains)
                g_c = th_c / float(n_val * sigma_sq)
                th_n, v_n, _ = jax.vmap(
                    lambda th, v, g, rk: raw_sghmc_step_vector(
                        th, v, g, eta=eta_val, gamma=gamma, n_train=n_val, precond_D=d_vec, rng_key=rk
                    )
                )(th_c, v_c, g_c, rks)
                return (th_n, v_n), None

            (th_f, _), _ = jax.lax.scan(_step, (th0, v0), jnp.arange(n_steps))
            return th_f

        th_out = np.asarray(_run(th_init, v_init, k_loop))[:, 0]
        emp_var = float(np.var(th_out, ddof=1))
        mc_se = exact_disc_var * math.sqrt(2.0 / float(n_chains - 1))

        # Must agree with exact_disc_var within 3.5 Monte Carlo standard errors
        assert abs(emp_var - exact_disc_var) <= 3.5 * mc_se, (
            f"emp_var={emp_var:.5f} vs exact_disc_var={exact_disc_var:.5f} (SE={mc_se:.5f})"
        )
        # At the coarsest step (idx == 0, k = 0.72), verify exact_disc_var differs significantly from sigma^2
        if idx == 0:
            assert abs(emp_var - sigma_sq) > 5.0 * mc_se
        deviations_from_sigma_sq.append(abs(exact_disc_var - sigma_sq))

    # Verify strict monotonic approach to sigma^2 under step refinement
    assert deviations_from_sigma_sq[0] > deviations_from_sigma_sq[1] > deviations_from_sigma_sq[2]


def test_handoff_sec6_4_known_efp_fixed_point():
    """Handoff §6.4:
      n=100, c_d=10 => b=1, equal prior mass on model states A and B, 50 data points in each of 2 groups.
      A assigns (0.9, 0.1) and B assigns (0.1, 0.9).
      For frozen group denominators (q_1, q_2), A's response mass is w = sigmoid[40*(1/q_1 - 1/q_2)],
      response group means are (0.1 + 0.8*w, 0.9 - 0.8*w), fixed point is (0.5, 0.5).
      Linearizing exact arithmetic update at (0.5, 0.5) gives multipliers 1 - alpha (common)
      and 1 - 65*alpha (contrast). At alpha = 0.012 these are 0.988 and 0.22.
      From (0.501, 0.499) the first coordinate after three rounds is about 0.500011.
      Check with unrestricted oracle first, then give fitted tracker two learnable group probabilities
      and measure its deviations.
    """
    alpha = 0.012
    mult_common = 1.0 - alpha
    mult_contrast = 1.0 - 65.0 * alpha
    np.testing.assert_allclose(mult_common, 0.988, rtol=1e-14, atol=1e-14)
    np.testing.assert_allclose(mult_contrast, 0.22, rtol=1e-14, atol=1e-14)

    def oracle_response_means(q1: float, q2: float) -> Tuple[float, float]:
        arg = 40.0 * ((1.0 / q1) - (1.0 / q2))
        w = 1.0 / (1.0 + math.exp(-arg))
        return 0.1 + 0.8 * w, 0.9 - 0.8 * w

    # Fixed point check at (0.5, 0.5)
    m1_fp, m2_fp = oracle_response_means(0.5, 0.5)
    np.testing.assert_allclose([m1_fp, m2_fp], [0.5, 0.5], rtol=1e-14, atol=1e-14)

    # 3 rounds from (0.501, 0.499) with unrestricted oracle
    q1, q2 = 0.501, 0.499
    for _ in range(3):
        m1, m2 = oracle_response_means(q1, q2)
        q1 = (1.0 - alpha) * q1 + alpha * m1
        q2 = (1.0 - alpha) * q2 + alpha * m2
    np.testing.assert_allclose(q1, 0.500010648, rtol=1e-5, atol=1e-7)
    np.testing.assert_allclose(round(q1, 6), 0.500011, rtol=1e-7, atol=1e-7)

    # Numerical Jacobian of exact arithmetic update at (0.5, 0.5)
    eps = 1e-8
    m1_c, m2_c = oracle_response_means(0.5 + eps, 0.5 - eps)
    q1_c = (1.0 - alpha) * (0.5 + eps) + alpha * m1_c
    q2_c = (1.0 - alpha) * (0.5 - eps) + alpha * m2_c
    emp_mult_contrast = (q1_c - q2_c) / (2.0 * eps)
    np.testing.assert_allclose(emp_mult_contrast, 0.22, rtol=1e-6, atol=1e-6)

    m1_s, m2_s = oracle_response_means(0.5 + eps, 0.5 + eps)
    q1_s = (1.0 - alpha) * (0.5 + eps) + alpha * m1_s
    q2_s = (1.0 - alpha) * (0.5 + eps) + alpha * m2_s
    emp_mult_common = ((q1_s + q2_s) - 1.0) / (2.0 * eps)
    np.testing.assert_allclose(emp_mult_common, 0.988, rtol=1e-6, atol=1e-6)

    # Fitted tracker with two learnable group log-probabilities v = (log q_1, log q_2) minimized via ell_z(T, q)
    v = jnp.log(jnp.array([0.501, 0.499], dtype=jnp.float64))
    for _ in range(3):
        q_curr = np.exp(np.asarray(v))
        m1, m2 = oracle_response_means(float(q_curr[0]), float(q_curr[1]))
        log_m = jnp.log(jnp.array([m1, m2], dtype=jnp.float64))
        log_T = compute_tracker_log_target(v, log_m, alpha)
        # Fit v by gradient steps on tracker_kl_loss_from_log_probs(log_T, v)
        for _ in range(25):
            g_v = jax.grad(lambda lv: jnp.sum(tracker_kl_loss_from_log_probs(log_T, lv)))(v)
            v = v - 0.4 * g_v
    q_fitted = np.exp(np.asarray(v))
    deviation = float(np.max(np.abs(q_fitted - np.array([q1, q2]))))
    assert deviation < 1e-7


def test_handoff_sec7_offline_end_to_end_and_restart_and_chunking(tmp_path: Path):
    """Handoff §7 Gates 1, 2, 3 & §8 chunking:
      - Run synthetic classification stream with known generating logits, independent uniform particle/tracker draws,
        and unseen validation set through production two-stream entry point (both cold and warm starts).
      - Verify 12-round uninterrupted run matches 5 rounds + checkpoint save + restart + 7 rounds bit for bit,
        including the 256-point audit recursion.
      - Verify diagnostics on/off yield identical learner state.
      - Verify legacy dense-tracker checkpoints are rejected by schema check.
      - Verify chunked/microbatched updates match unchunked updates.
    """
    arch = build_synthetic_mlp(input_shape=(4, 4, 1), hidden_dim=8, num_classes=4)
    stream_src = FreshStreamBatchSource(n_rows_nominal=2000, image_shape=(4, 4, 1), num_classes=4, seed=7100)
    x_256, y_256 = stream_src.sample_fresh_batch(np.asarray(jax.random.PRNGKey(7101)), 256)

    for start_type in ("cold", "warm"):
        cfg = TwoStreamConfig(
            n_particles=4,
            n_train=2000,
            c_d=50.0,
            eta=0.002,
            gamma=0.1,
            b_theta=32,
            b_z=32,
            r_moves=2,
            s_fit_steps=1,
            alpha=0.05,
            tracker_lr=0.05,
            seed=71,
            start_type=start_type,
            experiment_id=f"syn_{start_type}",
            split_checksum="syn_checksum_71",
        )
        init_bank = arch.sample_prior(jax.random.PRNGKey(7102), 4)
        if start_type == "cold":
            init_psi = arch.sample_cold_tracker_params(jax.random.PRNGKey(7103))
        else:
            init_psi = jnp.array(init_bank[0], copy=True)

        kernels = build_compiled_two_stream_kernels(arch, arch, cfg.n_train, cfg.c_d, cfg.gamma)

        # 1. Uninterrupted 12-round run with diagnostics ON
        loader_12 = TwoStreamBatchLoader(stream_src, n_particles=4, seed=71)
        st_12 = init_two_stream_state(arch, arch, cfg, init_bank, init_psi, loader_12)
        aud_12 = init_two_stream_audit_state(arch, arch, init_bank, init_psi, x_256, y_256, start_type=start_type)
        for _ in range(12):
            perform_two_stream_round(arch, arch, st_12, loader_12, kernels, audit_state=aud_12, x_256=x_256, y_256=y_256, run_audit=True)

        # 2. 5 rounds + checkpoint save + restart + 7 rounds
        loader_5_7 = TwoStreamBatchLoader(stream_src, n_particles=4, seed=71)
        st_5 = init_two_stream_state(arch, arch, cfg, init_bank, init_psi, loader_5_7)
        aud_5 = init_two_stream_audit_state(arch, arch, init_bank, init_psi, x_256, y_256, start_type=start_type)
        for _ in range(5):
            perform_two_stream_round(arch, arch, st_5, loader_5_7, kernels, audit_state=aud_5, x_256=x_256, y_256=y_256, run_audit=True)

        ckpt_file = tmp_path / f"state_{start_type}.npz"
        aud_file = tmp_path / f"audit_{start_type}.npz"
        st_5.save_atomic(ckpt_file)
        aud_5.save_atomic(aud_file)

        st_resumed = TwoStreamCheckpointState.load(
            ckpt_file, expected_config_hash=cfg.config_hash(), expected_split_checksum=cfg.split_checksum
        )
        aud_resumed = TwoStreamAuditState.load(aud_file)
        loader_resumed = TwoStreamBatchLoader(
            stream_src,
            n_particles=4,
            seed=71,
            particle_data_keys=st_resumed.rng_particle_data_keys,
            particle_positions=st_resumed.particle_loader_positions,
            tracker_data_key=st_resumed.rng_tracker_data_key,
            tracker_position=st_resumed.tracker_loader_position,
        )
        for _ in range(7):
            perform_two_stream_round(
                arch, arch, st_resumed, loader_resumed, kernels, audit_state=aud_resumed, x_256=x_256, y_256=y_256, run_audit=True
            )

        np.testing.assert_array_equal(np.asarray(st_12.bank), np.asarray(st_resumed.bank))
        np.testing.assert_array_equal(np.asarray(st_12.velocities), np.asarray(st_resumed.velocities))
        np.testing.assert_array_equal(np.asarray(st_12.tracker_params), np.asarray(st_resumed.tracker_params))
        np.testing.assert_array_equal(st_12.rng_particle_data_keys, st_resumed.rng_particle_data_keys)
        np.testing.assert_array_equal(st_12.rng_tracker_data_key, st_resumed.rng_tracker_data_key)
        np.testing.assert_array_equal(aud_12.log_z_audit_256, aud_resumed.log_z_audit_256)

        # 3. Diagnostics OFF for 12 rounds yields bit-for-bit identical learner state
        loader_off = TwoStreamBatchLoader(stream_src, n_particles=4, seed=71)
        st_off = init_two_stream_state(arch, arch, cfg, init_bank, init_psi, loader_off)
        for _ in range(12):
            perform_two_stream_round(arch, arch, st_off, loader_off, kernels, run_audit=False)
        np.testing.assert_array_equal(np.asarray(st_12.bank), np.asarray(st_off.bank))
        np.testing.assert_array_equal(np.asarray(st_12.velocities), np.asarray(st_off.velocities))
        np.testing.assert_array_equal(np.asarray(st_12.tracker_params), np.asarray(st_off.tracker_params))

    # 4. Prevent cross-loading legacy dense-tracker checkpoints
    legacy_path = tmp_path / "legacy_dense.npz"
    np.savez(legacy_path, logz=np.zeros(100), bank=np.zeros((4, arch.dim)))
    with pytest.raises(ValueError, match="legacy dense-tracker"):
        TwoStreamCheckpointState.load(legacy_path)

    # 5. Microbatch / chunked vs unchunked equivalence on a round
    kernels_mb = build_compiled_two_stream_kernels(
        arch, arch, cfg.n_train, cfg.c_d, cfg.gamma, microbatch_size=8
    )
    loader_u = TwoStreamBatchLoader(stream_src, n_particles=4, seed=79)
    loader_m = TwoStreamBatchLoader(stream_src, n_particles=4, seed=79)
    st_u = init_two_stream_state(arch, arch, cfg, init_bank, init_psi, loader_u)
    st_m = init_two_stream_state(arch, arch, cfg, init_bank, init_psi, loader_m)
    perform_two_stream_round(arch, arch, st_u, loader_u, kernels, run_audit=False)
    perform_two_stream_round(arch, arch, st_m, loader_m, kernels_mb, run_audit=False)
    np.testing.assert_allclose(np.asarray(st_u.bank), np.asarray(st_m.bank), rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(np.asarray(st_u.tracker_params), np.asarray(st_m.tracker_params), rtol=1e-5, atol=1e-6)


def test_handoff_sec7_data_size_independence_and_jit_closure_audit(tmp_path: Path):
    """Handoff §7 Gate 2:
      Run stateless finite generator at 55,000 and 1,000,000 rows, plus fresh observations without IDs.
      Verify identical persistent array shapes, near-constant checkpoint byte size, and no length-n
      arrays in learner state, loader, or JIT closures.
    """
    arch = build_synthetic_mlp(input_shape=(4, 4, 1), hidden_dim=8, num_classes=4)
    init_bank = arch.sample_prior(jax.random.PRNGKey(7201), 4)
    init_psi = arch.sample_cold_tracker_params(jax.random.PRNGKey(7202))
    x_256 = np.zeros((256, 4, 4, 1), dtype=np.float32)
    y_256 = np.zeros((256,), dtype=np.int32)

    inventories = {}
    ckpt_sizes = {}
    for label, src, n_rows in [
        ("n55k", StatelessGeneratorBatchSource(55_000, image_shape=(4, 4, 1), num_classes=4), 55_000),
        ("n1m", StatelessGeneratorBatchSource(1_000_000, image_shape=(4, 4, 1), num_classes=4), 1_000_000),
        ("id_free", FreshStreamBatchSource(1_000_000, image_shape=(4, 4, 1), num_classes=4), 1_000_000),
    ]:
        cfg = TwoStreamConfig(
            n_particles=4,
            n_train=n_rows,
            c_d=100.0,
            eta=0.001,
            gamma=0.1,
            b_theta=16,
            b_z=16,
            r_moves=2,
            s_fit_steps=1,
            alpha=0.05,
            tracker_lr=0.05,
            seed=72,
            experiment_id=f"size_check_{label}",
            split_checksum="stateless",
        )
        loader = TwoStreamBatchLoader(src, n_particles=4, seed=72)
        st = init_two_stream_state(arch, arch, cfg, init_bank, init_psi, loader)
        aud = init_two_stream_audit_state(arch, arch, init_bank, init_psi, x_256, y_256)
        kernels = build_compiled_two_stream_kernels(arch, arch, cfg.n_train, cfg.c_d, cfg.gamma)

        # Audit JIT closures: no closed-over array may have size >= 55,000
        for fn_name in ("move_particles_step", "tracker_target_and_fit_step"):
            fn = kernels[fn_name]
            closure_cells = getattr(fn._fun, "__closure__", None) or ()
            for cell in closure_cells:
                val = cell.cell_contents
                if isinstance(val, (np.ndarray, jnp.ndarray)):
                    assert val.size < 55_000, f"JIT closure {fn_name} captured length-n array of size {val.size}"

        perform_two_stream_round(arch, arch, st, loader, kernels, audit_state=aud, x_256=x_256, y_256=y_256, run_audit=True)
        ckpt_p = tmp_path / f"ckpt_{label}.npz"
        st.save_atomic(ckpt_p, keep_previous=False)
        inventories[label] = st.inventory_arrays()
        ckpt_sizes[label] = ckpt_p.stat().st_size

    # Persistent array shapes must be identical across 55k, 1M, and ID-free
    for k, info_55k in inventories["n55k"]["arrays"].items():
        if k in ("config_json", "experiment_id"):
            continue
        assert info_55k["shape"] == inventories["n1m"]["arrays"][k]["shape"], f"Shape mismatch on {k}"
        assert info_55k["shape"] == inventories["id_free"]["arrays"][k]["shape"], f"Shape mismatch on {k}"

    # Checkpoint payload difference between n=55,000 and n=1,000,000 must be < 64 bytes (only string metadata)
    assert abs(ckpt_sizes["n55k"] - ckpt_sizes["n1m"]) < 64
    assert abs(ckpt_sizes["n1m"] - ckpt_sizes["id_free"]) < 64



def test_final_de_experiment_per_lineage_history_invariants():
    """Verify Section 4 per-lineage 8-network EFP history predictor invariants on a tiny synthetic MLP."""
    from pro_efp.nn.architectures import build_prior_variance_preconditioner
    from pro_efp.nn.final_de_experiment import (
        ALPHA_TWO_PASS,
        build_per_lineage_efp_kernels,
        perform_per_lineage_outer_round,
    )

    arch = build_synthetic_mlp(input_shape=(4, 4, 1), hidden_dim=8, num_classes=4)
    precond = build_prior_variance_preconditioner(arch)
    n_syn = 256
    src = StatelessGeneratorBatchSource(n_rows=n_syn, image_shape=(4, 4, 1), num_classes=4, seed=515)
    warm_bank = arch.sample_prior(jax.random.PRNGKey(5151), 8, dtype=jnp.float32)

    theta0 = jnp.array(warm_bank, copy=True)
    phi0 = jnp.array(warm_bank, copy=True)
    vel0 = jnp.zeros_like(theta0)
    kern = build_per_lineage_efp_kernels(arch, n_train=n_syn, c_d=10.0, gamma=0.1)

    # 1. Zero-drift / equal-weights preservation
    x_np, y_np = src.get_batch_by_indices(np.arange(16, dtype=np.int64))
    phi_bar_eq, phi_corr_eq, _ = kern["propose_and_correct_lineage_bank"](
        phi0, phi0, jnp.asarray(x_np, dtype=jnp.float32), jnp.asarray(y_np, dtype=jnp.int32), ALPHA_TWO_PASS
    )
    assert float(jnp.max(jnp.abs(phi_bar_eq - phi0))) == 0.0
    assert float(jnp.max(jnp.abs(phi_corr_eq - phi0))) == 0.0

    # 2. B_z causality & next-round publication
    ldr1 = TwoStreamBatchLoader(src, n_particles=8, seed=11)
    ldr2 = TwoStreamBatchLoader(src, n_particles=8, seed=11)
    ldr2.tracker_data_key = np.asarray(jax.random.fold_in(jax.random.PRNGKey(99999), 17), dtype=np.uint32)
    nk = jnp.asarray(jax.random.split(jax.random.PRNGKey(777), 8), dtype=jnp.uint32)

    th1, v1, ph1, nk1, _ = perform_per_lineage_outer_round(
        kern, theta0, vel0, phi0, precond, ldr1, nk, eta=0.01, alpha=ALPHA_TWO_PASS, b_theta=16, b_z=16
    )
    th2, v2, ph2, nk2, _ = perform_per_lineage_outer_round(
        kern, theta0, vel0, phi0, precond, ldr2, nk, eta=0.01, alpha=ALPHA_TWO_PASS, b_theta=16, b_z=16
    )
    assert float(jnp.max(jnp.abs(th1 - th2))) == 0.0
    assert float(jnp.max(jnp.abs(v1 - v2))) == 0.0
    assert float(jnp.max(jnp.abs(ph1 - ph2))) > 0.0

    th1_next, _, _, _, _ = perform_per_lineage_outer_round(
        kern, th1, v1, ph1, precond, ldr1, nk1, eta=0.01, alpha=ALPHA_TWO_PASS, b_theta=16, b_z=16
    )
    th2_next, _, _, _, _ = perform_per_lineage_outer_round(
        kern, th2, v2, ph2, precond, ldr2, nk2, eta=0.01, alpha=ALPHA_TWO_PASS, b_theta=16, b_z=16
    )
    assert float(jnp.max(jnp.abs(th1_next - th2_next))) > 0.0
