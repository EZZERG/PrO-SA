"""Unit tests for the Neural-Network PrO-EFP v7 follow-up interventions (v7 §8)."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from pro_efp.nn.architectures import (
    build_fmnist_bottleneck_cnn,
    build_head_noise_mask,
    build_prior_variance_preconditioner,
    build_synthetic_mlp,
    build_tier0_fmnist_cnn,
)
from pro_efp.nn.core import (
    apply_birth_death_cloning,
    brier_particle_data_loss_from_logits,
    compute_force_retention_ratio,
    compute_stein_repulsion_loss,
    compute_v7_responsibility_weights,
    v7_sghmc_step_vector,
)
from pro_efp.nn.data import (
    StatelessGeneratorBatchSource,
    TwoStreamBatchLoader,
    load_fmnist_heterogeneous_splits,
)
from pro_efp.nn.followup_v7 import (
    V7Config,
    V7Trainer,
    assert_zero_on_n_arrays_in_state,
)


def test_zero_on_n_memory_allocation_across_55k_and_1m():
    """Verify none of the v7 interventions allocate any O(n) arrays:
    serialized trainer state byte size is identical for n = 55,000 and n = 1,000,000 (v7 §8.1).
    """
    arch = build_synthetic_mlp(input_shape=(4, 4, 1), hidden_dim=8, num_classes=4)
    key = jax.random.PRNGKey(42)
    init_bank = np.asarray(arch.sample_prior(key, n_particles=8), dtype=np.float32)

    for force_mode, noise_mode, bd_enabled, score_mode in [
        ("standard", "full_sghmc", False, "log"),
        ("geodesic", "head_only_sghmc", False, "log"),
        ("deficit_recruiting", "zero_noise_stein", True, "log"),
        ("standard", "zero_noise_map", False, "brier"),
    ]:
        bytes_by_n = {}
        for n_rows in (55_000, 1_000_000):
            src = StatelessGeneratorBatchSource(
                n_rows=n_rows, image_shape=(4, 4, 1), num_classes=4, seed=1729
            )
            loader = TwoStreamBatchLoader(src, n_particles=8, seed=11)
            cfg = V7Config(
                n_train=n_rows,
                n_particles=8,
                b_theta=32,
                b_z=32,
                eta=1e-4,
                loo_shadow_denominator=True,
                force_mode=force_mode,
                birth_death_enabled=bd_enabled,
                birth_death_interval_rounds=1,
                noise_mode=noise_mode,
                score_mode=score_mode,
            )
            trainer = V7Trainer(arch=arch, config=cfg, loader=loader, init_bank=init_bank)
            trainer.step_round()
            st = trainer.get_state()
            assert_zero_on_n_arrays_in_state(st, n_rows)
            bytes_by_n[n_rows] = len(st.to_npz_bytes())

        assert bytes_by_n[55_000] == bytes_by_n[1_000_000], (
            f"State byte size differed between n=55k ({bytes_by_n[55_000]}) "
            f"and n=1M ({bytes_by_n[1_000_000]}) for ({force_mode}, {noise_mode}, {bd_enabled}, {score_mode})"
        )


def test_loo_shadow_denominator_strict_upper_bound_n8():
    """Verify under loo_shadow_denominator=True that max W_{j,i} <= N = 8 identically
    even under extreme outlier log-probabilities (v7 §4.1, §8.2).
    """
    n_particles = 8
    batch_size = 64
    # Extreme case: live particle has log_p = 0.0 (p=1.0), all shadow particles have log_p = -120.0 (p ~ 0)
    log_p_j = jnp.zeros((batch_size,), dtype=jnp.float32)
    log_p_shadow = jnp.full((n_particles, batch_size), -120.0, dtype=jnp.float32)

    for force_mode in ("standard", "geodesic", "deficit_recruiting"):
        for j_idx in range(n_particles):
            w = compute_v7_responsibility_weights(
                log_p_j=log_p_j,
                log_p_shadow=log_p_shadow,
                particle_idx=j_idx,
                force_mode=force_mode,
                loo_shadow_denominator=True,
                kappa=0.5,
            )
            w_np = np.asarray(w, dtype=np.float64)
            assert np.all(np.isfinite(w_np))
            assert np.max(w_np) <= float(n_particles), (
                f"W_ji exceeded N={n_particles} for force_mode={force_mode}: max={np.max(w_np)}"
            )
            if force_mode in ("standard", "geodesic"):
                assert np.allclose(w_np, float(n_particles), rtol=1e-5)


def test_deficit_recruiting_conservation_and_partial_coverage_corners():
    """Verify under force_mode='deficit_recruiting' that:
      1. (1/N) sum_{j=1}^N W_{j,i}^{def} == 1.0 when q_i = (1/N) sum_j p_{j,i},
      2. Non-covering particles receive strictly positive weight 1 - k/N > 0 at every
         partial-coverage corner 1 <= k < N (v7 §3.1, §8.3).
    """
    n_particles = 8
    rng = np.random.default_rng(123)
    p_random = rng.uniform(0.01, 0.99, size=(n_particles, 128)).astype(np.float32)
    log_p_random = jnp.log(jnp.asarray(p_random))
    log_q = jnp.log(jnp.mean(jnp.asarray(p_random), axis=0))

    w_all = []
    for j in range(n_particles):
        w_j = compute_v7_responsibility_weights(
            log_p_j=log_p_random[j],
            log_p_shadow=log_p_random,
            particle_idx=j,
            log_q_batch=log_q,
            force_mode="deficit_recruiting",
            loo_shadow_denominator=False,
        )
        w_all.append(np.asarray(w_j, dtype=np.float64))
    w_matrix = np.stack(w_all, axis=0)
    mean_w = np.mean(w_matrix, axis=0)
    assert np.allclose(mean_w, 1.0, atol=1e-6), f"Expected mean W_def == 1.0, got max diff {np.max(np.abs(mean_w - 1.0))}"

    # Check every partial-coverage corner 1 <= k < N where k particles have p=1 and N-k have p -> 0
    for k in range(1, n_particles):
        p_corner = np.zeros((n_particles, 1), dtype=np.float32)
        p_corner[:k, 0] = 1.0
        p_corner[k:, 0] = 1e-20
        log_p_corner = jnp.log(jnp.asarray(p_corner))

        w_corner = [
            float(
                compute_v7_responsibility_weights(
                    log_p_j=log_p_corner[j],
                    log_p_shadow=log_p_corner,
                    particle_idx=j,
                    force_mode="deficit_recruiting",
                    loo_shadow_denominator=True,
                )[0]
            )
            for j in range(n_particles)
        ]
        expected_uncovered = 1.0 - (float(k) / float(n_particles))
        for j in range(k, n_particles):
            assert np.isclose(w_corner[j], expected_uncovered, atol=1e-6), (
                f"At k={k}, non-covering particle {j} got {w_corner[j]}, expected {expected_uncovered}"
            )
            assert w_corner[j] > 0.0
        assert np.isclose(np.mean(w_corner), 1.0, atol=1e-6)


def test_noise_modes_and_stein_repulsion():
    """Verify head_only_sghmc masks conv noise to zero while preserving head noise,
    and zero_noise_stein produces finite repulsive gradients pushing particles apart (v7 §4.2).
    """
    arch = build_tier0_fmnist_cnn()
    mask = build_head_noise_mask(arch)
    precond = build_prior_variance_preconditioner(arch)
    theta = jnp.zeros((arch.dim,), dtype=jnp.float32)
    v = jnp.zeros((arch.dim,), dtype=jnp.float32)
    g = jnp.zeros((arch.dim,), dtype=jnp.float32)

    th_head, v_head, _ = v7_sghmc_step_vector(
        theta=theta,
        v=v,
        g=g,
        eta=1e-4,
        gamma=0.05,
        n_train=55_000,
        precond_D=precond,
        noise_mode="head_only_sghmc",
        head_noise_mask=mask,
        rng_key=jax.random.PRNGKey(7),
    )
    norms = arch.layer_norms(th_head)
    assert norms["conv1.w"] == 0.0 and norms["conv1.b"] == 0.0
    assert norms["conv2.w"] == 0.0 and norms["conv2.b"] == 0.0
    assert norms["fc1.w"] > 0.0 and norms["fc2.w"] > 0.0

    # Test Stein repulsion gradient direction in logit space
    logits_sh = jnp.zeros((4, 8, 10), dtype=jnp.float32)
    logits_j = jnp.zeros((8, 10), dtype=jnp.float32).at[:, 0].set(0.5)
    grad_logits = jax.grad(compute_stein_repulsion_loss)(logits_j, logits_sh, 0, 55_000, 1.0)
    assert jnp.all(jnp.isfinite(grad_logits))
    # Taking a small negative gradient step should increase Hellinger distance from shadow slot 1
    logits_j_step = logits_j - 100.0 * grad_logits
    p0 = jax.nn.softmax(logits_sh[1], axis=-1)
    pj_before = jax.nn.softmax(logits_j, axis=-1)
    pj_after = jax.nn.softmax(logits_j_step, axis=-1)
    d_before = float(jnp.sum((jnp.sqrt(pj_before) - jnp.sqrt(p0)) ** 2))
    d_after = float(jnp.sum((jnp.sqrt(pj_after) - jnp.sqrt(p0)) ** 2))
    assert d_after > d_before


def test_wfr_birth_death_cloning_and_brier_loss():
    """Verify WFR birth-death clones the lowest-energy donor into high-energy straggler slots,
    and Brier first-variation loss produces finite bounded gradients (v7 §3.2, §7.1).
    """
    arch = build_fmnist_bottleneck_cnn()
    assert arch.dim == 3_570
    precond = build_prior_variance_preconditioner(arch)
    bank = jnp.arange(8 * arch.dim, dtype=jnp.float32).reshape(8, arch.dim) * 1e-4
    v_bank = jnp.zeros_like(bank)
    # Particle 2 is lowest energy (-10.5), particle 7 is a straggler (-5.0)
    energy_ema = jnp.array([-10.0, -10.1, -10.5, -9.9, -10.0, -10.2, -9.8, -5.0], dtype=jnp.float32)

    bank_next, v_next, ema_next, cloned_mask, donor_idx = apply_birth_death_cloning(
        bank=bank,
        v_bank=v_bank,
        energy_ema=energy_ema,
        eta=1e-4,
        gamma=0.05,
        n_train=55_000,
        precond_D=precond,
        rng_key=jax.random.PRNGKey(99),
        tau_bd=0.5,
    )
    assert int(donor_idx) == 2
    assert bool(cloned_mask[7]) is True
    assert np.allclose(np.asarray(bank_next[7]), np.asarray(bank[2]))
    assert float(jnp.linalg.norm(v_next[7])) > 0.0
    assert float(ema_next[7]) == pytest.approx(float(energy_ema[2]))

    # Test Brier loss and gradient
    logits_j = jnp.zeros((16, 10), dtype=jnp.float32)
    probs_sh = jnp.full((8, 16, 10), 0.1, dtype=jnp.float32)
    labels = jnp.zeros((16,), dtype=jnp.int32)
    (l_val, eff_w), g_logits = jax.value_and_grad(
        lambda lg: brier_particle_data_loss_from_logits(lg, labels, 10.0, probs_sh, 0, loo_shadow_denominator=True),
        has_aux=True,
    )(logits_j)
    assert jnp.isfinite(l_val)
    assert jnp.all(jnp.isfinite(g_logits))
    # True class is 0, so negative gradient -g_logits[:, 0] should be positive (pushing class 0 logit up)
    assert jnp.all(-g_logits[:, 0] > 0.0)


def test_fmnist_heterogeneous_splits_domains():
    """Verify 4-domain heterogeneous FashionMNIST split construction (v7 §6.1)."""
    splits = load_fmnist_heterogeneous_splits(use_mmap=False)
    assert splits.n_train == 55_000
    assert splits.val_domains is not None and splits.val_domains.shape == (5_000,)
    unique_doms, counts = np.unique(splits.val_domains, return_counts=True)
    assert list(unique_doms) == [0, 1, 2, 3]
    assert np.all(counts == 1250)
