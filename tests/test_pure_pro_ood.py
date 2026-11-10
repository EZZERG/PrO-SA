"""Unit tests for the Pure PrO-EFP (`force_mode = "standard"`) & OOD Evaluation Suite."""

from __future__ import annotations

import pro_efp.config  # noqa: F401
import jax
import jax.numpy as jnp
import numpy as np

from pro_efp.nn.architectures import build_synthetic_mlp, build_tier1_resnet20_frn
from pro_efp.nn.core import compute_v7_responsibility_weights
from pro_efp.nn.data import StatelessGeneratorBatchSource, TwoStreamBatchLoader
from pro_efp.nn.followup_v7 import V7Config, V7Trainer, assert_zero_on_n_arrays_in_state
from pro_efp.nn.pure_pro_ood import (
    compute_fpr_at_tpr95_ood_positive,
    evaluate_semantic_ood_pair,
)


def test_pure_pro_standard_vs_ramp_exact_recovery_after_warmup():
    """Verify that `force_mode='standard'` with `kappa_ramp_passes=6` linearly anneals kappa_t
    from 1 -> 0 over the first 6 passes and runs at exact Pure PrO (`kappa_t == 0.0`,
    bit-for-bit identical to `force_mode='standard'` without ramp) for all passes >= 7.
    """
    cfg = V7Config(
        n_train=55_000,
        n_particles=8,
        b_theta=512,
        r_moves=2,
        force_mode="standard",
        loo_shadow_denominator=True,
        kappa_ramp_passes=6,
    )
    arch = build_synthetic_mlp(input_shape=(4, 4, 1), hidden_dim=8, num_classes=4)
    src = StatelessGeneratorBatchSource(n_rows=55_000, image_shape=(4, 4, 1), num_classes=4, seed=11)
    loader = TwoStreamBatchLoader(src, n_particles=8, seed=11)
    init_bank = arch.sample_prior(jax.random.PRNGKey(11), n_particles=8)
    trainer = V7Trainer(arch=arch, config=cfg, loader=loader, init_bank=init_bank)

    rpp = cfg.rounds_per_pass
    assert np.isclose(trainer.get_kappa_at_step(0), 1.0)
    assert 0.0 < trainer.get_kappa_at_step(3 * rpp) < 1.0
    # From Pass 7 onward (step >= 6 * rpp), kappa_t is identically 0.0
    for step_after in (6 * rpp, 7 * rpp, 12 * rpp, 23 * rpp):
        assert trainer.get_kappa_at_step(step_after) == 0.0

    # Verify bit-for-bit identity of W_{j,i}^{LOO} between geodesic(kappa=0.0) and standard
    rng = jax.random.PRNGKey(42)
    log_p_sh = jax.random.uniform(rng, shape=(8, 64), minval=-30.0, maxval=-0.01, dtype=jnp.float32)
    for j in range(8):
        w_std = compute_v7_responsibility_weights(
            log_p_j=log_p_sh[j],
            log_p_shadow=log_p_sh,
            particle_idx=j,
            force_mode="standard",
            loo_shadow_denominator=True,
        )
        w_ramp_done = compute_v7_responsibility_weights(
            log_p_j=log_p_sh[j],
            log_p_shadow=log_p_sh,
            particle_idx=j,
            force_mode="geodesic",
            loo_shadow_denominator=True,
            kappa=0.0,
        )
        np.testing.assert_allclose(np.asarray(w_std), np.asarray(w_ramp_done), rtol=1e-6, atol=1e-6)
        assert float(jnp.max(w_std)) <= 8.0 + 1e-5


def test_semantic_ood_metrics_auroc_fpr95_and_mi():
    """Verify OOD detection AUROC, FPR@95, confidence, entropy, and mutual information on synthetic ID vs OOD."""
    # ID: 8 particles agree with high confidence on class 0
    n_particles, n_ex, k_cls = 8, 200, 10
    id_p_mem = np.full((n_particles, n_ex, k_cls), 0.01 / 9.0, dtype=np.float64)
    id_p_mem[:, :, 0] = 0.99
    id_p_mix = np.mean(id_p_mem, axis=0)

    # OOD: 8 particles disagree (each particle puts 0.82 on its own class j and 0.02 on others)
    ood_p_mem = np.full((n_particles, n_ex, k_cls), 0.02, dtype=np.float64)
    for j in range(n_particles):
        ood_p_mem[j, :, j] = 0.82
    ood_p_mix = np.mean(ood_p_mem, axis=0)

    res = evaluate_semantic_ood_pair(id_p_mix, id_p_mem, ood_p_mix, ood_p_mem)
    assert res["id_mean_confidence"] > 0.98
    assert res["ood_mean_confidence"] < 0.20
    assert res["ood_mean_entropy"] > res["id_mean_entropy"]
    assert res["ood_mean_mi"] > res["id_mean_mi"] + 0.5
    assert np.isclose(res["auroc_entropy"], 1.0)
    assert np.isclose(res["auroc_mi"], 1.0)
    assert np.isclose(res["fpr95_entropy"], 0.0)
    assert np.isclose(res["fpr95_mi"], 0.0)

    # Partial overlap check for compute_fpr_at_tpr95_ood_positive
    id_scores = np.linspace(0.0, 1.0, 1000)
    ood_scores = np.linspace(0.8, 1.8, 1000)  # 5th percentile of OOD is ~0.85 -> ~15% of ID >= 0.85
    fpr95 = compute_fpr_at_tpr95_ood_positive(id_scores, ood_scores)
    assert 0.13 <= fpr95 <= 0.17


def test_cifar10_shared_augmentation_lax_map_trainer_step():
    """Verify that `V7Trainer` with `augment_cifar=True` on `resnet20_frn` (`dim=273,066`)
    executes cleanly via `jax.lax.map`, respects W_{j,i}^{LOO} <= N, and stores zero O(n) arrays.
    """
    arch = build_tier1_resnet20_frn()
    rng = np.random.default_rng(17)
    dummy_x = rng.standard_normal((128, 32, 32, 3)).astype(np.float32)
    dummy_y = rng.integers(0, 10, size=(128,), dtype=np.int32)

    from pro_efp.nn.data import HostArrayBatchSource

    src = HostArrayBatchSource(images=dummy_x, labels=dummy_y)
    loader = TwoStreamBatchLoader(src, n_particles=8, seed=11)
    cfg = V7Config(
        n_train=45_000,
        n_particles=8,
        c_d=11_469.0,
        b_theta=16,
        b_z=16,
        r_moves=1,
        eta=0.0003,
        gamma=0.1,
        seed=11,
        loo_shadow_denominator=True,
        force_mode="standard",
        birth_death_enabled=True,
        noise_mode="zero_noise_stein",
        augment_cifar=True,
    )
    init_bank = arch.sample_prior(jax.random.PRNGKey(11), n_particles=8)
    trainer = V7Trainer(arch=arch, config=cfg, loader=loader, init_bank=init_bank)
    stat = trainer.step_round()
    assert stat["w_max"] <= 8.0 + 1e-4
    assert np.isfinite(stat["dg_norm_mean"])
    st = trainer.get_state()
    assert_zero_on_n_arrays_in_state(st, cfg.n_train)
