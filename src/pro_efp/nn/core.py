"""Core mathematical operations, control-variate SGHMC kernel, and block tracking for NN PrO-EFP (§2–6)."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, List, Optional, Tuple

import jax
import jax.numpy as jnp
import numpy as np

from pro_efp.nn.architectures import ArchitectureSpec
from pro_efp.nn.data import NNDataset, augment_cifar_batch


def features_from_logits(logits: jnp.ndarray, labels: jnp.ndarray, eps: float, num_classes: int = 10) -> jnp.ndarray:
    """Compute per-example likelihood feature phi_i(theta) = (1 - eps) * softmax_y(logits) + eps / K (§2.1, §4.7)."""
    bsz = logits.shape[0]
    logp = jax.nn.log_softmax(logits, axis=-1)[jnp.arange(bsz), labels]
    p_raw = jnp.exp(logp)
    if eps == 0.0:
        return p_raw
    dtype = p_raw.dtype
    eps_f = jnp.asarray(eps, dtype=dtype)
    return (jnp.asarray(1.0, dtype=dtype) - eps_f) * p_raw + (eps_f / jnp.asarray(num_classes, dtype=dtype))


def class_probs_from_logits(
    logits: jnp.ndarray, eps: float, num_classes: int = 10
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Return (p_raw, p_eps) of shape (..., K) from logits (§2.1, §5.3)."""
    p_raw = jax.nn.softmax(logits, axis=-1)
    if eps == 0.0:
        return p_raw, p_raw
    dtype = p_raw.dtype
    eps_f = jnp.asarray(eps, dtype=dtype)
    p_eps = (jnp.asarray(1.0, dtype=dtype) - eps_f) * p_raw + (eps_f / jnp.asarray(num_classes, dtype=dtype))
    return p_raw, p_eps


def prepare_batch_images(
    dataset: NNDataset,
    ids: jnp.ndarray,
    aug_key: Optional[jax.Array] = None,
    use_augmentation: Optional[bool] = None,
    per_example_seeds: Optional[jnp.ndarray] = None,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Fetch images[ids], labels[ids] and apply CIFAR augmentation if enabled (§2.7, §4.7)."""
    x = dataset.train_images[ids]
    y = dataset.train_labels[ids]
    do_aug = dataset.is_cifar if use_augmentation is None else bool(use_augmentation)
    if do_aug and aug_key is not None:
        x = augment_cifar_batch(x, ids, aug_key, per_example_seeds=per_example_seeds)
    return x, y


def evaluate_features_batch(
    arch: ArchitectureSpec,
    theta: jnp.ndarray,
    x: jnp.ndarray,
    y: jnp.ndarray,
    eps: float,
) -> jnp.ndarray:
    """Evaluate phi_i(theta) on a batch (x, y)."""
    logits = arch.apply(theta, x)
    return features_from_logits(logits, y, eps, arch.num_classes)


def data_loss_mean_scaled(
    arch: ArchitectureSpec,
    theta: jnp.ndarray,
    x: jnp.ndarray,
    y: jnp.ndarray,
    logz_batch: jnp.ndarray,
    eps: float,
    tau: float = 1.0,
) -> jnp.ndarray:
    """Mean-scaled data energy term: -(1 / (tau * |C|)) sum_{i in C} phi_i(theta) / z_i (§2.6, §4.7)."""
    phi = evaluate_features_batch(arch, theta, x, y, eps)
    logz_det = jax.lax.stop_gradient(logz_batch).astype(phi.dtype)
    ratios = jnp.exp(jnp.log(phi) - logz_det)
    return -jnp.mean(ratios) / jnp.asarray(tau, dtype=phi.dtype)


def data_grad_batch(
    arch: ArchitectureSpec,
    theta: jnp.ndarray,
    x: jnp.ndarray,
    y: jnp.ndarray,
    logz_batch: jnp.ndarray,
    eps: float,
    tau: float = 1.0,
) -> jnp.ndarray:
    """Compute (1/|C|) sum_{i in C} h_i(theta; z) = grad_theta [ -(1/(tau*|C|)) sum_{i in C} phi_i(theta)/z_i ] (§4.4, §4.7)."""
    return jax.grad(data_loss_mean_scaled, argnums=1)(arch, theta, x, y, logz_batch, eps, tau)


def weighted_ce_grad_batch(
    arch: ArchitectureSpec,
    theta: jnp.ndarray,
    x: jnp.ndarray,
    y: jnp.ndarray,
    logz_batch: jnp.ndarray,
    eps: float,
    tau: float = 1.0,
) -> jnp.ndarray:
    """Weighted cross-entropy gradient with detached weights w_i = phi_i(theta)/z_i (§2.4 Fact 1, §8 Check 1):
    grad_theta [ (1/(tau*|C|)) sum_{i in C} stop_gradient(phi_i/z_i) * (-log phi_i(theta)) ].
    """
    def ce_loss_fn(th: jnp.ndarray) -> jnp.ndarray:
        phi = evaluate_features_batch(arch, th, x, y, eps)
        phi_det = jax.lax.stop_gradient(phi)
        logz_det = jax.lax.stop_gradient(logz_batch).astype(phi.dtype)
        w_det = jnp.exp(jnp.log(phi_det) - logz_det) / jnp.asarray(tau, dtype=phi.dtype)
        return jnp.mean(w_det * (-jnp.log(phi)))

    return jax.grad(ce_loss_fn)(theta)


def data_grad_microbatched(
    arch: ArchitectureSpec,
    theta: jnp.ndarray,
    x: jnp.ndarray,
    y: jnp.ndarray,
    logz_batch: jnp.ndarray,
    eps: float,
    microbatch_size: int,
    tau: float = 1.0,
) -> jnp.ndarray:
    """Compute exact data_grad_batch by accumulating over microbatches without moving theta (§7.3, §8 Check 7)."""
    total_n = x.shape[0]
    acc = jnp.zeros_like(theta, dtype=jnp.float64)
    for start in range(0, total_n, microbatch_size):
        end = min(start + microbatch_size, total_n)
        weight = float(end - start) / float(total_n)
        g_mb = data_grad_batch(
            arch, theta, x[start:end], y[start:end], logz_batch[start:end], eps, tau=tau
        )
        acc = acc + weight * g_mb.astype(jnp.float64)
    return acc.astype(theta.dtype)


def adaptive_data_grad_batch(
    arch: ArchitectureSpec,
    theta: jnp.ndarray,
    x: jnp.ndarray,
    y: jnp.ndarray,
    logz_batch: jnp.ndarray,
    eps: float,
    tau: float = 1.0,
    max_microbatch_large_model: int = 128,
) -> jnp.ndarray:
    """Compute data_grad_batch directly for Tier 0/1, or accumulate over microbatches of 128 for Tier 2 (§7.3)."""
    bsz = x.shape[0]
    if arch.dim > 1_000_000 and bsz > max_microbatch_large_model:
        if bsz % max_microbatch_large_model == 0:
            n_mb = bsz // max_microbatch_large_model
            x_mb = x.reshape((n_mb, max_microbatch_large_model) + x.shape[1:])
            y_mb = y.reshape((n_mb, max_microbatch_large_model))
            lz_mb = logz_batch.reshape((n_mb, max_microbatch_large_model))

            def _mb_step(acc, mb_inputs):
                xm, ym, lzm = mb_inputs
                gm = data_grad_batch(arch, theta, xm, ym, lzm, eps, tau=tau)
                return acc + gm.astype(jnp.float64) / float(n_mb), None

            acc0 = jnp.zeros_like(theta, dtype=jnp.float64)
            g_f64, _ = jax.lax.scan(_mb_step, acc0, (x_mb, y_mb, lz_mb))
            return g_f64.astype(theta.dtype)
        return data_grad_microbatched(
            arch, theta, x, y, logz_batch, eps, max_microbatch_large_model, tau=tau
        )
    return data_grad_batch(arch, theta, x, y, logz_batch, eps, tau=tau)


@dataclass
class ReferenceState:
    """Frozen control-variate reference state (ref_theta, ref_logz, ref_mean) (§4.4, §4.7).
    All tensors are separate copies so live particle moves and logz updates never mutate them (§8 Check 3).
    """

    ref_theta: jnp.ndarray   # shape (N, k), float32, independent copy
    ref_logz: jnp.ndarray    # shape (n,), float64, independent copy
    ref_mean: jnp.ndarray    # shape (N, k), float64 streamed full-data mean (data term only, no prior)
    refresh_step: int = 0


def snapshot_reference(
    arch: ArchitectureSpec,
    dataset: NNDataset,
    bank: jnp.ndarray,
    logz: jnp.ndarray,
    eps: float,
    aug_key: jax.Array,
    chunk_size: int = 512,
    tau: float = 1.0,
    use_augmentation: Optional[bool] = None,
    step: int = 0,
) -> ReferenceState:
    """Take an immutable snapshot of (bank, logz) and stream the full-data reference gradient in float64 (§4.4, §4.7)."""
    # Explicit deep copies so in-place/subsequent updates to bank or logz cannot alias
    ref_theta = jnp.array(bank, copy=True)
    ref_logz = jnp.array(logz, copy=True, dtype=jnp.float64)

    n_particles, dim = ref_theta.shape
    n_train = dataset.n_train
    eff_chunk_size = min(chunk_size, 128) if arch.dim > 1_000_000 else chunk_size

    cache_key = ("snapshot_ref_grads_scan", float(eps), float(tau))
    if cache_key not in arch._compiled_cache:
        @jax.jit
        def _grad_scan(th_bank, x_c, y_c, lz_c):
            _, g_out = jax.lax.scan(
                lambda _, th: (None, data_grad_batch(arch, th, x_c, y_c, lz_c, eps, tau=tau)),
                None,
                th_bank,
            )
            return g_out

        arch._compiled_cache[cache_key] = _grad_scan
    _grad_scan = arch._compiled_cache[cache_key]

    # Stream in chunks using jax.lax.scan (compiled XLA loop over N particles with 1/N activation memory, §7.3)
    ref_mean_acc = jnp.zeros((n_particles, dim), dtype=jnp.float64)

    for start in range(0, n_train, eff_chunk_size):
        end = min(start + eff_chunk_size, n_train)
        ids_c = jnp.arange(start, end, dtype=jnp.int32)
        x_c, y_c = prepare_batch_images(
            dataset, ids_c, aug_key=aug_key, use_augmentation=use_augmentation
        )
        lz_c = ref_logz[ids_c]
        w_c = float(end - start) / float(n_train)

        g_c = _grad_scan(ref_theta, x_c, y_c, lz_c)  # (N, k)
        ref_mean_acc = ref_mean_acc + w_c * g_c.astype(jnp.float64)

    return ReferenceState(
        ref_theta=ref_theta,
        ref_logz=ref_logz,
        ref_mean=ref_mean_acc,
        refresh_step=step,
    )


def cv_gradient_single(
    arch: ArchitectureSpec,
    dataset: NNDataset,
    j: int,
    theta_j: jnp.ndarray,
    logz: jnp.ndarray,
    ref_state: ReferenceState,
    batch_ids: jnp.ndarray,
    aug_key: Optional[jax.Array],
    eps: float,
    tau: float = 1.0,
    use_augmentation: Optional[bool] = None,
    per_example_seeds: Optional[jnp.ndarray] = None,
) -> jnp.ndarray:
    """Compute control-variate gradient hat_g(theta_j, z; C) (§4.4 eq. 161, §4.7):
    hat_g = nabla V(theta_j)/n + bar_h_ref[j] + (g_cur(theta_j, logz; C) - g_ref(ref_theta[j], ref_logz; C)).
    Both g_cur and g_ref share the exact same batch C and augmented images x_c.
    """
    x_c, y_c = prepare_batch_images(
        dataset,
        batch_ids,
        aug_key=aug_key,
        use_augmentation=use_augmentation,
        per_example_seeds=per_example_seeds,
    )
    cache_key = ("adaptive_data_grad", float(eps), float(tau))
    if cache_key not in arch._compiled_cache:
        arch._compiled_cache[cache_key] = jax.jit(
            lambda th, x_b, y_b, lz_b: adaptive_data_grad_batch(arch, th, x_b, y_b, lz_b, eps, tau=tau)
        )
    grad_fn = arch._compiled_cache[cache_key]
    g_cur = grad_fn(theta_j, x_c, y_c, logz[batch_ids])
    g_ref = grad_fn(ref_state.ref_theta[j], x_c, y_c, ref_state.ref_logz[batch_ids])
    prior_term = arch.prior_grad(theta_j) / jnp.float32(dataset.n_train)
    cv_data_term = (
        ref_state.ref_mean[j] + (g_cur.astype(jnp.float64) - g_ref.astype(jnp.float64))
    ).astype(theta_j.dtype)
    return prior_term + cv_data_term


def plain_gradient_single(
    arch: ArchitectureSpec,
    dataset: NNDataset,
    theta_j: jnp.ndarray,
    logz: jnp.ndarray,
    batch_ids: jnp.ndarray,
    aug_key: Optional[jax.Array],
    eps: float,
    tau: float = 1.0,
    use_augmentation: Optional[bool] = None,
    per_example_seeds: Optional[jnp.ndarray] = None,
) -> jnp.ndarray:
    """Plain minibatch gradient without control variates: nabla V(theta_j)/n + g_cur(theta_j, logz; C)."""
    x_c, y_c = prepare_batch_images(
        dataset,
        batch_ids,
        aug_key=aug_key,
        use_augmentation=use_augmentation,
        per_example_seeds=per_example_seeds,
    )
    cache_key = ("adaptive_data_grad", float(eps), float(tau))
    if cache_key not in arch._compiled_cache:
        arch._compiled_cache[cache_key] = jax.jit(
            lambda th, x_b, y_b, lz_b: adaptive_data_grad_batch(arch, th, x_b, y_b, lz_b, eps, tau=tau)
        )
    grad_fn = arch._compiled_cache[cache_key]
    g_cur = grad_fn(theta_j, x_c, y_c, logz[batch_ids])
    prior_term = arch.prior_grad(theta_j) / jnp.float32(dataset.n_train)
    return prior_term + g_cur


def clip_global_norm(
    dg: jnp.ndarray, clip_thresh: float | jnp.ndarray
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Global-norm safety clip of D * g at clip_thresh (§4.3, §4.7).
    Returns (dg_clipped, was_clipped, norm).
    """
    norm = jnp.linalg.norm(dg)
    thresh = jnp.asarray(clip_thresh, dtype=dg.dtype)
    was_clipped = norm > thresh
    scale = jnp.where(
        was_clipped,
        thresh / jnp.maximum(norm, jnp.asarray(1e-12, dtype=dg.dtype)),
        jnp.asarray(1.0, dtype=dg.dtype),
    )
    return dg * scale, was_clipped, norm


def sghmc_step_vector(
    theta: jnp.ndarray,
    v: jnp.ndarray,
    g: jnp.ndarray,
    eta: float | jnp.ndarray,
    gamma: float | jnp.ndarray,
    n_train: int,
    precond_D: jnp.ndarray,
    clip_thresh: float | jnp.ndarray,
    rng_key: jax.Array,
    noise_on: bool = True,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Discretised underdamped Langevin / SGHMC update in mean-energy units (§4.2 eq. 147, §4.7):
      dg = clip_global_norm(D * g, clip_thresh)
      v <- (1 - gamma) * v - eta * dg + sqrt(2 * gamma * eta / n) * sqrt(D) * xi
      theta <- theta + v
    Returns (theta_next, v_next, was_clipped, dg_norm).
    """
    dtype = theta.dtype
    eta_f = jnp.asarray(eta, dtype=dtype)
    gamma_f = jnp.asarray(gamma, dtype=dtype)
    d_vec = precond_D.astype(dtype)

    dg, was_clipped, dg_norm = clip_global_norm(d_vec * g, clip_thresh)

    if noise_on:
        xi = jax.random.normal(rng_key, shape=theta.shape, dtype=dtype)
        noise_scale = jnp.sqrt(jnp.asarray(2.0, dtype=dtype) * gamma_f * eta_f / jnp.asarray(float(n_train), dtype=dtype))
        noise = noise_scale * jnp.sqrt(d_vec) * xi
    else:
        noise = jnp.zeros_like(theta)

    v_next = (jnp.asarray(1.0, dtype=dtype) - gamma_f) * v - eta_f * dg + noise
    theta_next = theta + v_next
    return theta_next, v_next, was_clipped, dg_norm


def evaluate_bank_features_chunked(
    arch: ArchitectureSpec,
    dataset: NNDataset,
    bank: jnp.ndarray,
    ids: jnp.ndarray,
    eps: float,
    aug_key: Optional[jax.Array] = None,
    use_augmentation: Optional[bool] = None,
    chunk_size: int = 1024,
    per_example_seeds: Optional[jnp.ndarray] = None,
) -> jnp.ndarray:
    """Evaluate phi_i(theta^(j)) for all j=1..N and i in ids in chunks without keeping activation graphs (§3.2, §7.3).
    Returns array of shape (N, |ids|) in float64.
    """
    n_particles, dim = bank.shape
    total_m = ids.shape[0]
    eff_chunk_size = min(chunk_size, 256) if arch.dim > 1_000_000 else chunk_size

    cache_key = ("eval_bank_features_map", float(eps))
    if cache_key not in arch._compiled_cache:
        @jax.jit
        def _eval_map(th_bank, x_c, y_c):
            return jax.lax.map(lambda th: evaluate_features_batch(arch, th, x_c, y_c, eps), th_bank)
        arch._compiled_cache[cache_key] = _eval_map
    _eval_map = arch._compiled_cache[cache_key]

    chunks_out = []
    for start in range(0, total_m, eff_chunk_size):
        end = min(start + eff_chunk_size, total_m)
        ids_c = ids[start:end]
        seeds_c = None if per_example_seeds is None else per_example_seeds[start:end]
        x_c, y_c = prepare_batch_images(
            dataset,
            ids_c,
            aug_key=aug_key,
            use_augmentation=use_augmentation,
            per_example_seeds=seeds_c,
        )
        phi_c = _eval_map(bank, x_c, y_c)
        chunks_out.append(phi_c.astype(jnp.float64))

    return jnp.concatenate(chunks_out, axis=1)


def compute_local_gain_beta(t: int, b_z: int, n_train: int, beta0: float, offset: float = 20.0) -> Tuple[float, float]:
    """Compute coverage k_t = (b_z / n) * t and local gain beta_t = beta0 * offset / (offset + k_t) (§3.3, §4.7)."""
    f = float(b_z) / float(n_train)
    coverage = f * float(t)
    beta_t = float(beta0) * float(offset) / (float(offset) + coverage)
    return coverage, beta_t


def block_tracking_update_logz(
    logz: jnp.ndarray,
    batch_B: jnp.ndarray,
    mu_hat_B: jnp.ndarray,
    beta_t: float,
) -> jnp.ndarray:
    """Update only selected coordinates i in B_t in log space via exact logaddexp (§3.2, §4.7, §8 Check 5):
      logz[B] = logaddexp(log(1 - beta_t) + logz[B], log(beta_t) + log(mu_hat_B))
    Unselected coordinates i not in B_t are completely unchanged.
    """
    logz_f64 = logz.astype(jnp.float64)
    log_mu_B = jnp.log(mu_hat_B.astype(jnp.float64))
    if beta_t >= 1.0:
        updated_B = log_mu_B
    elif beta_t <= 0.0:
        updated_B = logz_f64[batch_B]
    else:
        log_1m_beta = math.log1p(-float(beta_t))
        log_beta = math.log(float(beta_t))
        updated_B = jnp.logaddexp(log_1m_beta + logz_f64[batch_B], log_beta + log_mu_B)
    return logz_f64.at[batch_B].set(updated_B)


def estimate_stiffness_nu_max_and_beta0(
    arch: ArchitectureSpec,
    dataset: NNDataset,
    bank: jnp.ndarray,
    logz0: jnp.ndarray,
    eps: float,
    tau: float = 1.0,
) -> Tuple[float, float]:
    """Estimate top eigenvalue nu_max_hat of the N x N Gram matrix of centred normalised features
    F_{ij} = phi_i(theta^(j)) / z_{0,i} on the 4,096-example probe at the warm start (§3.3, §4.7):
      beta0 = min(0.1, 1 / (1 + nu_max_hat)).
    """
    probe_ids = dataset.probe_4096_ids
    # Evaluate on un-augmented probe at warm start for deterministic stiffness measurement
    phi_probe = evaluate_bank_features_chunked(
        arch, dataset, bank, probe_ids, eps, aug_key=None, use_augmentation=False
    )  # (N, m_probe)
    z0_probe = jnp.exp(logz0[probe_ids].astype(jnp.float64))  # (m_probe,)
    F = phi_probe / z0_probe[None, :]  # (N, m_probe)
    F_centered = F - jnp.mean(F, axis=0, keepdims=True)
    n_particles, m_probe = F_centered.shape
    gram = (F_centered @ F_centered.T) / float(tau * n_particles * m_probe)
    eigvals = jnp.linalg.eigvalsh(gram)
    nu_max_hat = float(jnp.maximum(jnp.max(eigvals), 0.0))
    beta0 = min(0.1, 1.0 / (1.0 + nu_max_hat))
    return nu_max_hat, beta0


def joint_pro_sghmc_step(
    arch: ArchitectureSpec,
    dataset: NNDataset,
    bank: jnp.ndarray,
    v_bank: jnp.ndarray,
    batch_ids: jnp.ndarray,
    aug_key: Optional[jax.Array],
    rng_keys: jax.Array,
    eta: float,
    gamma: float,
    precond_D: jnp.ndarray,
    clip_thresh: float,
    eps: float,
    tau: float = 1.0,
    use_augmentation: Optional[bool] = None,
    noise_on: bool = True,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """One move of Method C (joint PrO-SGHMC on Theta^N, §6.3):
    1. Shared batch C and shared augmentation sample a across all N particles.
    2. With no grad: P[j, :] = features(theta[j], C, a); mu_hat_C = mean_j P[j, :].
    3. For j in 1..N: g_j = prior_grad(theta_j)/n + grad_theta_j [ -(1/|C|) sum_{i in C} phi_i(theta_j) / stop_grad(mu_hat_C[i]) ].
    4. SGHMC update with clip_global_norm(D * g_j) and independent Gaussian noise rng_keys[j].
    Returns (bank_next, v_bank_next, clipped_vec, norm_vec, log_mu_hat_C).
    """
    x_c, y_c = prepare_batch_images(
        dataset, batch_ids, aug_key=aug_key, use_augmentation=use_augmentation
    )
    _, phi_bank = jax.lax.scan(
        lambda _, th_j: (None, evaluate_features_batch(arch, th_j, x_c, y_c, eps)),
        None,
        bank,
    )  # (N, |C|)
    mu_hat_c = jnp.mean(phi_bank.astype(jnp.float64), axis=0)
    log_mu_hat_c = jnp.log(mu_hat_c)

    def _particle_step(_, inputs):
        th_j, v_j, rk_j = inputs
        g_data = adaptive_data_grad_batch(arch, th_j, x_c, y_c, log_mu_hat_c, eps, tau=tau)
        g_prior = arch.prior_grad(th_j) / jnp.asarray(dataset.n_train, dtype=th_j.dtype)
        g_total = g_prior + g_data
        th_next, v_next, was_clipped, dg_norm = sghmc_step_vector(
            th_j,
            v_j,
            g_total,
            eta=eta,
            gamma=gamma,
            n_train=dataset.n_train,
            precond_D=precond_D,
            clip_thresh=clip_thresh,
            rng_key=rk_j,
            noise_on=noise_on,
        )
        return None, (th_next, v_next, was_clipped, dg_norm)

    _, (bank_next, v_bank_next, clipped_vec, norm_vec) = jax.lax.scan(
        _particle_step, None, (bank, v_bank, rng_keys)
    )

    return (
        bank_next,
        v_bank_next,
        clipped_vec,
        norm_vec,
        log_mu_hat_c,
    )
