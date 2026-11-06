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
    clip_thresh: Optional[float | jnp.ndarray] = None,
    rng_key: Optional[jax.Array] = None,
    noise_on: bool = True,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Discretised underdamped Langevin / SGHMC update in mean-energy units (§2, §4.2 eq. 147, §4.7):
      dg = D * g (or clip_global_norm(D * g, clip_thresh) if clip_thresh is provided)
      v <- (1 - gamma) * v - eta * dg + sqrt(2 * gamma * eta / n) * sqrt(D) * xi
      theta <- theta + v
    Returns (theta_next, v_next, was_clipped, dg_norm).
    """
    dtype = theta.dtype
    eta_f = jnp.asarray(eta, dtype=dtype)
    gamma_f = jnp.asarray(gamma, dtype=dtype)
    d_vec = precond_D.astype(dtype)

    raw_dg = d_vec * g
    if clip_thresh is None:
        dg = raw_dg
        dg_norm = jnp.linalg.norm(raw_dg)
        was_clipped = jnp.asarray(False)
    else:
        dg, was_clipped, dg_norm = clip_global_norm(raw_dg, clip_thresh)

    if noise_on:
        if rng_key is None:
            raise ValueError("rng_key is required when noise_on=True")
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


# ---------------------------------------------------------------------------
# Raw Log-Score Two-Stream Numerical Core (Handoff §1–4, §6)
# ---------------------------------------------------------------------------

def compute_b_factor(c_d: float, n_train: int) -> float:
    """Compute b = lambda_n / n = c_d / sqrt(n) (§1, §2).
    Uses dataset size n_train even when minibatch size changes.
    """
    return float(c_d) / math.sqrt(float(n_train))


def raw_labelled_log_probs_from_logits(logits: jnp.ndarray, labels: jnp.ndarray) -> jnp.ndarray:
    """Return unfloored, unsmoothed labelled log-softmax values log p(y_i | x_i) directly (§2)."""
    bsz = logits.shape[0]
    log_probs_all = jax.nn.log_softmax(logits, axis=-1)
    return log_probs_all[jnp.arange(bsz), labels]


def raw_labelled_log_probs_batch(
    arch: ArchitectureSpec,
    theta: jnp.ndarray,
    x: jnp.ndarray,
    y: jnp.ndarray,
) -> jnp.ndarray:
    """Evaluate raw labelled log-softmax log p_theta(y_i | x_i) on batch (x, y) (§2)."""
    logits = arch.apply(theta, x)
    return raw_labelled_log_probs_from_logits(logits, y)


def raw_particle_weights_from_log_probs(
    log_p_batch: jnp.ndarray,
    log_q_batch: jnp.ndarray,
) -> jnp.ndarray:
    """Compute unfloored, uncapped ratio w_i(theta) = p_i(theta) / q_i = exp(log p_i - log q_i) directly from log-probs (§2)."""
    log_q_det = jax.lax.stop_gradient(log_q_batch).astype(log_p_batch.dtype)
    return jnp.exp(log_p_batch - log_q_det)


def raw_particle_data_loss_from_logits(
    logits: jnp.ndarray,
    labels: jnp.ndarray,
    log_q_batch: jnp.ndarray,
    b_factor: float | jnp.ndarray,
) -> jnp.ndarray:
    """Mean-scaled data energy term -b * mean_{i in B_theta} exp(log p_i(theta) - log q_i) with q_i frozen (§2)."""
    log_p = raw_labelled_log_probs_from_logits(logits, labels)
    log_q_det = jax.lax.stop_gradient(log_q_batch).astype(log_p.dtype)
    ratios = jnp.exp(log_p - log_q_det)
    return -jnp.asarray(b_factor, dtype=log_p.dtype) * jnp.mean(ratios)


def raw_particle_detached_ce_loss_from_logits(
    logits: jnp.ndarray,
    labels: jnp.ndarray,
    log_q_batch: jnp.ndarray,
    b_factor: float | jnp.ndarray,
) -> jnp.ndarray:
    """Equivalent detached-weight cross-entropy form (§2):
    b * mean_{i in B_theta} stop_gradient(exp(log p_i - log q_i)) * (-log p_i).
    """
    log_p = raw_labelled_log_probs_from_logits(logits, labels)
    log_q_det = jax.lax.stop_gradient(log_q_batch).astype(log_p.dtype)
    w_det = jax.lax.stop_gradient(jnp.exp(log_p - log_q_det))
    return jnp.asarray(b_factor, dtype=log_p.dtype) * jnp.mean(w_det * (-log_p))


def raw_logit_data_descent_force(
    logits: jnp.ndarray,
    labels: jnp.ndarray,
    log_q_batch: jnp.ndarray,
    b_factor: float | jnp.ndarray = 1.0,
) -> jnp.ndarray:
    """Per-example data descent direction in logit space before the batch average (§2, §6.1):
      b * (p_y / q_y) * (e_y - p),
    evaluated directly from labelled log-softmax so matched log-probabilities -120 work in float32.
    """
    log_p_all = jax.nn.log_softmax(logits, axis=-1)
    bsz, num_classes = logits.shape
    log_p_y = log_p_all[jnp.arange(bsz), labels]
    log_q_det = jax.lax.stop_gradient(log_q_batch).astype(logits.dtype)
    w = jnp.exp(log_p_y - log_q_det)  # (B,)
    p_vec = jnp.exp(log_p_all)
    e_y = jax.nn.one_hot(labels, num_classes, dtype=logits.dtype)
    return jnp.asarray(b_factor, dtype=logits.dtype) * w[:, None] * (e_y - p_vec)


def raw_particle_data_loss_mean_scaled(
    arch: ArchitectureSpec,
    theta: jnp.ndarray,
    x: jnp.ndarray,
    y: jnp.ndarray,
    log_q_batch: jnp.ndarray,
    b_factor: float | jnp.ndarray,
) -> jnp.ndarray:
    """Mean-scaled particle data energy on batch (x, y) given frozen log-denominators log_q_batch (§2)."""
    logits = arch.apply(theta, x)
    return raw_particle_data_loss_from_logits(logits, y, log_q_batch, b_factor)


def raw_particle_data_grad_batch(
    arch: ArchitectureSpec,
    theta: jnp.ndarray,
    x: jnp.ndarray,
    y: jnp.ndarray,
    log_q_batch: jnp.ndarray,
    b_factor: float | jnp.ndarray,
    microbatch_size: Optional[int] = None,
) -> jnp.ndarray:
    """Gradient of mean-scaled data energy -(b / |B_theta|) sum_{i in B_theta} (p_i(theta)/q_i) grad log p_i(theta) (§2).
    Supports optional microbatching while preserving exact logical batch averaging.
    """
    total_b = x.shape[0]
    if microbatch_size is None or microbatch_size >= total_b:
        return jax.grad(raw_particle_data_loss_mean_scaled, argnums=1)(
            arch, theta, x, y, log_q_batch, b_factor
        )
    acc = jnp.zeros_like(theta, dtype=jnp.float64)
    for start in range(0, total_b, microbatch_size):
        end = min(start + microbatch_size, total_b)
        weight = float(end - start) / float(total_b)
        g_mb = jax.grad(raw_particle_data_loss_mean_scaled, argnums=1)(
            arch, theta, x[start:end], y[start:end], log_q_batch[start:end], b_factor
        )
        acc = acc + weight * g_mb.astype(jnp.float64)
    return acc.astype(theta.dtype)


def raw_particle_full_grad_batch(
    arch: ArchitectureSpec,
    theta: jnp.ndarray,
    x: jnp.ndarray,
    y: jnp.ndarray,
    log_q_batch: jnp.ndarray,
    n_train: int,
    b_factor: float | jnp.ndarray,
    microbatch_size: Optional[int] = None,
) -> jnp.ndarray:
    """Full conditionally unbiased particle gradient estimator (§2):
      g(theta; q, B_theta) = nabla V(theta) / n - (b / |B_theta|) sum_{i in B_theta} (p_i(theta)/q_i) nabla_theta log p_i(theta).
    The prior enters once; b uses dataset size n_train regardless of batch size |B_theta|.
    """
    g_prior = arch.prior_grad(theta) / jnp.asarray(float(n_train), dtype=theta.dtype)
    g_data = raw_particle_data_grad_batch(
        arch, theta, x, y, log_q_batch, b_factor=b_factor, microbatch_size=microbatch_size
    )
    return g_prior + g_data


def raw_sghmc_step_vector(
    theta: jnp.ndarray,
    v: jnp.ndarray,
    g: jnp.ndarray,
    eta: float | jnp.ndarray,
    gamma: float | jnp.ndarray,
    n_train: int,
    precond_D: jnp.ndarray,
    rng_key: Optional[jax.Array] = None,
    noise_on: bool = True,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Uncapped velocity discretization (§2):
      v^+ = (1 - gamma) * v - eta * D * g + sqrt(2 * gamma * eta / n) * D^{1/2} * xi
      theta^+ = theta + v^+
    Returns (theta_next, v_next, dg_norm).
    """
    th_next, v_next, _, dg_norm = sghmc_step_vector(
        theta=theta,
        v=v,
        g=g,
        eta=eta,
        gamma=gamma,
        n_train=n_train,
        precond_D=precond_D,
        clip_thresh=None,
        rng_key=rng_key,
        noise_on=noise_on,
    )
    return th_next, v_next, dg_norm


def compute_endpoint_log_mean(member_log_probs: jnp.ndarray) -> jnp.ndarray:
    """Compute arithmetic mean of endpoint probabilities in log space (§3 step 3):
      log hat_m_t^+(x, y) = logsumexp_j log p_{theta_j^+}(y | x) - log N.
    member_log_probs has shape (N, ...).
    """
    n_particles = member_log_probs.shape[0]
    return jax.scipy.special.logsumexp(member_log_probs, axis=0) - jnp.asarray(
        math.log(float(n_particles)), dtype=member_log_probs.dtype
    )


def compute_tracker_log_target(
    log_q_old: jnp.ndarray,
    log_m_endpoint: jnp.ndarray,
    alpha_t: float | jnp.ndarray,
) -> jnp.ndarray:
    """Compute detached log target log T_t(x, y) = log((1 - alpha_t) * q_t(y|x) + alpha_t * hat_m_t^+(x, y))
    in log space via logaddexp (§3 step 3). Handles endpoints alpha_t = 0 and alpha_t = 1 exactly.
    """
    dtype = jnp.result_type(log_q_old.dtype, log_m_endpoint.dtype)
    lq = jax.lax.stop_gradient(log_q_old).astype(dtype)
    lm = jax.lax.stop_gradient(log_m_endpoint).astype(dtype)

    if isinstance(alpha_t, (int, float, np.floating)):
        af = float(alpha_t)
        if af <= 0.0:
            return lq
        if af >= 1.0:
            return lm
        c1 = jnp.asarray(math.log1p(-af), dtype=dtype)
        c2 = jnp.asarray(math.log(af), dtype=dtype)
        return jax.lax.stop_gradient(jnp.logaddexp(c1 + lq, c2 + lm))

    a = jnp.asarray(alpha_t, dtype=dtype)
    eps_hi = 1e-7 if dtype == jnp.float32 else 1e-16
    a_safe = jnp.clip(a, jnp.asarray(1e-30, dtype=dtype), jnp.asarray(1.0 - eps_hi, dtype=dtype))
    interp = jnp.logaddexp(jnp.log1p(-a_safe) + lq, jnp.log(a_safe) + lm)
    out = jnp.where(a <= 0.0, lq, jnp.where(a >= 1.0, lm, interp))
    return jax.lax.stop_gradient(out)


@jax.custom_jvp
def tracker_kl_loss_from_log_diff(d: jnp.ndarray) -> jnp.ndarray:
    """Compute ell_z = exp(d) - 1 - d accurately near d = 0 using expm1(d) - d (§4)."""
    return jnp.expm1(d) - d


@tracker_kl_loss_from_log_diff.defjvp
def _tracker_kl_loss_jvp(primals, tangents):
    (d,) = primals
    (d_dot,) = tangents
    return jnp.expm1(d) - d, jnp.expm1(d) * d_dot


def tracker_kl_loss_from_log_probs(log_T: jnp.ndarray, log_q: jnp.ndarray) -> jnp.ndarray:
    """Pointwise tracker loss ell_z(T, q) = T/q - 1 - log(T/q) = exp(d) - 1 - d with d = log T - log q (§4).
    T is detached so no tracker gradient propagates into particles or old predictor.
    For v = log q, partial_v ell_z = 1 - T/q = -expm1(d) and partial_v^2 ell_z = T/q = exp(d) > 0.
    """
    log_T_det = jax.lax.stop_gradient(log_T).astype(log_q.dtype)
    d = log_T_det - log_q
    return tracker_kl_loss_from_log_diff(d)


def tracker_batch_loss_from_logits(
    logits_q: jnp.ndarray,
    labels: jnp.ndarray,
    log_T_batch: jnp.ndarray,
) -> jnp.ndarray:
    """Batch-averaged tracker regression loss mean_{i in B_z} ell_z(T_i, q_psi(y_i | x_i)) (§4)."""
    log_q = raw_labelled_log_probs_from_logits(logits_q, labels)
    return jnp.mean(tracker_kl_loss_from_log_probs(log_T_batch, log_q))


def tracker_logit_gradient_from_logits(
    logits_q: jnp.ndarray,
    labels: jnp.ndarray,
    log_T_batch: jnp.ndarray,
) -> jnp.ndarray:
    """Per-example derivative of ell_z(T, q) with respect to tracker logits (§4):
      (1 - T / q_y) * (e_y - q_vec) = -expm1(log T - log q_y) * (e_y - q_vec).
    """
    bsz, num_classes = logits_q.shape
    log_q_all = jax.nn.log_softmax(logits_q, axis=-1)
    log_q_y = log_q_all[jnp.arange(bsz), labels]
    log_T_det = jax.lax.stop_gradient(log_T_batch).astype(logits_q.dtype)
    d = log_T_det - log_q_y
    scalar_deriv = -jnp.expm1(d)  # 1 - T / q_y
    q_vec = jnp.exp(log_q_all)
    e_y = jax.nn.one_hot(labels, num_classes, dtype=logits_q.dtype)
    return scalar_deriv[:, None] * (e_y - q_vec)


def tracker_batch_loss_mean_scaled(
    tracker_arch: ArchitectureSpec,
    psi: jnp.ndarray,
    x_z: jnp.ndarray,
    y_z: jnp.ndarray,
    log_T_batch: jnp.ndarray,
) -> jnp.ndarray:
    """Evaluate tracker batch loss on (x_z, y_z) with detached targets log_T_batch (§4)."""
    logits_q = tracker_arch.apply(psi, x_z)
    return tracker_batch_loss_from_logits(logits_q, y_z, log_T_batch)


def tracker_batch_loss_and_grad(
    tracker_arch: ArchitectureSpec,
    psi: jnp.ndarray,
    x_z: jnp.ndarray,
    y_z: jnp.ndarray,
    log_T_batch: jnp.ndarray,
    microbatch_size: Optional[int] = None,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Compute tracker batch loss and gradient w.r.t. psi on B_z, supporting optional microbatching (§4)."""
    total_b = x_z.shape[0]
    val_and_grad_fn = jax.value_and_grad(tracker_batch_loss_mean_scaled, argnums=1)
    if microbatch_size is None or microbatch_size >= total_b:
        return val_and_grad_fn(tracker_arch, psi, x_z, y_z, log_T_batch)
    loss_acc = jnp.asarray(0.0, dtype=jnp.float64)
    grad_acc = jnp.zeros_like(psi, dtype=jnp.float64)
    for start in range(0, total_b, microbatch_size):
        end = min(start + microbatch_size, total_b)
        weight = float(end - start) / float(total_b)
        l_mb, g_mb = val_and_grad_fn(
            tracker_arch, psi, x_z[start:end], y_z[start:end], log_T_batch[start:end]
        )
        loss_acc = loss_acc + weight * l_mb.astype(jnp.float64)
        grad_acc = grad_acc + weight * g_mb.astype(jnp.float64)
    return loss_acc.astype(psi.dtype), grad_acc.astype(psi.dtype)


def discrete_prior_stationary_variance(
    sigma_sq: float,
    eta: float,
    gamma: float,
    precond_D: float,
    n_train: int,
) -> float:
    """Exact discrete stationary variance for the velocity recursion in §2 under a scalar Gaussian prior
    of variance sigma^2 with zero data gradient (§6.3):
      k = eta * D / (n * sigma^2),
      Var_stat = sigma^2 / [1 - k / (4 - 2 * gamma)]  for 0 < gamma < 2 and 0 < k < 4 - 2 * gamma.
    """
    if not (0.0 < gamma < 2.0):
        raise ValueError(f"gamma must be in (0, 2), got {gamma}")
    k = (float(eta) * float(precond_D)) / (float(n_train) * float(sigma_sq))
    denom_limit = 4.0 - 2.0 * float(gamma)
    if not (0.0 < k < denom_limit):
        raise ValueError(f"k = {k} must be in (0, 4 - 2*gamma = {denom_limit})")
    return float(sigma_sq) / (1.0 - (k / denom_limit))
