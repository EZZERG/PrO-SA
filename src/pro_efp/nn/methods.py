"""Implementations of Method A (Deep Ensemble), Method B (PrO-EFP), and Method C (PrO Joint SGHMC) (§3–6)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Tuple

import jax
import jax.numpy as jnp
import numpy as np

from pro_efp.nn.architectures import ArchitectureSpec
from pro_efp.nn.core import (
    adaptive_data_grad_batch,
    block_tracking_update_logz,
    compute_b_factor,
    compute_endpoint_log_mean,
    compute_local_gain_beta,
    compute_tracker_log_target,
    cv_gradient_single,
    data_grad_batch,
    evaluate_bank_features_chunked,
    evaluate_features_batch,
    estimate_stiffness_nu_max_and_beta0,
    joint_pro_sghmc_step,
    plain_gradient_single,
    prepare_batch_images,
    raw_labelled_log_probs_batch,
    raw_particle_data_grad_batch,
    raw_particle_full_grad_batch,
    raw_sghmc_step_vector,
    ReferenceState,
    sghmc_step_vector,
    snapshot_reference,
    tracker_batch_loss_and_grad,
)
from pro_efp.nn.data import (
    FreshStreamBatchSource,
    HostArrayBatchSource,
    NNDataset,
    StatelessGeneratorBatchSource,
    TwoStreamBatchLoader,
)
from pro_efp.nn.metrics import (
    compute_labelled_log_probs_bank_and_tracker,
    compute_probe_disagreement_and_movement,
    estimate_noise_ratio_rho,
    evaluate_audit_subset_256,
    evaluate_heldout_ratio_gate,
    evaluate_predictor_on_split,
    stream_evaluate_bank_raw_log_score,
    stream_evaluate_tracker_raw_log_score,
)


# ---------------------------------------------------------------------------
# Method A: Regular Deep Ensembles (§5)
# ---------------------------------------------------------------------------

def _de_member_loss(
    arch: ArchitectureSpec,
    theta: jnp.ndarray,
    x: jnp.ndarray,
    y: jnp.ndarray,
    n_train: int,
    eps: float = 0.0,
) -> jnp.ndarray:
    """Individual regularised negative log-likelihood for Deep Ensemble member (§5.1 eq. 248, §5.2):
      L_DE(theta) = mean_i [ -log p_theta(y_i | a(x_i)) ] + V(theta) / n.
    No optimizer weight decay is used; V(theta)/n is explicit.
    """
    logits = arch.apply(theta, x)
    if eps == 0.0:
        log_probs = jax.nn.log_softmax(logits, axis=-1)
        nll = -jnp.mean(log_probs[jnp.arange(x.shape[0]), y])
    else:
        phi = evaluate_features_batch(arch, theta, x, y, eps)
        nll = -jnp.mean(jnp.log(phi))
    prior_term = arch.prior_energy(theta) / jnp.float32(n_train)
    return nll + prior_term


@dataclass
class DeepEnsembleResult:
    """Output of Method A training (warm-start or equal-compute continuation)."""

    members: jnp.ndarray                 # shape (N, k), best val NLL checkpoint per member
    final_epoch_members: jnp.ndarray     # shape (N, k), final epoch weights
    velocities: jnp.ndarray              # shape (N, k), SGD momentum buffers for continuation
    rms_grad: jnp.ndarray                # shape (k,), RMS gradient statistics across members for D
    member_val_history: List[Dict[str, Any]]
    best_val_nlls: np.ndarray            # shape (N,)
    best_val_accs: np.ndarray            # shape (N,)
    gradient_pass_equivalents: float
    wall_time_sec: float


def train_deep_ensemble(
    arch: ArchitectureSpec,
    dataset: NNDataset,
    n_particles: int,
    epochs: int,
    seed: int,
    lr0: Optional[float] = None,
    batch_size: int = 128,
    momentum: float = 0.9,
    init_members: Optional[jnp.ndarray] = None,
    init_velocities: Optional[jnp.ndarray] = None,
    lr_min_ratio: float = 0.01,
) -> DeepEnsembleResult:
    """Train N independent Deep Ensemble members with SGD + momentum 0.9 and cosine LR schedule (§5.2).
    Explicit V(theta)/n penalty, zero optimizer weight decay, independent prior draw & data order per member.
    """
    t0 = time.perf_counter()
    if lr0 is None:
        lr0 = 0.1 if dataset.is_cifar else 0.05

    n_train = dataset.n_train
    steps_per_epoch = n_train // batch_size
    total_steps = max(1, epochs * steps_per_epoch)

    # Independent prior draws per member m in 1..N using seed (seed, m)
    if init_members is None:
        member_list = []
        for m in range(n_particles):
            k_m = jax.random.PRNGKey(10_000 * int(seed) + int(m) + 1)
            member_list.append(arch.sample_prior(k_m, 1)[0])
        thetas = jnp.stack(member_list, axis=0)
    else:
        thetas = jnp.array(init_members, copy=True)

    if init_velocities is None:
        velocities = jnp.zeros_like(thetas)
    else:
        velocities = jnp.array(init_velocities, copy=True)

    rms_sq_acc = jnp.zeros((n_particles, arch.dim), dtype=jnp.float32)

    def _step_single_member(th, vel, rms_sq, ids_b, aug_k, lr_val):
        x_b, y_b = prepare_batch_images(dataset, ids_b, aug_key=aug_k)
        g = jax.grad(_de_member_loss, argnums=1)(arch, th, x_b, y_b, n_train, 0.0)
        vel_next = jnp.float32(momentum) * vel + g
        th_next = th - jnp.asarray(lr_val, dtype=jnp.float32) * vel_next
        rms_sq_next = jnp.float32(0.99) * rms_sq + jnp.float32(0.01) * (g * g)
        return th_next, vel_next, rms_sq_next

    @jax.jit
    def _run_epoch(th_bank, vel_bank, rms_bank, perms_batches, epoch_start_step):
        def _batch_step(carry, inputs):
            th_b, vel_b, rms_b = carry
            ids_bank_s, step_idx = inputs
            cosine_frac = 0.5 * (1.0 + jnp.cos(jnp.pi * step_idx.astype(jnp.float32) / float(total_steps)))
            lr_t = jnp.float32(lr0) * (jnp.float32(lr_min_ratio) + jnp.float32(1.0 - lr_min_ratio) * cosine_frac)
            aug_keys = jax.random.split(
                jax.random.PRNGKey(500_000 * int(seed) + step_idx), n_particles
            )

            def _member_body(_, m_inp):
                th, vel, rms_sq, ids_b, aug_k = m_inp
                return None, _step_single_member(th, vel, rms_sq, ids_b, aug_k, lr_t)

            _, (th_next, vel_next, rms_next) = jax.lax.scan(
                _member_body, None, (th_b, vel_b, rms_b, ids_bank_s, aug_keys)
            )
            return (th_next, vel_next, rms_next), None

        step_indices = epoch_start_step + jnp.arange(steps_per_epoch, dtype=jnp.int32)
        (th_out, vel_out, rms_out), _ = jax.lax.scan(
            _batch_step, (th_bank, vel_bank, rms_bank), (perms_batches, step_indices)
        )
        return th_out, vel_out, rms_out

    @jax.jit
    def _eval_member_val(th, x_c, y_c):
        logits = arch.apply(th, x_c)
        log_probs = jax.nn.log_softmax(logits, axis=-1)
        nll_sum = -jnp.sum(log_probs[jnp.arange(x_c.shape[0]), y_c])
        correct_sum = jnp.sum(jnp.argmax(logits, axis=-1) == y_c)
        return nll_sum, correct_sum

    best_thetas = np.asarray(thetas, dtype=np.float32).copy()
    best_val_nlls = np.full(n_particles, np.inf, dtype=np.float64)
    best_val_accs = np.zeros(n_particles, dtype=np.float64)
    history = []

    # Per-member independent RNG for data order and augmentation
    rngs = [np.random.default_rng(100_000 * int(seed) + 1_000 * int(m) + 7) for m in range(n_particles)]
    global_step = 0

    for epoch in range(1, epochs + 1):
        # Independent shuffled permutation per member for this epoch, shaped (steps_per_epoch, N, batch_size)
        perms = np.stack(
            [rngs[m].permutation(n_train)[: steps_per_epoch * batch_size].astype(np.int32) for m in range(n_particles)],
            axis=0,
        )
        perms_batches = jnp.asarray(
            perms.reshape(n_particles, steps_per_epoch, batch_size).transpose(1, 0, 2),
            dtype=jnp.int32,
        )
        thetas, velocities, rms_sq_acc = _run_epoch(
            thetas, velocities, rms_sq_acc, perms_batches, jnp.int32(global_step)
        )
        global_step += steps_per_epoch

        # Evaluate validation NLL and accuracy per single member (§5.2 line 265)
        val_nlls = np.zeros(n_particles, dtype=np.float64)
        val_accs = np.zeros(n_particles, dtype=np.float64)
        val_chunk = 250 if arch.dim > 1_000_000 else 1000
        for m in range(n_particles):
            nll_tot = 0.0
            corr_tot = 0
            for v_start in range(0, dataset.n_val, val_chunk):
                v_end = min(v_start + val_chunk, dataset.n_val)
                ns, cs = _eval_member_val(
                    thetas[m], dataset.val_images[v_start:v_end], dataset.val_labels[v_start:v_end]
                )
                nll_tot += float(ns)
                corr_tot += int(cs)
            val_nlls[m] = nll_tot / float(dataset.n_val)
            val_accs[m] = float(corr_tot) / float(dataset.n_val)

            if val_nlls[m] < best_val_nlls[m]:
                best_val_nlls[m] = val_nlls[m]
                best_val_accs[m] = val_accs[m]
                best_thetas[m] = np.asarray(thetas[m], dtype=np.float32)

        history.append(
            {
                "epoch": epoch,
                "mean_member_val_nll": float(np.mean(val_nlls)),
                "mean_member_val_acc": float(np.mean(val_accs)),
                "best_mean_member_val_nll": float(np.mean(best_val_nlls)),
                "best_mean_member_val_acc": float(np.mean(best_val_accs)),
            }
        )

    rms_grad = jnp.sqrt(jnp.mean(rms_sq_acc, axis=0) + jnp.float32(1e-16))
    grad_passes = float(global_step * batch_size) / float(n_train)
    wall_time = time.perf_counter() - t0

    return DeepEnsembleResult(
        members=jnp.asarray(best_thetas, dtype=jnp.float32),
        final_epoch_members=thetas,
        velocities=velocities,
        rms_grad=rms_grad,
        member_val_history=history,
        best_val_nlls=best_val_nlls,
        best_val_accs=best_val_accs,
        gradient_pass_equivalents=grad_passes,
        wall_time_sec=wall_time,
    )


# ---------------------------------------------------------------------------
# Method B: PrO-EFP State, Checkpoint / Resume, Calibration, and Main/Final Loops
# ---------------------------------------------------------------------------

@dataclass
class EFPCheckpointState:
    """Complete serializable state of a Method B PrO-EFP run for bit-for-bit resume (§8 Check 10)."""

    bank: jnp.ndarray                 # (N, k) float32
    velocities: jnp.ndarray           # (N, k) float32
    logz: jnp.ndarray                 # (n,) float64
    ref_theta: jnp.ndarray            # (N, k) float32
    ref_logz: jnp.ndarray             # (n,) float64
    ref_mean: jnp.ndarray             # (N, k) float64
    precond_D: jnp.ndarray            # (k,) float32
    eta: float
    gamma: float
    clip_thresh: float
    eps: float
    tau: float
    beta0: float
    gain_offset: float
    b_theta: int
    b_z: int
    r_moves: int
    ref_refresh_interval: int
    outer_step_t: int
    total_moves_per_particle: int
    moves_since_ref: int
    z_update_counts: np.ndarray       # (n,) int64
    z_last_update_step: np.ndarray    # (n,) int64
    z_prev_sign: np.ndarray           # (n,) int8 (-1, 0, +1)
    z_sign_flipped: np.ndarray        # (n,) bool
    rng_grad_keys: np.ndarray         # (N, 2) uint32
    rng_aug_keys: np.ndarray          # (N, 2) uint32
    rng_noise_keys: np.ndarray        # (N, 2) uint32
    rng_track_key: np.ndarray         # (2,) uint32
    rng_ref_key: np.ndarray           # (2,) uint32
    split_checksum: str

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            path,
            bank=np.asarray(self.bank, dtype=np.float32),
            velocities=np.asarray(self.velocities, dtype=np.float32),
            logz=np.asarray(self.logz, dtype=np.float64),
            ref_theta=np.asarray(self.ref_theta, dtype=np.float32),
            ref_logz=np.asarray(self.ref_logz, dtype=np.float64),
            ref_mean=np.asarray(self.ref_mean, dtype=np.float64),
            precond_D=np.asarray(self.precond_D, dtype=np.float32),
            eta=np.float64(self.eta),
            gamma=np.float64(self.gamma),
            clip_thresh=np.float64(self.clip_thresh),
            eps=np.float64(self.eps),
            tau=np.float64(self.tau),
            beta0=np.float64(self.beta0),
            gain_offset=np.float64(self.gain_offset),
            b_theta=np.int64(self.b_theta),
            b_z=np.int64(self.b_z),
            r_moves=np.int64(self.r_moves),
            ref_refresh_interval=np.int64(self.ref_refresh_interval),
            outer_step_t=np.int64(self.outer_step_t),
            total_moves_per_particle=np.int64(self.total_moves_per_particle),
            moves_since_ref=np.int64(self.moves_since_ref),
            z_update_counts=np.asarray(self.z_update_counts, dtype=np.int64),
            z_last_update_step=np.asarray(self.z_last_update_step, dtype=np.int64),
            z_prev_sign=np.asarray(self.z_prev_sign, dtype=np.int8),
            z_sign_flipped=np.asarray(self.z_sign_flipped, dtype=np.bool_),
            rng_grad_keys=np.asarray(self.rng_grad_keys, dtype=np.uint32),
            rng_aug_keys=np.asarray(self.rng_aug_keys, dtype=np.uint32),
            rng_noise_keys=np.asarray(self.rng_noise_keys, dtype=np.uint32),
            rng_track_key=np.asarray(self.rng_track_key, dtype=np.uint32),
            rng_ref_key=np.asarray(self.rng_ref_key, dtype=np.uint32),
            split_checksum=np.array(self.split_checksum),
        )

    @classmethod
    def load(cls, path: Path) -> "EFPCheckpointState":
        d = np.load(path, allow_pickle=False)
        return cls(
            bank=jnp.asarray(d["bank"], dtype=jnp.float32),
            velocities=jnp.asarray(d["velocities"], dtype=jnp.float32),
            logz=jnp.asarray(d["logz"], dtype=jnp.float64),
            ref_theta=jnp.asarray(d["ref_theta"], dtype=jnp.float32),
            ref_logz=jnp.asarray(d["ref_logz"], dtype=jnp.float64),
            ref_mean=jnp.asarray(d["ref_mean"], dtype=jnp.float64),
            precond_D=jnp.asarray(d["precond_D"], dtype=jnp.float32),
            eta=float(d["eta"]),
            gamma=float(d["gamma"]),
            clip_thresh=float(d["clip_thresh"]),
            eps=float(d["eps"]),
            tau=float(d["tau"]),
            beta0=float(d["beta0"]),
            gain_offset=float(d["gain_offset"]),
            b_theta=int(d["b_theta"]),
            b_z=int(d["b_z"]),
            r_moves=int(d["r_moves"]),
            ref_refresh_interval=int(d["ref_refresh_interval"]),
            outer_step_t=int(d["outer_step_t"]),
            total_moves_per_particle=int(d["total_moves_per_particle"]),
            moves_since_ref=int(d["moves_since_ref"]),
            z_update_counts=np.array(d["z_update_counts"], dtype=np.int64, copy=True),
            z_last_update_step=np.array(d["z_last_update_step"], dtype=np.int64, copy=True),
            z_prev_sign=np.array(d["z_prev_sign"], dtype=np.int8, copy=True),
            z_sign_flipped=np.array(d["z_sign_flipped"], dtype=np.bool_, copy=True),
            rng_grad_keys=np.array(d["rng_grad_keys"], dtype=np.uint32, copy=True),
            rng_aug_keys=np.array(d["rng_aug_keys"], dtype=np.uint32, copy=True),
            rng_noise_keys=np.array(d["rng_noise_keys"], dtype=np.uint32, copy=True),
            rng_track_key=np.array(d["rng_track_key"], dtype=np.uint32, copy=True),
            rng_ref_key=np.array(d["rng_ref_key"], dtype=np.uint32, copy=True),
            split_checksum=str(d["split_checksum"]),
        )


def compute_initial_logz0(
    arch: ArchitectureSpec,
    dataset: NNDataset,
    bank: jnp.ndarray,
    eps: float,
    seed: int = 11,
) -> jnp.ndarray:
    """One full prediction pass to initialise logz_0 = log(mean_j features(theta_j, all_ids)) (§3.4, §4.7)."""
    all_ids = jnp.arange(dataset.n_train, dtype=jnp.int32)
    aug_key = jax.random.PRNGKey(800_000 + int(seed)) if dataset.is_cifar else None
    phi_all = evaluate_bank_features_chunked(
        arch, dataset, bank, all_ids, eps=eps, aug_key=aug_key
    )  # (N, n_train) in float64
    mu0 = jnp.mean(phi_all, axis=0)
    return jnp.log(mu0)


def init_efp_state(
    arch: ArchitectureSpec,
    dataset: NNDataset,
    warm_bank: jnp.ndarray,
    logz0: jnp.ndarray,
    beta0: float,
    eta: float,
    gamma: float,
    precond_D: jnp.ndarray,
    clip_thresh: float,
    eps: float,
    seed: int,
    tau: float = 1.0,
    b_theta: int = 512,
    b_z: int = 2048,
    r_moves: int = 2,
    ref_refresh_interval: int = 108,
    gain_offset: float = 20.0,
    use_control_variates: bool = True,
    initial_ref_state: Optional[ReferenceState] = None,
) -> EFPCheckpointState:
    """Create initial EFPCheckpointState with independent RNG streams per particle and initial reference snapshot."""
    n_particles = warm_bank.shape[0]
    root = jax.random.PRNGKey(1_000_000 * int(seed) + 42)
    k_grad, k_aug, k_noise, k_track, k_ref = jax.random.split(root, 5)

    rng_grad = np.array(jax.random.split(k_grad, n_particles), dtype=np.uint32, copy=True)
    rng_aug = np.array(jax.random.split(k_aug, n_particles), dtype=np.uint32, copy=True)
    rng_noise = np.array(jax.random.split(k_noise, n_particles), dtype=np.uint32, copy=True)
    rng_track = np.array(k_track, dtype=np.uint32, copy=True)
    rng_ref = np.array(k_ref, dtype=np.uint32, copy=True)

    k_ref_step, next_ref = jax.random.split(jnp.asarray(rng_ref, dtype=jnp.uint32))
    rng_ref = np.array(next_ref, dtype=np.uint32, copy=True)

    if initial_ref_state is not None:
        ref_state = ReferenceState(
            ref_theta=jnp.array(initial_ref_state.ref_theta, copy=True),
            ref_logz=jnp.array(initial_ref_state.ref_logz, copy=True, dtype=jnp.float64),
            ref_mean=jnp.array(initial_ref_state.ref_mean, copy=True, dtype=jnp.float64),
            refresh_step=0,
        )
    elif use_control_variates:
        ref_state = snapshot_reference(
            arch, dataset, warm_bank, logz0, eps=eps, aug_key=k_ref_step, tau=tau, step=0
        )
    else:
        ref_state = ReferenceState(
            ref_theta=jnp.array(warm_bank, copy=True),
            ref_logz=jnp.array(logz0, copy=True, dtype=jnp.float64),
            ref_mean=jnp.zeros_like(warm_bank, dtype=jnp.float64),
            refresh_step=0,
        )

    return EFPCheckpointState(
        bank=jnp.array(warm_bank, copy=True, dtype=jnp.float32),
        velocities=jnp.zeros_like(warm_bank, dtype=jnp.float32),
        logz=jnp.array(logz0, copy=True, dtype=jnp.float64),
        ref_theta=ref_state.ref_theta,
        ref_logz=ref_state.ref_logz,
        ref_mean=ref_state.ref_mean,
        precond_D=jnp.array(precond_D, copy=True, dtype=jnp.float32),
        eta=float(eta),
        gamma=float(gamma),
        clip_thresh=float(clip_thresh),
        eps=float(eps),
        tau=float(tau),
        beta0=float(beta0),
        gain_offset=float(gain_offset),
        b_theta=int(min(b_theta, dataset.n_train)),
        b_z=int(min(b_z, dataset.n_train)),
        r_moves=int(r_moves),
        ref_refresh_interval=int(ref_refresh_interval),
        outer_step_t=0,
        total_moves_per_particle=0,
        moves_since_ref=0,
        z_update_counts=np.zeros(dataset.n_train, dtype=np.int64),
        z_last_update_step=np.zeros(dataset.n_train, dtype=np.int64),
        z_prev_sign=np.zeros(dataset.n_train, dtype=np.int8),
        z_sign_flipped=np.zeros(dataset.n_train, dtype=np.bool_),
        rng_grad_keys=rng_grad,
        rng_aug_keys=rng_aug,
        rng_noise_keys=rng_noise,
        rng_track_key=rng_track,
        rng_ref_key=rng_ref,
        split_checksum=dataset.split_checksum,
    )


def build_compiled_efp_mover(
    arch: ArchitectureSpec,
    dataset: NNDataset,
    eps: float,
    tau: float = 1.0,
    use_control_variates: bool = True,
    noise_on: bool = True,
):
    """Build JIT-compiled particle SGHMC move function (vmap over N particles for Tier 0/1, sequential for Tier 2)."""
    n_train = dataset.n_train
    vmap_ok = arch.dim <= 1_000_000

    @jax.jit
    def _move_single(
        theta_j: jnp.ndarray,
        v_j: jnp.ndarray,
        logz: jnp.ndarray,
        ref_theta_j: jnp.ndarray,
        ref_logz: jnp.ndarray,
        ref_mean_j: jnp.ndarray,
        batch_ids: jnp.ndarray,
        aug_key: jax.Array,
        noise_key: jax.Array,
        precond_D: jnp.ndarray,
        eta: float,
        gamma: float,
        clip_thresh: float,
    ):
        x_c, y_c = prepare_batch_images(dataset, batch_ids, aug_key=aug_key)
        g_cur = adaptive_data_grad_batch(arch, theta_j, x_c, y_c, logz[batch_ids], eps, tau=tau)
        prior_term = arch.prior_grad(theta_j) / jnp.float32(n_train)
        if use_control_variates:
            g_ref = adaptive_data_grad_batch(arch, ref_theta_j, x_c, y_c, ref_logz[batch_ids], eps, tau=tau)
            g_data = (ref_mean_j + (g_cur.astype(jnp.float64) - g_ref.astype(jnp.float64))).astype(theta_j.dtype)
            g_total = prior_term + g_data
        else:
            g_total = prior_term + g_cur

        return sghmc_step_vector(
            theta_j,
            v_j,
            g_total,
            eta=eta,
            gamma=gamma,
            n_train=n_train,
            precond_D=precond_D,
            clip_thresh=clip_thresh,
            rng_key=noise_key,
            noise_on=noise_on,
        )

    @jax.jit
    def _move_all_map(
        bank: jnp.ndarray,
        v_bank: jnp.ndarray,
        logz: jnp.ndarray,
        ref_theta: jnp.ndarray,
        ref_logz: jnp.ndarray,
        ref_mean: jnp.ndarray,
        batch_ids_bank: jnp.ndarray,
        aug_keys_bank: jnp.ndarray,
        noise_keys_bank: jnp.ndarray,
        precond_D: jnp.ndarray,
        eta: float,
        gamma: float,
        clip_thresh: float,
    ):
        def _body(_, inputs):
            th_j, v_j, r_th_j, r_mean_j, b_ids, a_k, n_k = inputs
            return None, _move_single(
                th_j,
                v_j,
                logz,
                r_th_j,
                ref_logz,
                r_mean_j,
                b_ids,
                a_k,
                n_k,
                precond_D,
                eta,
                gamma,
                clip_thresh,
            )

        _, out_tuple = jax.lax.scan(
            _body,
            None,
            (bank, v_bank, ref_theta, ref_mean, batch_ids_bank, aug_keys_bank, noise_keys_bank),
        )
        return out_tuple

    def step_bank_once(
        state: EFPCheckpointState,
    ) -> Tuple[jnp.ndarray, jnp.ndarray]:
        """Advance all N particles by 1 SGHMC move in-place on state and return (was_clipped_vec, dg_norm_vec)."""
        n_particles = state.bank.shape[0]
        n_tr = dataset.n_train
        b_th = state.b_theta

        rng_cache_key = ("step_bank_rng", n_particles, n_tr, b_th)
        if rng_cache_key not in arch._compiled_cache:
            @jax.jit
            def _split_and_sample(kg_arr, ka_arr, kn_arr):
                g_pairs = jax.vmap(jax.random.split)(kg_arr)
                a_pairs = jax.vmap(jax.random.split)(ka_arr)
                n_pairs = jax.vmap(jax.random.split)(kn_arr)
                kg_curr, kg_next = g_pairs[:, 0], g_pairs[:, 1]
                ka_curr, ka_next = a_pairs[:, 0], a_pairs[:, 1]
                kn_curr, kn_next = n_pairs[:, 0], n_pairs[:, 1]
                c_ids_bank = jax.vmap(
                    lambda k: jax.random.choice(k, n_tr, shape=(b_th,), replace=False)
                )(kg_curr)
                return kg_next, ka_next, kn_next, c_ids_bank, ka_curr, kn_curr
            arch._compiled_cache[rng_cache_key] = _split_and_sample

        _split_and_sample = arch._compiled_cache[rng_cache_key]
        kg_next, ka_next, kn_next, batch_ids_bank, aug_keys_bank, noise_keys_bank = _split_and_sample(
            jnp.asarray(state.rng_grad_keys, dtype=jnp.uint32),
            jnp.asarray(state.rng_aug_keys, dtype=jnp.uint32),
            jnp.asarray(state.rng_noise_keys, dtype=jnp.uint32),
        )
        state.rng_grad_keys = kg_next
        state.rng_aug_keys = ka_next
        state.rng_noise_keys = kn_next

        bank_next, v_next, clipped_vec, norm_vec = _move_all_map(
            state.bank,
            state.velocities,
            state.logz,
            state.ref_theta,
            state.ref_logz,
            state.ref_mean,
            batch_ids_bank,
            aug_keys_bank,
            noise_keys_bank,
            state.precond_D,
            state.eta,
            state.gamma,
            state.clip_thresh,
        )

        state.bank = bank_next
        state.velocities = v_next
        state.total_moves_per_particle += 1
        state.moves_since_ref += 1
        return clipped_vec, norm_vec

    return step_bank_once


def perform_outer_efp_iteration(
    arch: ArchitectureSpec,
    dataset: NNDataset,
    state: EFPCheckpointState,
    step_bank_once_fn,
    do_tracking: bool = True,
    use_control_variates: bool = True,
    allow_ref_refresh: bool = True,
) -> Dict[str, Any]:
    """Execute one outer iteration t of Method B (§4.7 lines 228-234):
      1. For inner in 1..r: advance all N particles with z frozen throughout.
      2. If do_tracking: draw fresh B_t of size b_z without replacement after moves, evaluate endpoint features,
         update logz[B_t] via logaddexp, log sign flips and d_t on probe, increment t.
      3. If allow_ref_refresh and moves_since_ref >= ref_refresh_interval: snapshot_reference(), moves_since_ref = 0.
    """
    clip_events = 0
    total_move_calls = 0
    max_dg_norm = 0.0

    for _ in range(state.r_moves):
        clipped_vec, norm_vec = step_bank_once_fn(state)
        clip_events += int(jnp.sum(clipped_vec))
        total_move_calls += int(clipped_vec.shape[0])
        max_dg_norm = max(max_dg_norm, float(jnp.max(norm_vec)))

    d_t_val = 0.0
    coverage, beta_t = compute_local_gain_beta(
        state.outer_step_t, state.b_z, dataset.n_train, state.beta0, state.gain_offset
    )

    if do_tracking:
        trk_cache_key = ("track_rng_sample", dataset.n_train, state.b_z)
        if trk_cache_key not in arch._compiled_cache:
            @jax.jit
            def _sample_track(kt):
                kt_curr, kt_next = jax.random.split(kt)
                k_ids, k_aug = jax.random.split(kt_curr)
                b_ids = jax.random.choice(k_ids, dataset.n_train, shape=(state.b_z,), replace=False)
                return kt_next, k_aug, b_ids
            arch._compiled_cache[trk_cache_key] = _sample_track

        kt_next, k_aug, batch_B = arch._compiled_cache[trk_cache_key](
            jnp.asarray(state.rng_track_key, dtype=jnp.uint32)
        )
        state.rng_track_key = kt_next
        phi_B = evaluate_bank_features_chunked(
            arch,
            dataset,
            state.bank,
            batch_B,
            eps=state.eps,
            aug_key=k_aug if dataset.is_cifar else None,
        )  # (N, b_z)
        mu_hat_B = jnp.mean(phi_B, axis=0)

        old_logz_B = np.asarray(state.logz[batch_B], dtype=np.float64)
        new_logz = block_tracking_update_logz(state.logz, batch_B, mu_hat_B, beta_t)
        new_logz_B = np.asarray(new_logz[batch_B], dtype=np.float64)

        # Track coordinate update sign flips for oscillation index (§3.3)
        b_np = np.asarray(batch_B, dtype=np.int64)
        delta_B = new_logz_B - old_logz_B
        new_sign = np.where(delta_B > 1e-15, 1, np.where(delta_B < -1e-15, -1, 0)).astype(np.int8)
        prev_sign = state.z_prev_sign[b_np]
        flipped = (prev_sign != 0) & (new_sign != 0) & (prev_sign != new_sign)
        nonzero_mask = new_sign != 0
        state.z_sign_flipped[b_np[nonzero_mask]] = flipped[nonzero_mask]
        state.z_prev_sign[b_np[nonzero_mask]] = new_sign[nonzero_mask]

        # Compute d_t on the intersection of B_t and the 4,096-example probe (§3.3)
        probe_set = np.asarray(dataset.probe_4096_ids, dtype=np.int64)
        in_probe_mask = np.isin(b_np, probe_set)
        if np.any(in_probe_mask):
            phi_probe_sub = np.asarray(phi_B, dtype=np.float64)[:, in_probe_mask]
            inv_diff = np.exp(-new_logz_B[in_probe_mask]) - np.exp(-old_logz_B[in_probe_mask])
            per_particle_shift = np.sum(phi_probe_sub * inv_diff[None, :], axis=1)
            d_t_val = float(np.std(per_particle_shift, ddof=1)) if per_particle_shift.size > 1 else 0.0

        state.logz = new_logz
        state.outer_step_t += 1
        state.z_update_counts[b_np] += 1
        state.z_last_update_step[b_np] = state.outer_step_t

    ref_refreshed = False
    if allow_ref_refresh and state.moves_since_ref >= state.ref_refresh_interval:
        if use_control_variates:
            kr_curr, kr_next = jax.random.split(jnp.asarray(state.rng_ref_key, dtype=jnp.uint32))
            state.rng_ref_key = np.array(kr_next, dtype=np.uint32, copy=True)
            ref_state = snapshot_reference(
                arch,
                dataset,
                state.bank,
                state.logz,
                eps=state.eps,
                aug_key=kr_curr,
                tau=state.tau,
                step=state.total_moves_per_particle,
            )
            state.ref_theta = ref_state.ref_theta
            state.ref_logz = ref_state.ref_logz
            state.ref_mean = ref_state.ref_mean
            ref_refreshed = True
        state.moves_since_ref = 0

    return {
        "clip_events": clip_events,
        "total_move_calls": total_move_calls,
        "max_dg_norm": max_dg_norm,
        "coverage": coverage,
        "beta_t": beta_t,
        "d_t": d_t_val,
        "ref_refreshed": ref_refreshed,
    }


def compute_oscillation_index(state: EFPCheckpointState) -> float:
    """Fraction of the 5 % hardest coordinates (lowest z_i) whose successive updates changed sign (§3.3)."""
    logz_np = np.asarray(state.logz, dtype=np.float64)
    k_hard = max(1, int(0.05 * logz_np.size))
    hard_idx = np.argpartition(logz_np, k_hard - 1)[:k_hard]
    eligible = state.z_update_counts[hard_idx] >= 2
    if not np.any(eligible):
        return 0.0
    return float(np.mean(state.z_sign_flipped[hard_idx[eligible]]))


def run_pass_diagnostics(
    arch: ArchitectureSpec,
    dataset: NNDataset,
    state: EFPCheckpointState,
    prev_probe_probs: Optional[np.ndarray],
    pass_idx: int,
    max_d_t_in_pass: float,
    clip_events_in_pass: int,
    moves_in_pass: int,
    use_control_variates: bool = True,
) -> Tuple[Dict[str, Any], np.ndarray]:
    """Run once-per-pass forward-only diagnostics pass (never updates z) and evaluate §6.4 diagnostics."""
    t_diag_start = time.perf_counter()
    n_train = dataset.n_train
    n_particles = state.bank.shape[0]
    all_ids = jnp.arange(n_train, dtype=jnp.int32)
    aug_key = jax.random.PRNGKey(700_000 + pass_idx) if dataset.is_cifar else None

    phi_all = np.asarray(
        evaluate_bank_features_chunked(
            arch, dataset, state.bank, all_ids, eps=state.eps, aug_key=aug_key
        ),
        dtype=np.float64,
    )  # (N, n_train)
    mu_hat_all = np.mean(phi_all, axis=0)
    z_all = np.exp(np.asarray(state.logz, dtype=np.float64))

    # Online residual D_L(hat_mu, z) on all coordinates (§6.4)
    ratio_mu = mu_hat_all / z_all
    online_residual = float(np.mean(ratio_mu - 1.0 - np.log(ratio_mu)))

    # Ratios phi_i(theta_j) / z_i quantiles, max, and top-50 weighted example IDs (§6.4)
    w_all = phi_all / z_all[None, :]  # (N, n_train)
    max_w_per_ex = np.max(w_all, axis=0)
    top50_ids = np.argsort(max_w_per_ex)[-50:][::-1].astype(np.int64).tolist()

    # Responsibilities r_{ij} = phi_i(theta_j) / sum_l phi_i(theta_l) aggregated by member and class (§6.4)
    sum_phi = np.sum(phi_all, axis=0, keepdims=True)
    resp = phi_all / np.maximum(sum_phi, 1e-300)  # (N, n_train)
    y_train_np = np.asarray(dataset.train_labels, dtype=np.int64)
    resp_by_class = np.zeros((n_particles, arch.num_classes), dtype=np.float64)
    for c in range(arch.num_classes):
        c_mask = y_train_np == c
        if np.any(c_mask):
            resp_by_class[:, c] = np.mean(resp[:, c_mask], axis=1)

    # Validation mixture NLL, accuracy, and individual member accuracies (§6.4)
    val_eval = evaluate_predictor_on_split(
        arch, state.bank, dataset.val_images, dataset.val_labels, eps=state.eps
    )
    mem_val_accs = []
    for j in range(n_particles):
        mj = evaluate_predictor_on_split(
            arch, state.bank[j : j + 1], dataset.val_images, dataset.val_labels, eps=state.eps
        )
        mem_val_accs.append(mj["eps_model"]["accuracy"])

    # Probe JSD and D_pred (§6.4)
    probe_stats, curr_probe_probs = compute_probe_disagreement_and_movement(
        arch, dataset, state.bank, prev_probe_probs, eps=state.eps
    )

    # Noise ratio rho_a (§4.5)
    ref_obj = (
        ReferenceState(state.ref_theta, state.ref_logz, state.ref_mean, 0)
        if use_control_variates
        else None
    )
    rho_stats = estimate_noise_ratio_rho(
        arch,
        dataset,
        state.bank,
        state.logz,
        ref_obj,
        eta=state.eta,
        gamma=state.gamma,
        precond_D=state.precond_D,
        b_theta=state.b_theta,
        eps=state.eps,
        rng_key=jax.random.PRNGKey(600_000 + pass_idx),
        tau=state.tau,
    )

    osc_idx = compute_oscillation_index(state)
    ages = state.outer_step_t - state.z_last_update_step

    diag = {
        "pass": pass_idx,
        "outer_step_t": state.outer_step_t,
        "total_moves_per_particle": state.total_moves_per_particle,
        "coverage": float(state.b_z * state.outer_step_t) / float(n_train),
        "beta_t": compute_local_gain_beta(
            state.outer_step_t, state.b_z, n_train, state.beta0, state.gain_offset
        )[1],
        "reference_age_moves": state.moves_since_ref,
        "val_mixture_nll_eps": val_eval["eps_model"]["mixture_nll"],
        "val_mixture_nll_raw": val_eval["raw_model"]["mixture_nll"],
        "val_mixture_acc": val_eval["eps_model"]["accuracy"],
        "val_mixture_ece_eps": val_eval["eps_model"]["ece"],
        "mean_member_val_acc": float(np.mean(mem_val_accs)),
        "min_member_val_acc": float(np.min(mem_val_accs)),
        "member_val_accs": mem_val_accs,
        "online_residual_D_L": online_residual,
        "ratio_p50": float(np.quantile(w_all, 0.50)),
        "ratio_p90": float(np.quantile(w_all, 0.90)),
        "ratio_p99": float(np.quantile(w_all, 0.99)),
        "ratio_p999": float(np.quantile(w_all, 0.999)),
        "ratio_max": float(np.max(w_all)),
        "top50_weighted_ids": top50_ids,
        "pairwise_jsd": probe_stats["pairwise_jsd"],
        "d_pred": probe_stats["d_pred"],
        "rho_median": rho_stats["rho_median"],
        "rho_p90": rho_stats["rho_p90"],
        "rho_p99": rho_stats["rho_p99"],
        "rho_max_layer": rho_stats["rho_max_layer"],
        "clip_rate": float(clip_events_in_pass) / float(max(1, moves_in_pass)),
        "oscillation_index": osc_idx,
        "max_d_t": max_d_t_in_pass,
        "z_update_min_count": int(np.min(state.z_update_counts)),
        "z_update_max_age_steps": int(np.max(ages)),
        "responsibilities_by_class": resp_by_class.tolist(),
        "diag_wall_sec": time.perf_counter() - t_diag_start,
    }
    return diag, curr_probe_probs


def calibrate_pro_efp(
    arch: ArchitectureSpec,
    dataset: NNDataset,
    warm_bank: jnp.ndarray,
    logz0: jnp.ndarray,
    rms_grad: jnp.ndarray,
    eps: float,
    seed: int,
    eta_candidates: Tuple[float, ...] = (0.003, 0.01, 0.03),
    gamma: float = 0.1,
    b_theta: int = 512,
    max_total_passes: int = 5,
    tau: float = 1.0,
    use_control_variates: bool = True,
) -> Dict[str, Any]:
    """Calibrate eta, preconditioner D, and safety clip threshold at frozen z_0 within <= 5 passes (§4.3, §4.6).
    Selects by numerical behaviour, rho, predictive movement D_pred, and validation NLL (never test data).
    """
    n_train = dataset.n_train
    n_particles = warm_bank.shape[0]
    moves_per_pass = math.ceil(float(n_train) / float(min(b_theta, n_train)))

    # Warm-start validation metrics & layer norms for gate comparison (§4.6)
    warm_val = evaluate_predictor_on_split(
        arch, warm_bank, dataset.val_images, dataset.val_labels, eps=eps
    )
    warm_val_nll = warm_val["eps_model"]["mixture_nll"]
    warm_mem_accs = [
        evaluate_predictor_on_split(
            arch, warm_bank[j : j + 1], dataset.val_images, dataset.val_labels, eps=eps
        )["eps_model"]["accuracy"]
        for j in range(n_particles)
    ]
    warm_mean_mem_acc = float(np.mean(warm_mem_accs))
    warm_layer_norms = arch.layer_norms(warm_bank)
    _, warm_probe_probs = compute_probe_disagreement_and_movement(
        arch, dataset, warm_bank, None, eps=eps
    )

    # Precompute initial reference snapshot once at warm start
    root_init = jax.random.PRNGKey(1_000_000 * int(seed) + 42)
    _, _, _, _, k_ref_init = jax.random.split(root_init, 5)
    k_ref_step_init, _ = jax.random.split(k_ref_init)
    init_ref_st = (
        snapshot_reference(
            arch, dataset, warm_bank, logz0, eps=eps, aug_key=k_ref_step_init, tau=tau, step=0
        )
        if use_control_variates
        else None
    )

    # Start with D = I (§4.3)
    d_identity = jnp.ones((arch.dim,), dtype=jnp.float32)
    step_fn = build_compiled_efp_mover(
        arch, dataset, eps=eps, tau=tau, use_control_variates=use_control_variates
    )

    passes_used = 0
    candidate_records = []

    def _try_candidates(
        precond_D: jnp.ndarray,
        d_label: str,
        etas: Tuple[float, ...],
        stop_on_instability: bool = True,
    ):
        nonlocal passes_used
        for eta_cand in etas:
            if passes_used >= max_total_passes:
                break
            st = init_efp_state(
                arch,
                dataset,
                warm_bank,
                logz0,
                beta0=0.1,
                eta=eta_cand,
                gamma=gamma,
                precond_D=precond_D,
                clip_thresh=1e6,
                eps=eps,
                seed=seed,
                tau=tau,
                b_theta=b_theta,
                use_control_variates=use_control_variates,
                initial_ref_state=init_ref_st,
            )
            observed_norms = []
            # Run 1 pass at frozen z_0 and record trajectory ||D * hat_g|| norms (§4.3)
            for m_idx in range(moves_per_pass):
                _, norm_vec = step_fn(st)
                observed_norms.append(np.asarray(norm_vec, dtype=np.float64))
                # Do not refresh on the very last move before measuring end-of-interval rho_a (§4.5)
                if m_idx < moves_per_pass - 1 and st.moves_since_ref >= st.ref_refresh_interval:
                    if use_control_variates:
                        kr_c, kr_n = jax.random.split(jnp.asarray(st.rng_ref_key, dtype=jnp.uint32))
                        st.rng_ref_key = np.asarray(kr_n, dtype=np.uint32)
                        rs = snapshot_reference(
                            arch, dataset, st.bank, st.logz, eps=eps, aug_key=kr_c, tau=tau
                        )
                        st.ref_theta, st.ref_logz, st.ref_mean = rs.ref_theta, rs.ref_logz, rs.ref_mean
                    st.moves_since_ref = 0
            passes_used += 1

            all_norms = np.concatenate(observed_norms, axis=0)
            # §4.3: Set clip_thresh at 99.9th percentile of norms measured in calibration (with 1.5x guard so steady-state clip rate < 1%)
            clip_thresh = float(np.quantile(all_norms, 0.999) * 1.5)
            clip_rate = float(np.mean(all_norms > clip_thresh))

            val_eval = evaluate_predictor_on_split(
                arch, st.bank, dataset.val_images, dataset.val_labels, eps=eps
            )
            val_nll = val_eval["eps_model"]["mixture_nll"]
            mem_accs = [
                evaluate_predictor_on_split(
                    arch, st.bank[j : j + 1], dataset.val_images, dataset.val_labels, eps=eps
                )["eps_model"]["accuracy"]
                for j in range(n_particles)
            ]
            mean_mem_acc = float(np.mean(mem_accs))
            curr_norms = arch.layer_norms(st.bank)
            norm_ratios = [
                curr_norms[k] / max(warm_layer_norms[k], 1e-12) for k in warm_layer_norms
            ]
            min_norm_ratio = float(min(norm_ratios))
            max_norm_ratio = float(max(norm_ratios))

            probe_stats, _ = compute_probe_disagreement_and_movement(
                arch, dataset, st.bank, warm_probe_probs, eps=eps
            )
            ref_obj = (
                ReferenceState(st.ref_theta, st.ref_logz, st.ref_mean, 0)
                if use_control_variates
                else None
            )
            rho_stats = estimate_noise_ratio_rho(
                arch,
                dataset,
                st.bank,
                st.logz,
                ref_obj,
                eta=eta_cand,
                gamma=gamma,
                precond_D=precond_D,
                b_theta=b_theta,
                eps=eps,
                rng_key=jax.random.PRNGKey(400_000 + passes_used),
                tau=tau,
            )

            # §4.6 Gates:
            gate_mem_acc = (warm_mean_mem_acc - mean_mem_acc) <= 0.03
            gate_val_nll = (val_nll - warm_val_nll) <= 0.02
            gate_norms = (min_norm_ratio >= 0.8) and (max_norm_ratio <= 1.3)
            gate_clip = clip_rate < 0.01
            gate_movement = probe_stats["d_pred"] > 1e-6
            gate_rho = rho_stats["rho_max_layer"] <= 2.0
            passed_all = (
                gate_mem_acc
                and gate_val_nll
                and gate_norms
                and gate_clip
                and gate_movement
                and gate_rho
            )

            candidate_records.append(
                {
                    "eta": eta_cand,
                    "precond_type": d_label,
                    "precond_D": precond_D,
                    "clip_thresh": clip_thresh,
                    "val_nll": val_nll,
                    "warm_val_nll": warm_val_nll,
                    "mean_member_val_acc": mean_mem_acc,
                    "warm_mean_member_val_acc": warm_mean_mem_acc,
                    "min_norm_ratio": min_norm_ratio,
                    "max_norm_ratio": max_norm_ratio,
                    "clip_rate": clip_rate,
                    "d_pred": probe_stats["d_pred"],
                    "rho_median": rho_stats["rho_median"],
                    "rho_max_layer": rho_stats["rho_max_layer"],
                    "passed_all": passed_all,
                }
            )
            # §4.6: Stop increasing eta early if this step size already violates norm/NLL/rho stability gates
            if stop_on_instability and (not gate_norms or not gate_val_nll or not gate_rho):
                break

    tau_scale = float(tau) if float(tau) < 1.0 else 1.0
    scaled_candidates = tuple(round(float(e) * tau_scale, 8) for e in sorted(eta_candidates))
    _try_candidates(d_identity, "identity", scaled_candidates)
    passing = [r for r in candidate_records if r["passed_all"]]

    if not passing and passes_used < max_total_passes:
        # §4.6: "If no candidate passes: lower eta, check D"
        min_tried = min(scaled_candidates)
        fallback_eta = round(0.001 * tau_scale, 8)
        if min_tried > fallback_eta:
            _try_candidates(d_identity, "identity", (fallback_eta,), stop_on_instability=False)
            passing = [r for r in candidate_records if r["passed_all"]]

    if not passing and passes_used < max_total_passes:
        # §4.3 & §4.6: Check frozen layerwise D_a propto 1/RMS
        d_layer = arch.build_layerwise_preconditioner(rms_grad)
        _try_candidates(
            d_layer,
            "layerwise_rms",
            (round(0.001 * tau_scale, 8), round(0.003 * tau_scale, 8)),
            stop_on_instability=True,
        )
        passing = [r for r in candidate_records if r["passed_all"]]

    if passing:
        # Select candidate with best validation NLL among those passing all gates
        best = min(passing, key=lambda r: r["val_nll"])
    else:
        # Fallback to smallest eta candidate with lowest val_nll
        best = min(candidate_records, key=lambda r: r["val_nll"])

    return {
        "selected_eta": best["eta"],
        "selected_precond_type": best["precond_type"],
        "selected_precond_D": best["precond_D"],
        "selected_clip_thresh": best["clip_thresh"],
        "calibration_passes_used": passes_used,
        "candidates": [
            {k: v for k, v in r.items() if k != "precond_D"} for r in candidate_records
        ],
    }


@dataclass
class ProEFPRunResult:
    """Output of a complete Method B (PrO-EFP) run (main + final frozen-z phases)."""

    final_bank: jnp.ndarray              # shape (N, k), primary predictor
    retained_checkpoints: jnp.ndarray    # shape (5, N, k), secondary 5N temporal average predictor
    logz_T: jnp.ndarray                  # shape (n,), final coordinate vector
    nu_max_hat: float
    beta0: float
    selected_eta: float
    selected_precond_type: str
    clip_thresh: float
    pass_diagnostics: List[Dict[str, Any]]
    final_phase_drift: Dict[str, Any]
    alarm_events: List[Dict[str, Any]]
    compute_accounting: Dict[str, Any]
    final_state: EFPCheckpointState


def run_pro_efp(
    arch: ArchitectureSpec,
    dataset: NNDataset,
    warm_bank: jnp.ndarray,
    rms_grad: jnp.ndarray,
    eps: float,
    seed: int,
    main_passes: int,
    final_passes: int = 10,
    final_discard: int = 5,
    eta_override: Optional[float] = None,
    precond_D_override: Optional[jnp.ndarray] = None,
    clip_thresh_override: Optional[float] = None,
    gamma: float = 0.1,
    b_theta: int = 512,
    b_z: int = 2048,
    r_moves: int = 2,
    ref_refresh_interval: int = 108,
    tau: float = 1.0,
    use_control_variates: bool = True,
    noise_on: bool = True,
    checkpoint_dir: Optional[Path] = None,
) -> ProEFPRunResult:
    """Execute complete Method B (PrO-EFP):
      1. Compute logz_0 from one full forward pass on warm_bank.
      2. Estimate stiffness nu_max_hat and beta0 on 4,096-example probe.
      3. Calibrate (eta, D, clip_thresh) at frozen z_0 (unless overridden).
      4. Run main phase (main_passes * M moves per particle) with block tracking and alarm monitoring.
      5. Freeze logz_T and run final phase (final_passes passes, discard first 5, retain 5N checkpoints).
    """
    t_start = time.perf_counter()
    n_train = dataset.n_train
    n_particles = warm_bank.shape[0]
    b_th = min(b_theta, n_train)
    b_trk = min(b_z, n_train)
    moves_per_pass = math.ceil(float(n_train) / float(b_th))
    outer_steps_per_pass = max(1, math.ceil(float(moves_per_pass) / float(r_moves)))

    # Step 1 & 2: Initial logz_0 and stiffness cap beta_0 (§3.3, §3.4, §4.7)
    logz0 = compute_initial_logz0(arch, dataset, warm_bank, eps=eps, seed=seed)
    nu_max_hat, beta0 = estimate_stiffness_nu_max_and_beta0(
        arch, dataset, warm_bank, logz0, eps=eps, tau=tau
    )

    # Step 3: Calibration at frozen z_0 (§4.6)
    if eta_override is not None and precond_D_override is not None and clip_thresh_override is not None:
        sel_eta = float(eta_override)
        sel_D = precond_D_override
        sel_clip = float(clip_thresh_override)
        sel_d_type = "override"
        cal_passes = 0
        cal_summary = {}
    else:
        cal_res = calibrate_pro_efp(
            arch,
            dataset,
            warm_bank,
            logz0,
            rms_grad,
            eps=eps,
            seed=seed,
            gamma=gamma,
            b_theta=b_th,
            tau=tau,
            use_control_variates=use_control_variates,
        )
        sel_eta = float(eta_override) if eta_override is not None else cal_res["selected_eta"]
        sel_D = precond_D_override if precond_D_override is not None else cal_res["selected_precond_D"]
        sel_clip = (
            float(clip_thresh_override)
            if clip_thresh_override is not None
            else cal_res["selected_clip_thresh"]
        )
        sel_d_type = cal_res["selected_precond_type"]
        cal_passes = cal_res["calibration_passes_used"]
        cal_summary = {k: v for k, v in cal_res.items() if k != "selected_precond_D"}

    # Step 4: Initialize main phase state from warm_bank and logz_0
    state = init_efp_state(
        arch,
        dataset,
        warm_bank,
        logz0,
        beta0=beta0,
        eta=sel_eta,
        gamma=gamma,
        precond_D=sel_D,
        clip_thresh=sel_clip,
        eps=eps,
        seed=seed,
        tau=tau,
        b_theta=b_th,
        b_z=b_trk,
        r_moves=r_moves,
        ref_refresh_interval=ref_refresh_interval,
        use_control_variates=use_control_variates,
    )
    step_bank_once_fn = build_compiled_efp_mover(
        arch, dataset, eps=eps, tau=tau, use_control_variates=use_control_variates, noise_on=noise_on
    )

    _, prev_probe_probs = compute_probe_disagreement_and_movement(
        arch, dataset, state.bank, None, eps=eps
    )

    pass_diagnostics = []
    alarm_events = []
    consec_osc_alarms = 0
    ref_refresh_count = 1 if use_control_variates else 0
    tracking_passes_equiv = 0.0

    for p_idx in range(1, main_passes + 1):
        max_dt_pass = 0.0
        clips_pass = 0
        calls_pass = 0
        for s_idx in range(outer_steps_per_pass):
            is_last_step = s_idx == (outer_steps_per_pass - 1)
            step_info = perform_outer_efp_iteration(
                arch,
                dataset,
                state,
                step_bank_once_fn,
                do_tracking=True,
                use_control_variates=use_control_variates,
                allow_ref_refresh=not is_last_step,
            )
            max_dt_pass = max(max_dt_pass, step_info["d_t"])
            clips_pass += step_info["clip_events"]
            calls_pass += step_info["total_move_calls"]
            tracking_passes_equiv += float(state.b_z) / float(n_train)
            if step_info["ref_refreshed"]:
                ref_refresh_count += 1

        # Evaluate pass diagnostics at the end of the reference interval before refreshing (§4.5, §6.4)
        diag, prev_probe_probs = run_pass_diagnostics(
            arch,
            dataset,
            state,
            prev_probe_probs,
            pass_idx=p_idx,
            max_d_t_in_pass=max_dt_pass,
            clip_events_in_pass=clips_pass,
            moves_in_pass=calls_pass,
            use_control_variates=use_control_variates,
        )
        pass_diagnostics.append(diag)

        if state.moves_since_ref >= state.ref_refresh_interval:
            if use_control_variates:
                kr_curr, kr_next = jax.random.split(jnp.asarray(state.rng_ref_key, dtype=jnp.uint32))
                state.rng_ref_key = np.array(kr_next, dtype=np.uint32, copy=True)
                ref_state = snapshot_reference(
                    arch,
                    dataset,
                    state.bank,
                    state.logz,
                    eps=state.eps,
                    aug_key=kr_curr,
                    tau=state.tau,
                    step=state.total_moves_per_particle,
                )
                state.ref_theta = ref_state.ref_theta
                state.ref_logz = ref_state.ref_logz
                state.ref_mean = ref_state.ref_mean
                ref_refresh_count += 1
            state.moves_since_ref = 0

        # Check §3.3 alarms: oscillation index > 0.3 for two consecutive passes OR d_t > 1.0
        if diag["oscillation_index"] > 0.3:
            consec_osc_alarms += 1
        else:
            consec_osc_alarms = 0

        if consec_osc_alarms >= 2 or diag["max_d_t"] > 1.0:
            reason = "oscillation_index" if consec_osc_alarms >= 2 else "d_t"
            if state.gain_offset < 40.0:
                state.gain_offset = 40.0
                action = "gain_offset_20_to_40"
            else:
                state.beta0 = 0.5 * state.beta0
                action = f"halve_beta0_to_{state.beta0:.5f}"
            alarm_events.append({"pass": p_idx, "reason": reason, "action": action})
            consec_osc_alarms = 0

        if checkpoint_dir is not None and (p_idx == main_passes or p_idx % 10 == 0):
            state.save(checkpoint_dir / f"efp_main_pass_{p_idx}.npz")

    logz_T = jnp.array(state.logz, copy=True, dtype=jnp.float64)

    # Step 5: Final frozen-z sampling phase (§3.5, §4.7)
    retained_list = []
    final_val_nlls = []
    final_d_preds = []

    for f_pass in range(1, final_passes + 1):
        for _ in range(outer_steps_per_pass):
            step_info = perform_outer_efp_iteration(
                arch,
                dataset,
                state,
                step_bank_once_fn,
                do_tracking=False,  # z is frozen at logz_T!
                use_control_variates=use_control_variates,
            )
            if step_info["ref_refreshed"]:
                ref_refresh_count += 1

        probe_st, prev_probe_probs = compute_probe_disagreement_and_movement(
            arch, dataset, state.bank, prev_probe_probs, eps=eps
        )
        if f_pass > final_discard:
            retained_list.append(jnp.array(state.bank, copy=True))
            v_ev = evaluate_predictor_on_split(
                arch, state.bank, dataset.val_images, dataset.val_labels, eps=eps
            )
            final_val_nlls.append(v_ev["eps_model"]["mixture_nll"])
            final_d_preds.append(probe_st["d_pred"])

    retained_checkpoints = jnp.stack(retained_list, axis=0)  # (5, N, k)
    wall_time = time.perf_counter() - t_start

    # Compute accounting (§6.2)
    mult_cv = 2.0 if use_control_variates else 1.0
    move_grad_passes = (
        mult_cv * float(state.total_moves_per_particle * state.b_theta) / float(n_train)
    )
    total_grad_passes_per_particle = move_grad_passes + float(ref_refresh_count)

    compute_accounting = {
        "total_moves_per_particle": state.total_moves_per_particle,
        "outer_tracking_updates": state.outer_step_t,
        "reference_refreshes": ref_refresh_count,
        "calibration_passes": cal_passes,
        "move_gradient_passes_per_particle": move_grad_passes,
        "total_gradient_pass_equivalents_per_particle": total_grad_passes_per_particle,
        "tracking_forward_passes_per_particle": tracking_passes_equiv,
        "diagnostic_forward_passes_per_particle": float(main_passes + 1),
        "wall_time_sec": wall_time,
        "calibration_summary": cal_summary,
    }

    final_phase_drift = {
        "retained_pass_val_nlls": final_val_nlls,
        "retained_val_nll_drift": (
            float(final_val_nlls[-1] - final_val_nlls[0]) if len(final_val_nlls) >= 2 else 0.0
        ),
        "retained_mean_d_pred": float(np.mean(final_d_preds)) if final_d_preds else 0.0,
    }

    return ProEFPRunResult(
        final_bank=jnp.array(state.bank, copy=True),
        retained_checkpoints=retained_checkpoints,
        logz_T=logz_T,
        nu_max_hat=nu_max_hat,
        beta0=beta0,
        selected_eta=sel_eta,
        selected_precond_type=sel_d_type,
        clip_thresh=sel_clip,
        pass_diagnostics=pass_diagnostics,
        final_phase_drift=final_phase_drift,
        alarm_events=alarm_events,
        compute_accounting=compute_accounting,
        final_state=state,
    )


# ---------------------------------------------------------------------------
# Method C: PrO Joint SGHMC on Theta^N (§6)
# ---------------------------------------------------------------------------

def run_pro_joint_sghmc(
    arch: ArchitectureSpec,
    dataset: NNDataset,
    warm_bank: jnp.ndarray,
    eta: float,
    precond_D: jnp.ndarray,
    clip_thresh: float,
    eps: float,
    seed: int,
    main_passes: int,
    final_passes: int = 10,
    final_discard: int = 5,
    gamma: float = 0.1,
    b_theta: int = 512,
    tau: float = 1.0,
    noise_on: bool = True,
) -> Dict[str, Any]:
    """Run Method C (joint PrO-SGHMC on Theta^N, §6.3) using the same (eta, gamma, D, clip_thresh) as Method B."""
    t_start = time.perf_counter()
    n_train = dataset.n_train
    n_particles = warm_bank.shape[0]
    b_th = min(b_theta, n_train)
    moves_per_pass = math.ceil(float(n_train) / float(b_th))

    bank = jnp.array(warm_bank, copy=True, dtype=jnp.float32)
    v_bank = jnp.zeros_like(bank)

    root = jax.random.PRNGKey(2_000_000 * int(seed) + 99)
    total_passes = main_passes + final_passes
    retained_list = []
    pass_logs = []
    global_move = 0

    @jax.jit
    def _compiled_c_step(th_bank, vel_bank, move_idx):
        k_move = jax.random.fold_in(root, move_idx)
        k_batch, k_aug, k_noise_root = jax.random.split(k_move, 3)
        c_ids = jax.random.choice(k_batch, n_train, shape=(b_th,), replace=False)
        noise_keys = jax.random.split(k_noise_root, n_particles)
        return joint_pro_sghmc_step(
            arch,
            dataset,
            th_bank,
            vel_bank,
            c_ids,
            k_aug if dataset.is_cifar else None,
            noise_keys,
            eta=eta,
            gamma=gamma,
            precond_D=precond_D,
            clip_thresh=clip_thresh,
            eps=eps,
            tau=tau,
            noise_on=noise_on,
        )

    for p_idx in range(1, total_passes + 1):
        clips_pass = 0
        calls_pass = 0
        for _ in range(moves_per_pass):
            bank, v_bank, cl_vec, _, _ = _compiled_c_step(
                bank, v_bank, jnp.asarray(global_move, dtype=jnp.int32)
            )
            clips_pass += int(jnp.sum(cl_vec))
            calls_pass += int(cl_vec.shape[0])
            global_move += 1

        val_ev = evaluate_predictor_on_split(
            arch, bank, dataset.val_images, dataset.val_labels, eps=eps
        )
        pass_logs.append(
            {
                "pass": p_idx,
                "val_mixture_nll_eps": val_ev["eps_model"]["mixture_nll"],
                "val_mixture_acc": val_ev["eps_model"]["accuracy"],
                "clip_rate": float(clips_pass) / float(max(1, calls_pass)),
            }
        )
        if p_idx > main_passes + final_discard:
            retained_list.append(jnp.array(bank, copy=True))

    retained_checkpoints = jnp.stack(retained_list, axis=0)  # (5, N, k)
    # §6.3: "report instead the pooled-trajectory mixture NLL on train"
    train_ev = evaluate_predictor_on_split(
        arch, retained_checkpoints, dataset.train_images, dataset.train_labels, eps=eps
    )
    wall_time = time.perf_counter() - t_start
    grad_passes = float(global_move * b_th) / float(n_train)

    return {
        "final_bank": bank,
        "retained_checkpoints": retained_checkpoints,
        "pass_logs": pass_logs,
        "pooled_train_mixture_nll_eps": train_ev["eps_model"]["mixture_nll"],
        "compute_accounting": {
            "total_moves_per_particle": global_move,
            "total_gradient_pass_equivalents_per_particle": grad_passes,
            "extra_no_grad_forward_passes_per_particle": grad_passes,
            "wall_time_sec": wall_time,
        },
    }


# ---------------------------------------------------------------------------
# Handoff §1–8: Two-Stream Raw Log-Score PrO-EFP Trainer, State & Checkpointing
# ---------------------------------------------------------------------------

SCHEMA_VERSION_TWO_STREAM = "two_stream_raw_log_score_v1"


class NonFiniteUpdateError(RuntimeError):
    """Raised when a particle or tracker update produces nonfinite values (§8 Recoverable failures)."""

    def __init__(self, message: str, diagnostic_info: Dict[str, Any]):
        super().__init__(message)
        self.diagnostic_info = diagnostic_info


def sample_saved_cold_prior_bank(
    arch: ArchitectureSpec,
    n_particles: int = 8,
    seed: int = 11,
    save_path: Optional[Path] = None,
) -> Tuple[jnp.ndarray, str]:
    """Draw N independent prior particles once from Pi for seed and optionally persist/load them (§5 Cold).
    Returns (prior_bank, sha256_hex).
    """
    if save_path is not None and save_path.exists():
        d = np.load(save_path, allow_pickle=False)
        arr = np.asarray(d["prior_bank"], dtype=np.float32)
        if arr.shape != (n_particles, arch.dim) or not np.all(np.isfinite(arr)):
            raise ValueError(f"Invalid cached prior bank at {save_path}: shape={arr.shape}")
        h = hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()
        return jnp.asarray(arr, dtype=jnp.float32), h

    member_list = []
    for m in range(n_particles):
        k_m = jax.random.PRNGKey(10_000 * int(seed) + int(m) + 1)
        member_list.append(arch.sample_prior(k_m, 1, dtype=jnp.float32)[0])
    bank_jnp = jnp.stack(member_list, axis=0)
    arr = np.asarray(bank_jnp, dtype=np.float32)
    h = hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = save_path.with_suffix(".tmp.npz")
        np.savez(tmp, prior_bank=arr, seed=np.int64(seed), sha256=np.array(h))
        os.replace(tmp, save_path)
    return bank_jnp, h


def train_deep_ensemble_host(
    arch: ArchitectureSpec,
    train_source: HostArrayBatchSource,
    cal_x: np.ndarray,
    cal_y: np.ndarray,
    n_particles: int = 8,
    epochs: int = 30,
    seed: int = 11,
    lr0: float = 0.05,
    lr_min: float = 0.0005,
    batch_size: int = 128,
    momentum: float = 0.9,
    init_members: Optional[jnp.ndarray] = None,
    init_velocities: Optional[jnp.ndarray] = None,
    cal_split_name: str = "cal_1024",
    cal_split_hash: str = "",
) -> Dict[str, Any]:
    """Train N independent Deep Ensemble members from saved initial tensors using host batches (§5 Warm).
    Selects per-member checkpoints on the 1,024-example calibration split (cal_1024), preserving
    curve_1928 and heldout_2048 completely untouched by checkpoint selection.
    """
    t0 = time.perf_counter()
    n_train = int(train_source.n_rows)
    steps_per_epoch = n_train // int(batch_size)
    total_steps = max(1, int(epochs) * steps_per_epoch)
    lr_min_ratio = float(lr_min) / float(lr0)

    if init_members is None:
        thetas, init_hash = sample_saved_cold_prior_bank(arch, n_particles=n_particles, seed=seed)
    else:
        thetas = jnp.array(init_members, copy=True, dtype=jnp.float32)
        init_hash = hashlib.sha256(np.ascontiguousarray(np.asarray(thetas)).tobytes()).hexdigest()

    if init_velocities is None:
        velocities = jnp.zeros_like(thetas)
    else:
        velocities = jnp.array(init_velocities, copy=True, dtype=jnp.float32)

    @jax.jit
    def _step_all_members(th_bank, vel_bank, x_bank_b, y_bank_b, step_idx):
        cosine_frac = 0.5 * (1.0 + jnp.cos(jnp.pi * step_idx.astype(jnp.float32) / float(total_steps)))
        lr_t = jnp.float32(lr0) * (jnp.float32(lr_min_ratio) + jnp.float32(1.0 - lr_min_ratio) * cosine_frac)

        def _one_member(th, vel, xb, yb):
            g = jax.grad(_de_member_loss, argnums=1)(arch, th, xb, yb, n_train, 0.0)
            vel_next = jnp.float32(momentum) * vel + g
            th_next = th - lr_t * vel_next
            return th_next, vel_next

        return jax.vmap(_one_member)(th_bank, vel_bank, x_bank_b, y_bank_b)

    best_thetas = np.asarray(thetas, dtype=np.float32).copy()
    best_cal_nlls = np.full((n_particles,), np.inf, dtype=np.float64)
    best_cal_accs = np.zeros((n_particles,), dtype=np.float64)
    selected_epochs = np.zeros((n_particles,), dtype=np.int32)
    history: List[Dict[str, Any]] = []

    rngs = [np.random.default_rng(100_000 * int(seed) + 1_000 * int(m) + 7) for m in range(n_particles)]
    global_step = 0

    for epoch in range(1, int(epochs) + 1):
        perms = np.stack(
            [
                rngs[m].permutation(n_train)[: steps_per_epoch * batch_size].astype(np.int64)
                for m in range(n_particles)
            ],
            axis=0,
        ).reshape(n_particles, steps_per_epoch, batch_size)

        for s_idx in range(steps_per_epoch):
            idx_step = perms[:, s_idx, :].reshape(-1)
            x_flat, y_flat = train_source.get_batch_by_indices(idx_step)
            x_b = jnp.asarray(
                x_flat.reshape((n_particles, batch_size) + train_source.image_shape), dtype=jnp.float32
            )
            y_b = jnp.asarray(y_flat.reshape((n_particles, batch_size)), dtype=jnp.int32)
            thetas, velocities = _step_all_members(
                thetas, velocities, x_b, y_b, jnp.int32(global_step)
            )
            global_step += 1

        cal_ev = stream_evaluate_bank_raw_log_score(arch, thetas, cal_x, cal_y, chunk_size=512)
        mem_nlls = np.asarray(cal_ev["member_nlls"], dtype=np.float64)
        mem_accs = np.asarray(cal_ev["member_accs"], dtype=np.float64)

        for m in range(n_particles):
            if mem_nlls[m] < best_cal_nlls[m]:
                best_cal_nlls[m] = float(mem_nlls[m])
                best_cal_accs[m] = float(mem_accs[m])
                best_thetas[m] = np.asarray(thetas[m], dtype=np.float32)
                selected_epochs[m] = int(epoch)

        history.append(
            {
                "epoch": int(epoch),
                "cal_mixture_nll": float(cal_ev["mixture_nll"]),
                "cal_mixture_acc": float(cal_ev["mixture_acc"]),
                "mean_member_cal_nll": float(np.mean(mem_nlls)),
                "mean_member_cal_acc": float(np.mean(mem_accs)),
                "best_mean_member_cal_nll": float(np.mean(best_cal_nlls)),
            }
        )

    jax.block_until_ready(thetas)
    wall_sec = time.perf_counter() - t0
    selected_jnp = jnp.asarray(best_thetas, dtype=jnp.float32)
    selected_hash = hashlib.sha256(np.ascontiguousarray(best_thetas).tobytes()).hexdigest()

    return {
        "selected_members": selected_jnp,
        "selected_members_sha256": selected_hash,
        "init_members_sha256": init_hash,
        "selected_epochs": selected_epochs.tolist(),
        "best_cal_nlls": best_cal_nlls.tolist(),
        "best_cal_accs": best_cal_accs.tolist(),
        "final_epoch_members": thetas,
        "final_velocities": velocities,
        "selection_split": cal_split_name,
        "selection_split_hash": cal_split_hash,
        "config": {
            "epochs": int(epochs),
            "batch_size": int(batch_size),
            "lr0": float(lr0),
            "lr_min": float(lr_min),
            "momentum": float(momentum),
            "seed": int(seed),
            "n_particles": int(n_particles),
            "n_train": n_train,
        },
        "compute_accounting": {
            "epochs": int(epochs),
            "steps_per_epoch": int(steps_per_epoch),
            "updates_per_particle": int(global_step),
            "total_optimizer_updates": int(global_step * n_particles),
            "examples_processed_per_particle": int(global_step * batch_size),
            "examples_processed_total": int(global_step * batch_size * n_particles),
            "live_backward_passes": int(global_step * n_particles),
            "selection_eval_forwards": int(epochs * n_particles * cal_x.shape[0]),
            "gradient_pass_equivalents_per_particle": float(global_step * batch_size) / float(n_train),
            "wall_time_sec": wall_sec,
        },
        "history": history,
    }


@dataclass
class TwoStreamConfig:
    """Configuration for the two-stream raw log-score PrO-EFP trainer (§1–5)."""

    schema_version: str = SCHEMA_VERSION_TWO_STREAM
    n_particles: int = 8
    n_train: int = 55_000
    c_d: float = 2345.21
    eta: float = 0.0003
    gamma: float = 0.1
    b_theta: int = 512
    b_z: int = 512
    r_moves: int = 2
    s_fit_steps: int = 1
    alpha: float = 1.0 - (2.0 ** (-1.0 / 108.0))
    tracker_lr: float = 0.1
    tracker_opt_type: str = "sgd"
    microbatch_size: Optional[int] = None
    noise_on: bool = True
    seed: int = 11
    start_type: str = "cold"
    stage_id: str = "coupled"
    experiment_id: str = "fmnist_seed11_cold"
    parent_checkpoint_id: str = "none"
    split_checksum: str = ""

    @property
    def b_factor(self) -> float:
        return compute_b_factor(self.c_d, self.n_train)

    @property
    def moves_per_pass(self) -> int:
        return max(1, math.ceil(float(self.n_train) / float(self.b_theta)))

    @property
    def rounds_per_pass(self) -> int:
        return max(1, math.ceil(float(self.moves_per_pass) / float(self.r_moves)))

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def config_hash(self) -> str:
        # Hash core mathematical & algorithmic settings so incompatible configs cannot cross-load
        core = {
            "schema_version": self.schema_version,
            "n_particles": self.n_particles,
            "n_train": self.n_train,
            "c_d": round(float(self.c_d), 8),
            "gamma": round(float(self.gamma), 8),
            "b_theta": self.b_theta,
            "b_z": self.b_z,
            "r_moves": self.r_moves,
            "tracker_opt_type": self.tracker_opt_type,
        }
        payload = json.dumps(core, sort_keys=True).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()


@dataclass
class TwoStreamCheckpointState:
    """Dataset-size-independent persistent learner state for two-stream raw log-score PrO-EFP (§5, §7).
    Contains ZERO length-n arrays. Prevents cross-loading old dense-tracker caches by schema and config hash.
    """

    schema_version: str
    bank: jnp.ndarray                     # (N, dim) float32
    velocities: jnp.ndarray               # (N, dim) float32
    tracker_params: jnp.ndarray           # (tracker_dim,) float32
    tracker_opt_state: jnp.ndarray        # (0,) or (tracker_dim,) float32
    precond_D: jnp.ndarray                # (dim,) float32
    rng_particle_data_keys: np.ndarray    # (N, 2) uint32
    rng_particle_noise_keys: np.ndarray   # (N, 2) uint32
    rng_tracker_data_key: np.ndarray      # (2,) uint32
    rng_init_key: np.ndarray              # (2,) uint32
    rng_audit_key: np.ndarray             # (2,) uint32
    particle_loader_positions: np.ndarray # (N,) int64
    tracker_loader_position: int
    round_t: int
    total_moves_per_particle: int
    tracker_updates: int
    examples_processed_particles: int
    examples_processed_tracker: int
    live_backward_passes: int
    tracker_backward_passes: int
    extra_tracker_forwards: int
    diagnostic_forwards: int
    eta: float
    gamma: float
    alpha: float
    tracker_lr: float
    c_d: float
    n_train: int
    b_theta: int
    b_z: int
    r_moves: int
    s_fit_steps: int
    config_json: str
    config_hash: str
    split_checksum: str
    stage_id: str
    experiment_id: str
    parent_checkpoint_id: str

    def validate(
        self,
        expected_config_hash: Optional[str] = None,
        expected_split_checksum: Optional[str] = None,
    ) -> None:
        if self.schema_version != SCHEMA_VERSION_TWO_STREAM:
            raise ValueError(
                f"Incompatible checkpoint schema '{self.schema_version}'; expected '{SCHEMA_VERSION_TWO_STREAM}'"
            )
        if expected_config_hash is not None and self.config_hash != expected_config_hash:
            raise ValueError(
                f"Config hash mismatch: checkpoint has {self.config_hash}, expected {expected_config_hash}"
            )
        if expected_split_checksum is not None and self.split_checksum != expected_split_checksum:
            raise ValueError(
                f"Split checksum mismatch: checkpoint has {self.split_checksum}, expected {expected_split_checksum}"
            )
        for name, arr in [
            ("bank", self.bank),
            ("velocities", self.velocities),
            ("tracker_params", self.tracker_params),
            ("precond_D", self.precond_D),
        ]:
            a_np = np.asarray(arr)
            if not np.all(np.isfinite(a_np)):
                raise ValueError(f"Non-finite values in checkpoint array '{name}'")

    def _to_npz_dict(self) -> Dict[str, Any]:
        return {
            "schema_version": np.array(self.schema_version),
            "bank": np.asarray(self.bank, dtype=np.float32),
            "velocities": np.asarray(self.velocities, dtype=np.float32),
            "tracker_params": np.asarray(self.tracker_params, dtype=np.float32),
            "tracker_opt_state": np.asarray(self.tracker_opt_state, dtype=np.float32),
            "precond_D": np.asarray(self.precond_D, dtype=np.float32),
            "rng_particle_data_keys": np.asarray(self.rng_particle_data_keys, dtype=np.uint32),
            "rng_particle_noise_keys": np.asarray(self.rng_particle_noise_keys, dtype=np.uint32),
            "rng_tracker_data_key": np.asarray(self.rng_tracker_data_key, dtype=np.uint32),
            "rng_init_key": np.asarray(self.rng_init_key, dtype=np.uint32),
            "rng_audit_key": np.asarray(self.rng_audit_key, dtype=np.uint32),
            "particle_loader_positions": np.asarray(self.particle_loader_positions, dtype=np.int64),
            "tracker_loader_position": np.int64(self.tracker_loader_position),
            "round_t": np.int64(self.round_t),
            "total_moves_per_particle": np.int64(self.total_moves_per_particle),
            "tracker_updates": np.int64(self.tracker_updates),
            "examples_processed_particles": np.int64(self.examples_processed_particles),
            "examples_processed_tracker": np.int64(self.examples_processed_tracker),
            "live_backward_passes": np.int64(self.live_backward_passes),
            "tracker_backward_passes": np.int64(self.tracker_backward_passes),
            "extra_tracker_forwards": np.int64(self.extra_tracker_forwards),
            "diagnostic_forwards": np.int64(self.diagnostic_forwards),
            "eta": np.float64(self.eta),
            "gamma": np.float64(self.gamma),
            "alpha": np.float64(self.alpha),
            "tracker_lr": np.float64(self.tracker_lr),
            "c_d": np.float64(self.c_d),
            "n_train": np.int64(self.n_train),
            "b_theta": np.int64(self.b_theta),
            "b_z": np.int64(self.b_z),
            "r_moves": np.int64(self.r_moves),
            "s_fit_steps": np.int64(self.s_fit_steps),
            "config_json": np.array(self.config_json),
            "config_hash": np.array(self.config_hash),
            "split_checksum": np.array(self.split_checksum),
            "stage_id": np.array(self.stage_id),
            "experiment_id": np.array(self.experiment_id),
            "parent_checkpoint_id": np.array(self.parent_checkpoint_id),
        }

    def save_atomic(self, path: Path, keep_previous: bool = True) -> Path:
        """Write temporary checkpoint, validate it by loading back, rotate previous valid checkpoint,
        and atomically publish (§5 Run state).
        """
        self.validate()
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = path.with_name(path.stem + ".tmp.npz")
        np.savez(tmp_path, **self._to_npz_dict())

        # Validate written temporary checkpoint before publishing
        loaded = self.__class__.load(
            tmp_path,
            expected_config_hash=self.config_hash,
            expected_split_checksum=self.split_checksum,
        )
        loaded.validate()

        if keep_previous and path.exists():
            prev_path = path.with_name(path.stem + "_prev.npz")
            try:
                os.replace(path, prev_path)
            except OSError:
                pass
        os.replace(tmp_path, path)
        return path

    @classmethod
    def load(
        cls,
        path: Path,
        expected_config_hash: Optional[str] = None,
        expected_split_checksum: Optional[str] = None,
    ) -> "TwoStreamCheckpointState":
        d = np.load(Path(path), allow_pickle=False)
        if "logz" in d or "ref_logz" in d or "z_update_counts" in d:
            raise ValueError(
                f"Refusing to cross-load legacy dense-tracker checkpoint '{path}' into TwoStreamCheckpointState (§5)"
            )
        if "schema_version" not in d:
            raise ValueError(f"Missing schema_version in checkpoint '{path}'")

        st = cls(
            schema_version=str(d["schema_version"]),
            bank=jnp.asarray(d["bank"], dtype=jnp.float32),
            velocities=jnp.asarray(d["velocities"], dtype=jnp.float32),
            tracker_params=jnp.asarray(d["tracker_params"], dtype=jnp.float32),
            tracker_opt_state=jnp.asarray(d["tracker_opt_state"], dtype=jnp.float32),
            precond_D=jnp.asarray(d["precond_D"], dtype=jnp.float32),
            rng_particle_data_keys=np.array(d["rng_particle_data_keys"], dtype=np.uint32, copy=True),
            rng_particle_noise_keys=np.array(d["rng_particle_noise_keys"], dtype=np.uint32, copy=True),
            rng_tracker_data_key=np.array(d["rng_tracker_data_key"], dtype=np.uint32, copy=True),
            rng_init_key=np.array(d["rng_init_key"], dtype=np.uint32, copy=True),
            rng_audit_key=np.array(d["rng_audit_key"], dtype=np.uint32, copy=True),
            particle_loader_positions=np.array(d["particle_loader_positions"], dtype=np.int64, copy=True),
            tracker_loader_position=int(d["tracker_loader_position"]),
            round_t=int(d["round_t"]),
            total_moves_per_particle=int(d["total_moves_per_particle"]),
            tracker_updates=int(d["tracker_updates"]),
            examples_processed_particles=int(d["examples_processed_particles"]),
            examples_processed_tracker=int(d["examples_processed_tracker"]),
            live_backward_passes=int(d["live_backward_passes"]),
            tracker_backward_passes=int(d["tracker_backward_passes"]),
            extra_tracker_forwards=int(d["extra_tracker_forwards"]),
            diagnostic_forwards=int(d["diagnostic_forwards"]),
            eta=float(d["eta"]),
            gamma=float(d["gamma"]),
            alpha=float(d["alpha"]),
            tracker_lr=float(d["tracker_lr"]),
            c_d=float(d["c_d"]),
            n_train=int(d["n_train"]),
            b_theta=int(d["b_theta"]),
            b_z=int(d["b_z"]),
            r_moves=int(d["r_moves"]),
            s_fit_steps=int(d["s_fit_steps"]),
            config_json=str(d["config_json"]),
            config_hash=str(d["config_hash"]),
            split_checksum=str(d["split_checksum"]),
            stage_id=str(d["stage_id"]),
            experiment_id=str(d["experiment_id"]),
            parent_checkpoint_id=str(d["parent_checkpoint_id"]),
        )
        st.validate(
            expected_config_hash=expected_config_hash,
            expected_split_checksum=expected_split_checksum,
        )
        return st

    def inventory_arrays(self) -> Dict[str, Any]:
        """Inventory persistent learner arrays, shapes, dtypes, and byte counts (§7 Gate 2)."""
        d = self._to_npz_dict()
        items = {}
        total_bytes = 0
        for k, v in d.items():
            arr = np.asarray(v)
            b = int(arr.nbytes)
            total_bytes += b
            items[k] = {"shape": list(arr.shape), "dtype": str(arr.dtype), "nbytes": b}
        return {"total_nbytes": total_bytes, "arrays": items}


@dataclass
class TwoStreamAuditState:
    """Bounded 256-point diagnostic audit state persisted separately for exact continuation (§4, §5, §7)."""

    log_z_audit_256: np.ndarray        # (256,) float64
    prev_support_256: np.ndarray       # (N, 256) bool
    prev_log_m_256: np.ndarray         # (256,) float64
    hard_mask_256: np.ndarray          # (256,) bool
    hard_cohort_defined: bool
    round_t: int
    informative_rounds: int
    pooled_dot_ha: float
    pooled_dot_aa: float
    pooled_dot_diff: float
    history: List[Dict[str, Any]]

    def save_atomic(self, path: Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = path.with_name(path.stem + ".tmp.npz")
        np.savez(
            tmp_path,
            log_z_audit_256=np.asarray(self.log_z_audit_256, dtype=np.float64),
            prev_support_256=np.asarray(self.prev_support_256, dtype=np.bool_),
            prev_log_m_256=np.asarray(self.prev_log_m_256, dtype=np.float64),
            hard_mask_256=np.asarray(self.hard_mask_256, dtype=np.bool_),
            hard_cohort_defined=np.bool_(self.hard_cohort_defined),
            round_t=np.int64(self.round_t),
            informative_rounds=np.int64(self.informative_rounds),
            pooled_dot_ha=np.float64(self.pooled_dot_ha),
            pooled_dot_aa=np.float64(self.pooled_dot_aa),
            pooled_dot_diff=np.float64(self.pooled_dot_diff),
            history_json=np.array(json.dumps(self.history)),
        )
        _ = self.__class__.load(tmp_path)
        if path.exists():
            prev_path = path.with_name(path.stem + "_prev.npz")
            try:
                os.replace(path, prev_path)
            except OSError:
                pass
        os.replace(tmp_path, path)
        return path

    @classmethod
    def load(cls, path: Path) -> "TwoStreamAuditState":
        d = np.load(Path(path), allow_pickle=False)
        return cls(
            log_z_audit_256=np.array(d["log_z_audit_256"], dtype=np.float64, copy=True),
            prev_support_256=np.array(d["prev_support_256"], dtype=np.bool_, copy=True),
            prev_log_m_256=np.array(d["prev_log_m_256"], dtype=np.float64, copy=True),
            hard_mask_256=np.array(d["hard_mask_256"], dtype=np.bool_, copy=True),
            hard_cohort_defined=bool(d["hard_cohort_defined"]),
            round_t=int(d["round_t"]),
            informative_rounds=int(d["informative_rounds"]),
            pooled_dot_ha=float(d["pooled_dot_ha"]),
            pooled_dot_aa=float(d["pooled_dot_aa"]),
            pooled_dot_diff=float(d["pooled_dot_diff"]),
            history=json.loads(str(d["history_json"])),
        )

    def pooled_projection_metrics(self) -> Dict[str, Any]:
        if self.pooled_dot_aa <= 1e-24:
            return {
                "informative_rounds": self.informative_rounds,
                "resolved": False,
                "pooled_progress": 0.0,
                "pooled_rel_residual_sq": 0.0,
                "pooled_rel_residual": 0.0,
                "passed": False,
            }
        prog = self.pooled_dot_ha / self.pooled_dot_aa
        rel_sq = self.pooled_dot_diff / self.pooled_dot_aa
        rel = math.sqrt(max(rel_sq, 0.0))
        passed = (0.5 <= prog <= 1.5) and (rel_sq < 1.0)
        return {
            "informative_rounds": self.informative_rounds,
            "resolved": True,
            "pooled_progress": float(prog),
            "pooled_rel_residual_sq": float(rel_sq),
            "pooled_rel_residual": float(rel),
            "passed": bool(passed),
        }


def init_two_stream_state(
    arch: ArchitectureSpec,
    tracker_arch: ArchitectureSpec,
    config: TwoStreamConfig,
    init_bank: jnp.ndarray,
    init_tracker_params: jnp.ndarray,
    loader: TwoStreamBatchLoader,
    precond_D: Optional[jnp.ndarray] = None,
) -> TwoStreamCheckpointState:
    """Initialize dataset-size-independent TwoStreamCheckpointState and synchronize with loader (§3, §5)."""
    n_particles = int(init_bank.shape[0])
    if precond_D is None:
        precond_D = arch.build_prior_variance_preconditioner(dtype=jnp.float32)

    root = jax.random.PRNGKey(4_000_000 * int(config.seed) + 31)
    k_noise_root, k_init, k_audit = jax.random.split(root, 3)
    noise_keys = np.array(jax.random.split(k_noise_root, n_particles), dtype=np.uint32, copy=True)

    l_state = loader.get_state()
    return TwoStreamCheckpointState(
        schema_version=config.schema_version,
        bank=jnp.array(init_bank, copy=True, dtype=jnp.float32),
        velocities=jnp.zeros_like(init_bank, dtype=jnp.float32),
        tracker_params=jnp.array(init_tracker_params, copy=True, dtype=jnp.float32),
        tracker_opt_state=jnp.zeros((0,), dtype=jnp.float32),
        precond_D=jnp.array(precond_D, copy=True, dtype=jnp.float32),
        rng_particle_data_keys=l_state["particle_data_keys"],
        rng_particle_noise_keys=noise_keys,
        rng_tracker_data_key=l_state["tracker_data_key"],
        rng_init_key=np.array(k_init, dtype=np.uint32, copy=True),
        rng_audit_key=np.array(k_audit, dtype=np.uint32, copy=True),
        particle_loader_positions=l_state["particle_positions"],
        tracker_loader_position=int(l_state["tracker_position"]),
        round_t=0,
        total_moves_per_particle=0,
        tracker_updates=0,
        examples_processed_particles=0,
        examples_processed_tracker=0,
        live_backward_passes=0,
        tracker_backward_passes=0,
        extra_tracker_forwards=0,
        diagnostic_forwards=0,
        eta=float(config.eta),
        gamma=float(config.gamma),
        alpha=float(config.alpha),
        tracker_lr=float(config.tracker_lr),
        c_d=float(config.c_d),
        n_train=int(config.n_train),
        b_theta=int(config.b_theta),
        b_z=int(config.b_z),
        r_moves=int(config.r_moves),
        s_fit_steps=int(config.s_fit_steps),
        config_json=json.dumps(config.to_dict(), sort_keys=True),
        config_hash=config.config_hash(),
        split_checksum=config.split_checksum,
        stage_id=config.stage_id,
        experiment_id=config.experiment_id,
        parent_checkpoint_id=config.parent_checkpoint_id,
    )


def init_two_stream_audit_state(
    arch: ArchitectureSpec,
    tracker_arch: ArchitectureSpec,
    bank0: jnp.ndarray,
    psi0: jnp.ndarray,
    x_256: np.ndarray,
    y_256: np.ndarray,
    start_type: str = "cold",
) -> TwoStreamAuditState:
    """Initialize the bounded 256-point audit reference z^a_0 (§4, §5, §7).
    - For cold start: population prior predictive q_0 = 1/K = 0.1 ties all examples;
      the fixed cold hard cohort is defined at the end of the first coupled pass.
    - For warm start: z^a_0 is the initial warm ensemble's exact arithmetic predictive mean,
      and warm hard IDs are the lowest decile under the initial warm ensemble.
    """
    log_p_members, log_m0, _ = compute_labelled_log_probs_bank_and_tracker(
        arch, tracker_arch, bank0, psi0, x_256, y_256, chunk_size=256
    )
    p_members0 = np.exp(log_p_members)
    support0 = p_members0 > 0.5

    if start_type == "cold":
        log_z0 = np.full((x_256.shape[0],), -math.log(float(arch.num_classes)), dtype=np.float64)
        decile = float(np.quantile(log_m0, 0.10))
        hard_mask = log_m0 <= decile
        hard_defined = False
    else:
        log_z0 = log_m0.copy()
        decile = float(np.quantile(log_z0, 0.10))
        hard_mask = log_z0 <= decile
        hard_defined = True

    return TwoStreamAuditState(
        log_z_audit_256=log_z0,
        prev_support_256=support0,
        prev_log_m_256=log_m0,
        hard_mask_256=hard_mask,
        hard_cohort_defined=hard_defined,
        round_t=0,
        informative_rounds=0,
        pooled_dot_ha=0.0,
        pooled_dot_aa=0.0,
        pooled_dot_diff=0.0,
        history=[],
    )


def build_compiled_two_stream_kernels(
    arch: ArchitectureSpec,
    tracker_arch: ArchitectureSpec,
    n_train: int,
    c_d: float,
    gamma: float = 0.1,
    noise_on: bool = True,
    microbatch_size: Optional[int] = None,
) -> Dict[str, Any]:
    """Compile pure two-stream particle-move and tracker-fit kernels (§2, §3, §4, §7).
    These JIT functions take batch tensors (x, y) explicitly and NEVER close over any dataset
    or length-n array.
    """
    b_factor = compute_b_factor(c_d, n_train)

    @jax.jit
    def move_particles_step(
        bank: jnp.ndarray,
        velocities: jnp.ndarray,
        psi_frozen: jnp.ndarray,
        precond_D: jnp.ndarray,
        x_particles: jnp.ndarray,
        y_particles: jnp.ndarray,
        noise_keys: jnp.ndarray,
        eta: float | jnp.ndarray,
    ):
        """Advance all N particles by one move using frozen tracker psi_frozen and per-particle batches."""
        eta_f = jnp.asarray(eta, dtype=bank.dtype)

        def _one_particle(th_j, v_j, x_j, y_j, nk_j):
            k_use, k_next = jax.random.split(nk_j)
            log_q_j = jax.lax.stop_gradient(
                raw_labelled_log_probs_batch(tracker_arch, psi_frozen, x_j, y_j)
            )
            log_p_j = raw_labelled_log_probs_batch(arch, th_j, x_j, y_j)
            g_prior = arch.prior_grad(th_j) / jnp.asarray(float(n_train), dtype=th_j.dtype)
            g_data = raw_particle_data_grad_batch(
                arch, th_j, x_j, y_j, log_q_j, b_factor=b_factor, microbatch_size=microbatch_size
            )
            g_total = g_prior + g_data
            th_next, v_next, dg_norm = raw_sghmc_step_vector(
                th_j,
                v_j,
                g_total,
                eta=eta_f,
                gamma=gamma,
                n_train=n_train,
                precond_D=precond_D,
                rng_key=k_use,
                noise_on=noise_on,
            )
            d_vec = precond_D.astype(th_j.dtype)
            prior_drift_norm = jnp.linalg.norm(eta_f * d_vec * g_prior)
            data_drift_norm = jnp.linalg.norm(eta_f * d_vec * g_data)
            log_range = jnp.array(
                [jnp.min(log_p_j), jnp.max(log_p_j), jnp.min(log_q_j), jnp.max(log_q_j)],
                dtype=jnp.float32,
            )
            return th_next, v_next, k_next, dg_norm, prior_drift_norm, data_drift_norm, log_range

        if microbatch_size is not None:
            def _scan_body(_, inp):
                th_j, v_j, x_j, y_j, nk_j = inp
                return None, _one_particle(th_j, v_j, x_j, y_j, nk_j)
            _, outs = jax.lax.scan(_scan_body, None, (bank, velocities, x_particles, y_particles, noise_keys))
            return outs
        return jax.vmap(_one_particle)(bank, velocities, x_particles, y_particles, noise_keys)

    @jax.jit
    def tracker_target_and_fit_step(
        bank_endpoint: jnp.ndarray,
        psi_frozen: jnp.ndarray,
        psi_cand: jnp.ndarray,
        opt_state: jnp.ndarray,
        x_z: jnp.ndarray,
        y_z: jnp.ndarray,
        alpha_t: float | jnp.ndarray,
        tracker_lr: float | jnp.ndarray,
    ):
        """Evaluate frozen target T_t from (psi_frozen, bank_endpoint) on B_z and take one tracker SGD step."""
        log_q_old = jax.lax.stop_gradient(raw_labelled_log_probs_batch(tracker_arch, psi_frozen, x_z, y_z))
        log_p_members = jax.lax.stop_gradient(
            jax.vmap(lambda th: raw_labelled_log_probs_batch(arch, th, x_z, y_z))(bank_endpoint)
        )
        log_m_endpoint = compute_endpoint_log_mean(log_p_members)
        log_T = compute_tracker_log_target(log_q_old, log_m_endpoint, alpha_t)

        loss_val, grad_psi = tracker_batch_loss_and_grad(
            tracker_arch, psi_cand, x_z, y_z, log_T, microbatch_size=microbatch_size
        )
        lr_f = jnp.asarray(tracker_lr, dtype=psi_cand.dtype)
        psi_next = psi_cand - lr_f * grad_psi
        grad_norm = jnp.linalg.norm(grad_psi)
        return psi_next, opt_state, loss_val, grad_norm, log_T, log_q_old, log_m_endpoint

    return {
        "move_particles_step": move_particles_step,
        "tracker_target_and_fit_step": tracker_target_and_fit_step,
        "b_factor": b_factor,
    }


def _replay_particle_move_float64(
    arch: ArchitectureSpec,
    tracker_arch: ArchitectureSpec,
    bank: jnp.ndarray,
    velocities: jnp.ndarray,
    psi_frozen: jnp.ndarray,
    precond_D: jnp.ndarray,
    x_particles: jnp.ndarray,
    y_particles: jnp.ndarray,
    noise_keys: jnp.ndarray,
    eta: float,
    gamma: float,
    n_train: int,
    c_d: float,
    noise_on: bool = True,
) -> Dict[str, Any]:
    """Replay a failing particle move in float64 to distinguish genuine float32 overflow from a bug (§2, §8)."""
    b_factor = compute_b_factor(c_d, n_train)
    bank64 = bank.astype(jnp.float64)
    vel64 = velocities.astype(jnp.float64)
    psi64 = psi_frozen.astype(jnp.float64)
    d64 = precond_D.astype(jnp.float64)
    x64 = x_particles.astype(jnp.float64)

    n_particles = int(bank.shape[0])
    finite_in_f64 = True
    max_ratio_f64 = 0.0
    min_log_p_f64 = 0.0
    min_log_q_f64 = 0.0

    for j in range(n_particles):
        k_use, _ = jax.random.split(noise_keys[j])
        lq = raw_labelled_log_probs_batch(tracker_arch, psi64, x64[j], y_particles[j])
        lp = raw_labelled_log_probs_batch(arch, bank64[j], x64[j], y_particles[j])
        min_log_p_f64 = min(min_log_p_f64, float(jnp.min(lp)))
        min_log_q_f64 = min(min_log_q_f64, float(jnp.min(lq)))
        max_ratio_f64 = max(max_ratio_f64, float(jnp.max(jnp.exp(lp - lq))))
        g_j = raw_particle_full_grad_batch(arch, bank64[j], x64[j], y_particles[j], lq, n_train, b_factor)
        th_next, v_next, _ = raw_sghmc_step_vector(
            bank64[j], vel64[j], g_j, eta=eta, gamma=gamma, n_train=n_train, precond_D=d64, rng_key=k_use, noise_on=noise_on
        )
        if not (bool(jnp.all(jnp.isfinite(th_next))) and bool(jnp.all(jnp.isfinite(v_next)))):
            finite_in_f64 = False

    return {
        "finite_in_float64": finite_in_f64,
        "classification": "float32_ratio_overflow" if finite_in_f64 else "nonfinite_in_float64",
        "max_ratio_float64": max_ratio_f64,
        "min_log_p_float64": min_log_p_f64,
        "min_log_q_float64": min_log_q_f64,
    }


def perform_two_stream_round(
    arch: ArchitectureSpec,
    tracker_arch: ArchitectureSpec,
    state: TwoStreamCheckpointState,
    loader: TwoStreamBatchLoader,
    kernels: Dict[str, Any],
    audit_state: Optional[TwoStreamAuditState] = None,
    x_256: Optional[np.ndarray] = None,
    y_256: Optional[np.ndarray] = None,
    run_audit: bool = True,
    failure_dump_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Execute one complete two-minibatch outer round (§3 steps 1–5):
      1. Freeze old predictor q_t = q_{psi_t}.
      2. Move each live particle r times with fresh B_theta per move, keeping q_t fixed.
      3. Draw fresh B_z after the moves, evaluate q_t and endpoint bank, form T_t.
      4. Fit only the tracker for s steps (drawing fresh B_z per step against the same q_t & endpoint bank;
         skip entirely if alpha_t == 0).
      5. Publish q_{t+1} = q_{psi_{t+1}} after the round completes.
      6. Optionally evaluate bounded 256-point audit diagnostics without mutating learner state.
    """
    n_particles = int(state.bank.shape[0])
    move_fn = kernels["move_particles_step"]
    fit_fn = kernels["tracker_target_and_fit_step"]

    # Step 1: Freeze old predictor q_t = q_{psi_t}
    psi_frozen = jnp.array(state.tracker_params, copy=True)

    prior_drift_norms = []
    data_drift_norms = []
    total_dg_norms = []
    min_log_p = 0.0
    max_log_p = -1e9
    min_log_q = 0.0
    max_log_q = -1e9

    # Step 2: Move the particles r times with q_t fixed throughout
    for move_idx in range(state.r_moves):
        x_p_np, y_p_np = loader.sample_particle_batches(state.b_theta)
        x_p = jnp.asarray(x_p_np, dtype=jnp.float32)
        y_p = jnp.asarray(y_p_np, dtype=jnp.int32)
        nk_jnp = jnp.asarray(state.rng_particle_noise_keys, dtype=jnp.uint32)

        bank_next, vel_next, nk_next, dg_norm, p_norm, d_norm, log_range = move_fn(
            state.bank,
            state.velocities,
            psi_frozen,
            state.precond_D,
            x_p,
            y_p,
            nk_jnp,
            state.eta,
        )

        lr_np = np.asarray(log_range, dtype=np.float64)  # (N, 4)
        min_log_p = min(min_log_p, float(np.min(lr_np[:, 0])))
        max_log_p = max(max_log_p, float(np.max(lr_np[:, 1])))
        min_log_q = min(min_log_q, float(np.min(lr_np[:, 2])))
        max_log_q = max(max_log_q, float(np.max(lr_np[:, 3])))

        if not (bool(jnp.all(jnp.isfinite(bank_next))) and bool(jnp.all(jnp.isfinite(vel_next)))):
            replay_info = _replay_particle_move_float64(
                arch,
                tracker_arch,
                state.bank,
                state.velocities,
                psi_frozen,
                state.precond_D,
                x_p,
                y_p,
                nk_jnp,
                eta=state.eta,
                gamma=state.gamma,
                n_train=state.n_train,
                c_d=state.c_d,
            )
            diag_err = {
                "round_t": state.round_t,
                "move_in_round": move_idx,
                "log_p_range": [min_log_p, max_log_p],
                "log_q_range": [min_log_q, max_log_q],
                "replay_float64": replay_info,
            }
            if failure_dump_dir is not None:
                failure_dump_dir.mkdir(parents=True, exist_ok=True)
                state.save_atomic(failure_dump_dir / f"pre_step_fail_round{state.round_t}.npz", keep_previous=False)
                with open(failure_dump_dir / f"fail_diag_round{state.round_t}.json", "w", encoding="utf-8") as f:
                    json.dump(diag_err, f, indent=2)
            raise NonFiniteUpdateError(
                f"Non-finite particle update at round {state.round_t}, move {move_idx}: {diag_err}",
                diag_err,
            )

        state.bank = bank_next
        state.velocities = vel_next
        state.rng_particle_noise_keys = np.array(nk_next, dtype=np.uint32, copy=True)
        state.total_moves_per_particle += 1
        state.examples_processed_particles += n_particles * state.b_theta
        state.live_backward_passes += n_particles
        state.extra_tracker_forwards += n_particles * state.b_theta

        prior_drift_norms.append(float(jnp.mean(p_norm)))
        data_drift_norms.append(float(jnp.mean(d_norm)))
        total_dg_norms.append(float(jnp.mean(dg_norm)))

    # Freeze endpoint bank theta^+_1, ..., theta^+_N
    bank_endpoint = state.bank

    # Steps 3 & 4: Draw tracker data AFTER the moves and fit only the tracker
    tracker_losses = []
    tracker_grad_norms = []
    if state.alpha <= 0.0 or state.s_fit_steps <= 0:
        # §3 step 4: "At alpha_t = 0 skip the tracker optimizer entirely"
        psi_published = psi_frozen
    else:
        psi_cand = psi_frozen
        opt_state = state.tracker_opt_state
        for fit_idx in range(state.s_fit_steps):
            x_z_np, y_z_np = loader.sample_tracker_batch(state.b_z)
            x_z = jnp.asarray(x_z_np, dtype=jnp.float32)
            y_z = jnp.asarray(y_z_np, dtype=jnp.int32)

            psi_next, opt_state, loss_val, grad_norm, _, lq_z, lm_z = fit_fn(
                bank_endpoint,
                psi_frozen,
                psi_cand,
                opt_state,
                x_z,
                y_z,
                state.alpha,
                state.tracker_lr,
            )
            if not bool(jnp.all(jnp.isfinite(psi_next))):
                diag_err = {
                    "round_t": state.round_t,
                    "fit_step": fit_idx,
                    "log_q_z_range": [float(jnp.min(lq_z)), float(jnp.max(lq_z))],
                    "log_m_z_range": [float(jnp.min(lm_z)), float(jnp.max(lm_z))],
                }
                if failure_dump_dir is not None:
                    failure_dump_dir.mkdir(parents=True, exist_ok=True)
                    state.save_atomic(failure_dump_dir / f"pre_tracker_fail_round{state.round_t}.npz", keep_previous=False)
                raise NonFiniteUpdateError(
                    f"Non-finite tracker update at round {state.round_t}: {diag_err}",
                    diag_err,
                )
            psi_cand = psi_next
            state.tracker_opt_state = opt_state
            state.tracker_updates += 1
            state.examples_processed_tracker += state.b_z
            state.tracker_backward_passes += 1
            state.extra_tracker_forwards += (n_particles + 1) * state.b_z
            tracker_losses.append(float(loss_val))
            tracker_grad_norms.append(float(grad_norm))
        psi_published = psi_cand

    # Step 5: Publish the new predictor q_{t+1}
    state.tracker_params = psi_published
    l_st = loader.get_state()
    state.rng_particle_data_keys = l_st["particle_data_keys"]
    state.particle_loader_positions = l_st["particle_positions"]
    state.rng_tracker_data_key = l_st["tracker_data_key"]
    state.tracker_loader_position = int(l_st["tracker_position"])
    state.round_t += 1

    # Step 6: Optional bounded 256-point audit evaluation (never mutates learner state)
    audit_summary = None
    if run_audit and audit_state is not None and x_256 is not None and y_256 is not None:
        audit_out = evaluate_audit_subset_256(
            arch=arch,
            tracker_arch=tracker_arch,
            bank_endpoint=bank_endpoint,
            psi_old=psi_frozen,
            psi_new=psi_published,
            x_256=x_256,
            y_256=y_256,
            log_z_audit_old=audit_state.log_z_audit_256,
            prev_support_256=audit_state.prev_support_256,
            prev_log_m_256=audit_state.prev_log_m_256,
            alpha_t=state.alpha,
            hard_mask_256=audit_state.hard_mask_256,
        )
        audit_state.log_z_audit_256 = audit_out["log_z_audit_new"]
        audit_state.prev_support_256 = audit_out["curr_support_256"]
        audit_state.prev_log_m_256 = audit_out["curr_log_m_256"]
        audit_state.round_t = state.round_t

        rounds_per_pass = max(1, math.ceil(math.ceil(float(state.n_train) / float(state.b_theta)) / float(state.r_moves)))
        if (not audit_state.hard_cohort_defined) and state.round_t >= rounds_per_pass:
            # §7: "define the fixed cold hard cohort at the end of the first coupled pass using its live-bank mean, then follow it prospectively"
            curr_lm = audit_out["curr_log_m_256"]
            dec = float(np.quantile(curr_lm, 0.10))
            audit_state.hard_mask_256 = curr_lm <= dec
            audit_state.hard_cohort_defined = True

        s_dict = audit_out["summary"]
        s_dict["round_t"] = state.round_t
        s_dict["total_moves_per_particle"] = state.total_moves_per_particle
        s_dict["prior_drift_norm"] = float(np.mean(prior_drift_norms))
        s_dict["data_drift_norm"] = float(np.mean(data_drift_norms))
        s_dict["tracker_loss"] = float(np.mean(tracker_losses)) if tracker_losses else 0.0
        if s_dict["is_informative"] and state.alpha > 0.0:
            audit_state.informative_rounds += 1
            audit_state.pooled_dot_ha += s_dict["dot_ha"]
            audit_state.pooled_dot_aa += s_dict["dot_aa"]
            audit_state.pooled_dot_diff += s_dict["dot_diff"]
        audit_state.history.append(s_dict)
        audit_summary = s_dict
        # Count diagnostic forwards separately on audit_state / return dict, leaving learner state untouched!

    return {
        "round_t": state.round_t,
        "total_moves_per_particle": state.total_moves_per_particle,
        "prior_drift_norm": float(np.mean(prior_drift_norms)),
        "data_drift_norm": float(np.mean(data_drift_norms)),
        "total_dg_norm": float(np.mean(total_dg_norms)),
        "tracker_loss": float(np.mean(tracker_losses)) if tracker_losses else 0.0,
        "tracker_grad_norm": float(np.mean(tracker_grad_norms)) if tracker_grad_norms else 0.0,
        "log_p_range": [min_log_p, max_log_p],
        "log_q_range": [min_log_q, max_log_q],
        "audit_summary": audit_summary,
    }


def initialize_warm_tracker(
    arch: ArchitectureSpec,
    tracker_arch: ArchitectureSpec,
    warm_bank: jnp.ndarray,
    train_source: HostArrayBatchSource,
    cal_x: np.ndarray,
    cal_y: np.ndarray,
    heldout_x: np.ndarray,
    heldout_y: np.ndarray,
    tracker_lr: float = 0.05,
    b_z: int = 512,
    max_passes: int = 4,
    seed: int = 11,
) -> Dict[str, Any]:
    """Warm tracker initialization (§5):
      - Copy prespecified warm member 0 into the separate tracker as starting guess.
      - Freeze the entire ensemble and use its arithmetic predictive mean as regression target
        on independent training batches (alpha = 1).
      - Evaluate relative denominator error on disjoint calibration examples (cal_1024), including hard tail.
      - Start with up to 1 train-set equivalent of warm tracker examples; if calibration error is improving,
        allow up to 3 more (4 total). Save best calibration checkpoint and count the work.
      - Evaluate the Section 7 ratio gate on heldout_2048 once at the selected checkpoint.
    """
    t0 = time.perf_counter()
    n_train = int(train_source.n_rows)
    steps_per_pass = max(1, math.ceil(float(n_train) / float(b_z)))

    # Precompute frozen warm ensemble arithmetic log-mean on cal_1024 and heldout_2048
    psi_init = jnp.array(warm_bank[0], copy=True, dtype=jnp.float32)
    _, log_m_cal, log_q0_cal = compute_labelled_log_probs_bank_and_tracker(
        arch, tracker_arch, warm_bank, psi_init, cal_x, cal_y, chunk_size=512
    )
    _, log_m_held, _ = compute_labelled_log_probs_bank_and_tracker(
        arch, tracker_arch, warm_bank, psi_init, heldout_x, heldout_y, chunk_size=512
    )

    init_cal_gate = evaluate_heldout_ratio_gate(log_m_cal, log_q0_cal)
    init_cal_loss = float(np.mean(np.expm1(log_m_cal - log_q0_cal) - (log_m_cal - log_q0_cal)))

    kernels = build_compiled_two_stream_kernels(
        arch=arch,
        tracker_arch=tracker_arch,
        n_train=n_train,
        c_d=2345.21,
        gamma=0.1,
    )
    fit_fn = kernels["tracker_target_and_fit_step"]

    rng_key = jax.random.PRNGKey(7_000_000 * int(seed) + 53)
    psi_curr = psi_init
    opt_state = jnp.zeros((0,), dtype=jnp.float32)

    best_psi = psi_init
    best_cal_loss = init_cal_loss
    best_cal_gate = init_cal_gate
    best_step = 0
    pass_records = [
        {
            "pass": 0,
            "step": 0,
            "cal_kl_loss": init_cal_loss,
            "cal_frac_in_band_all": init_cal_gate["frac_in_band_all"],
            "cal_frac_in_band_low_decile": init_cal_gate["frac_in_band_low_decile"],
        }
    ]

    total_steps_run = 0
    prev_pass_best_loss = init_cal_loss
    eval_interval = max(1, steps_per_pass // 4)
    total_max_steps = max(1, int(max_passes) * steps_per_pass)
    curr_base_lr = float(tracker_lr)

    for p_idx in range(1, int(max_passes) + 1):
        pass_improved = False
        for s_in_pass in range(1, steps_per_pass + 1):
            rng_key, k_use = jax.random.split(rng_key)
            idx_z = np.asarray(
                jax.random.randint(k_use, shape=(int(b_z),), minval=0, maxval=n_train, dtype=jnp.int32),
                dtype=np.int64,
            )
            x_z_np, y_z_np = train_source.get_batch_by_indices(idx_z)
            x_z = jnp.asarray(x_z_np, dtype=jnp.float32)
            y_z = jnp.asarray(y_z_np, dtype=jnp.int32)

            cosine_frac = 0.5 * (1.0 + math.cos(math.pi * float(total_steps_run) / float(total_max_steps)))
            step_lr = curr_base_lr * (0.1 + 0.9 * cosine_frac)

            psi_curr, opt_state, _, _, _, _, _ = fit_fn(
                warm_bank,
                psi_curr,
                psi_curr,
                opt_state,
                x_z,
                y_z,
                1.0,  # alpha = 1: target is exact arithmetic mean of warm ensemble
                step_lr,
            )
            total_steps_run += 1

            if s_in_pass % eval_interval == 0 or s_in_pass == steps_per_pass:
                _, _, log_q_cal = compute_labelled_log_probs_bank_and_tracker(
                    arch, tracker_arch, warm_bank, psi_curr, cal_x, cal_y, chunk_size=512
                )
                cal_loss = float(np.mean(np.expm1(log_m_cal - log_q_cal) - (log_m_cal - log_q_cal)))
                cal_gate = evaluate_heldout_ratio_gate(log_m_cal, log_q_cal)
                if cal_loss < best_cal_loss:
                    best_cal_loss = cal_loss
                    best_cal_gate = cal_gate
                    best_psi = jnp.array(psi_curr, copy=True)
                    best_step = total_steps_run
                    pass_improved = True
                elif cal_loss > best_cal_loss * 1.25:
                    # Back off to best calibration checkpoint and halve base step size if overshooting
                    psi_curr = jnp.array(best_psi, copy=True)
                    curr_base_lr = max(curr_base_lr * 0.5, 1e-4)

        pass_records.append(
            {
                "pass": p_idx,
                "step": total_steps_run,
                "best_step_so_far": best_step,
                "best_cal_kl_loss": best_cal_loss,
                "cal_frac_in_band_all": best_cal_gate["frac_in_band_all"],
                "cal_frac_in_band_low_decile": best_cal_gate["frac_in_band_low_decile"],
            }
        )
        # §5: "Start with up to one train-set equivalent of warm tracker examples. If calibration error is improving, allow up to three more"
        if p_idx >= 1 and not (pass_improved and best_cal_loss < prev_pass_best_loss - 1e-5):
            break
        prev_pass_best_loss = best_cal_loss

    # Evaluate Section 7 held-out 2,048-point initialization gate once on best_psi
    _, _, log_q_held_best = compute_labelled_log_probs_bank_and_tracker(
        arch, tracker_arch, warm_bank, best_psi, heldout_x, heldout_y, chunk_size=512
    )
    heldout_gate = evaluate_heldout_ratio_gate(log_m_held, log_q_held_best)
    wall_sec = time.perf_counter() - t0
    n_particles = int(warm_bank.shape[0])

    return {
        "best_tracker_params": best_psi,
        "best_step": best_step,
        "total_steps_run": total_steps_run,
        "passes_run": len(pass_records) - 1,
        "tracker_lr": float(tracker_lr),
        "init_cal_kl_loss": init_cal_loss,
        "best_cal_kl_loss": best_cal_loss,
        "init_cal_gate": init_cal_gate,
        "best_cal_gate": best_cal_gate,
        "heldout_2048_gate": heldout_gate,
        "pass_records": pass_records,
        "compute_accounting": {
            "tracker_updates": total_steps_run,
            "examples_processed_tracker": total_steps_run * int(b_z),
            "train_set_equivalents": float(total_steps_run * int(b_z)) / float(n_train),
            "tracker_backward_passes": total_steps_run,
            "extra_tracker_forwards": total_steps_run * (n_particles + 1) * int(b_z),
            "wall_time_sec": wall_sec,
        },
    }


def calibrate_tracker_fit_rate(
    arch: ArchitectureSpec,
    tracker_arch: ArchitectureSpec,
    endpoint_banks: jnp.ndarray,
    psi_init: jnp.ndarray,
    train_source: HostArrayBatchSource,
    cal_x: np.ndarray,
    cal_y: np.ndarray,
    heldout_x: np.ndarray,
    heldout_y: np.ndarray,
    alpha: float = 1.0 - (2.0 ** (-1.0 / 108.0)),
    b_z: int = 512,
    n_rounds: int = 12,
    lr_candidates: Tuple[float, ...] = (1e-3, 1e-2, 1e-1),
    seed: int = 11,
    start_label: str = "cold",
) -> Dict[str, Any]:
    """Commissioning Gate 4 & Gate 5: Tracker calibration & Projection/tail gate (§7):
      - Freeze an informative endpoint (or sequence of endpoints), initialize predictor and shadow identically,
        and replay the arithmetic update for 12 rounds per candidate.
      - Use identical examples and endpoints across paired candidates.
      - Test plain tracker SGD without momentum at 10^-3, 10^-2, 10^-1.
      - On calibration points (cal_1024) choose by achieved movement (<h, a>/<a, a> in [0.5, 1.5])
        and relative error (||h - a||^2 / ||a||^2 < 1).
      - If all under-respond, allow ONE focused retry: increase fit rate if update direction agrees
        and is too small, or use s=2 with a second fresh batch if fit noise dominates.
      - Evaluate the 2,048-point held-out panel (heldout_2048) for acceptance only.
    """
    t0 = time.perf_counter()
    n_train = int(train_source.n_rows)
    if endpoint_banks.ndim == 2:
        # Single frozen informative endpoint bank of shape (N, dim), broadcast across n_rounds
        banks_seq = [endpoint_banks for _ in range(n_rounds)]
    else:
        banks_seq = [endpoint_banks[min(t, endpoint_banks.shape[0] - 1)] for t in range(n_rounds)]

    # Pre-draw 2 fresh batches per round so s=1 and s=2 candidates see identical examples
    rng_batches = jax.random.PRNGKey(8_100_000 * int(seed) + (101 if start_label == "cold" else 202))
    predrawn_batches: List[List[Tuple[jnp.ndarray, jnp.ndarray]]] = []
    for _ in range(n_rounds):
        round_b = []
        for _ in range(2):
            rng_batches, k_use = jax.random.split(rng_batches)
            idx_z = np.asarray(
                jax.random.randint(k_use, shape=(int(b_z),), minval=0, maxval=n_train, dtype=jnp.int32),
                dtype=np.int64,
            )
            xz_np, yz_np = train_source.get_batch_by_indices(idx_z)
            round_b.append((jnp.asarray(xz_np, dtype=jnp.float32), jnp.asarray(yz_np, dtype=jnp.int32)))
        predrawn_batches.append(round_b)

    # Precompute endpoint log-means on cal_1024 and heldout_2048 for each round
    cal_log_m_seq = []
    held_log_m_seq = []
    for t in range(n_rounds):
        _, lm_cal, lq0_cal = compute_labelled_log_probs_bank_and_tracker(
            arch, tracker_arch, banks_seq[t], psi_init, cal_x, cal_y, chunk_size=512
        )
        _, lm_held, lq0_held = compute_labelled_log_probs_bank_and_tracker(
            arch, tracker_arch, banks_seq[t], psi_init, heldout_x, heldout_y, chunk_size=512
        )
        cal_log_m_seq.append(lm_cal)
        held_log_m_seq.append(lm_held)
        if t == 0:
            init_lq_cal = lq0_cal
            init_lq_held = lq0_held

    kernels = build_compiled_two_stream_kernels(
        arch=arch, tracker_arch=tracker_arch, n_train=n_train, c_d=2345.21, gamma=0.1
    )
    fit_fn = kernels["tracker_target_and_fit_step"]

    tracker_examples_used = 0
    tracker_updates_used = 0

    def _evaluate_candidate(lr_val: float, s_steps: int, tag: str) -> Dict[str, Any]:
        nonlocal tracker_examples_used, tracker_updates_used
        psi_curr = jnp.array(psi_init, copy=True)
        opt_state = jnp.zeros((0,), dtype=jnp.float32)

        # Initialize exact arithmetic shadow identically to psi_init on cal_1024 and heldout_2048
        log_za_cal = init_lq_cal.copy()
        log_za_held = init_lq_held.copy()
        lq_curr_cal = init_lq_cal.copy()
        lq_curr_held = init_lq_held.copy()

        cal_dot_ha = 0.0
        cal_dot_aa = 0.0
        cal_dot_hh = 0.0
        cal_dot_diff = 0.0

        held_dot_ha = 0.0
        held_dot_aa = 0.0
        held_dot_diff = 0.0

        min_held_frac_all = 1.0
        min_held_frac_low_decile = 1.0
        round_losses = []

        c1 = math.log1p(-float(alpha))
        c2 = math.log(float(alpha))

        for t in range(n_rounds):
            psi_old = psi_curr
            lq_old_cal = lq_curr_cal
            lq_old_held = lq_curr_held
            lm_cal_t = cal_log_m_seq[t]
            lm_held_t = held_log_m_seq[t]

            # Evaluate ratio gate at current endpoint BEFORE updating z^a_t -> z^a_{t+1}
            rg_t = evaluate_heldout_ratio_gate(log_za_held, lq_old_held)
            min_held_frac_all = min(min_held_frac_all, rg_t["frac_in_band_all"])
            min_held_frac_low_decile = min(min_held_frac_low_decile, rg_t["frac_in_band_low_decile"])

            for u in range(s_steps):
                xz_u, yz_u = predrawn_batches[t][u]
                psi_curr, opt_state, l_val, _, _, _, _ = fit_fn(
                    banks_seq[t],
                    psi_old,
                    psi_curr,
                    opt_state,
                    xz_u,
                    yz_u,
                    alpha,
                    lr_val,
                )
                round_losses.append(float(l_val))
                tracker_examples_used += int(b_z)
                tracker_updates_used += 1

            _, _, lq_new_cal = compute_labelled_log_probs_bank_and_tracker(
                arch, tracker_arch, banks_seq[t], psi_curr, cal_x, cal_y, chunk_size=512
            )
            _, _, lq_new_held = compute_labelled_log_probs_bank_and_tracker(
                arch, tracker_arch, banks_seq[t], psi_curr, heldout_x, heldout_y, chunk_size=512
            )

            log_T_cal = np.logaddexp(c1 + lq_old_cal, c2 + lm_cal_t)
            a_cal = log_T_cal - lq_old_cal
            h_cal = lq_new_cal - lq_old_cal
            d_cal = h_cal - a_cal
            cal_dot_ha += float(np.dot(h_cal, a_cal))
            cal_dot_aa += float(np.dot(a_cal, a_cal))
            cal_dot_hh += float(np.dot(h_cal, h_cal))
            cal_dot_diff += float(np.dot(d_cal, d_cal))

            log_T_held = np.logaddexp(c1 + lq_old_held, c2 + lm_held_t)
            a_held = log_T_held - lq_old_held
            h_held = lq_new_held - lq_old_held
            d_held = h_held - a_held
            held_dot_ha += float(np.dot(h_held, a_held))
            held_dot_aa += float(np.dot(a_held, a_held))
            held_dot_diff += float(np.dot(d_held, d_held))

            # Advance exact arithmetic shadow
            log_za_cal = np.logaddexp(c1 + log_za_cal, c2 + lm_cal_t)
            log_za_held = np.logaddexp(c1 + log_za_held, c2 + lm_held_t)
            lq_curr_cal = lq_new_cal
            lq_curr_held = lq_new_held

        # Also check terminal round 12 held-out ratio gate
        rg_end = evaluate_heldout_ratio_gate(log_za_held, lq_curr_held)
        min_held_frac_all = min(min_held_frac_all, rg_end["frac_in_band_all"])
        min_held_frac_low_decile = min(min_held_frac_low_decile, rg_end["frac_in_band_low_decile"])

        cal_prog = cal_dot_ha / max(cal_dot_aa, 1e-30)
        cal_rel_sq = cal_dot_diff / max(cal_dot_aa, 1e-30)
        cal_cos = cal_dot_ha / max(math.sqrt(cal_dot_hh * cal_dot_aa), 1e-30)

        held_prog = held_dot_ha / max(held_dot_aa, 1e-30)
        held_rel_sq = held_dot_diff / max(held_dot_aa, 1e-30)

        cal_passed = (0.5 <= cal_prog <= 1.5) and (cal_rel_sq < 1.0)
        held_proj_passed = (0.5 <= held_prog <= 1.5) and (held_rel_sq < 1.0)
        held_ratio_passed = (min_held_frac_all >= 0.90) and (min_held_frac_low_decile >= 0.90)

        return {
            "tag": tag,
            "tracker_lr": float(lr_val),
            "s_fit_steps": int(s_steps),
            "mean_train_batch_loss": float(np.mean(round_losses)),
            "cal_1024": {
                "pooled_progress": float(cal_prog),
                "pooled_rel_residual_sq": float(cal_rel_sq),
                "pooled_rel_residual": float(math.sqrt(max(cal_rel_sq, 0.0))),
                "cosine_alignment": float(cal_cos),
                "intended_rms": float(math.sqrt(cal_dot_aa / float(n_rounds * cal_x.shape[0]))),
                "passed_projection_gate": bool(cal_passed),
            },
            "heldout_2048": {
                "pooled_progress": float(held_prog),
                "pooled_rel_residual_sq": float(held_rel_sq),
                "pooled_rel_residual": float(math.sqrt(max(held_rel_sq, 0.0))),
                "min_frac_in_band_all": float(min_held_frac_all),
                "min_frac_in_band_low_decile": float(min_held_frac_low_decile),
                "end_ratio_gate": rg_end,
                "passed_projection_gate": bool(held_proj_passed),
                "passed_tail_ratio_gate": bool(held_ratio_passed),
                "passed_both_gates": bool(held_proj_passed and held_ratio_passed),
            },
        }

    candidates = []
    for lr_c in lr_candidates:
        candidates.append(_evaluate_candidate(float(lr_c), 1, f"sgd_lr{lr_c:g}_s1"))

    # Check if all 3 initial candidates under-respond on cal_1024 (progress < 0.5)
    retry_used = False
    retry_reason = "none"
    if all(c["cal_1024"]["pooled_progress"] < 0.5 for c in candidates):
        retry_used = True
        best_base = max(candidates, key=lambda c: c["cal_1024"]["pooled_progress"])
        prog_base = best_base["cal_1024"]["pooled_progress"]
        cos_base = best_base["cal_1024"]["cosine_alignment"]
        lr_base = best_base["tracker_lr"]
        # §7 Gate 4: "If all under-respond, allow one focused retry: increase the fit rate if the update
        # direction agrees and is too small, or use s=2 with a second fresh batch if fit noise dominates."
        # Note: ||h|| / ||a|| = prog_base / max(cos_base, 1e-12). If prog_base > 0 and ||h|| < ||a||,
        # the update direction agrees and the step magnitude is too small.
        h_over_a = prog_base / max(cos_base, 1e-12) if cos_base > 0 else float("inf")
        if cos_base > 0.20 and prog_base > 1e-5 and h_over_a < 0.9:
            upper_valid = min(1.4, 2.0 * cos_base * cos_base - 0.02)
            if upper_valid > 0.52:
                target_prog = min(max(cos_base * cos_base, 0.55), upper_valid)
            else:
                target_prog = 0.55
            scale_factor = min(max(target_prog / prog_base, 1.5), 100.0)
            retry_lr = float(np.format_float_positional(lr_base * scale_factor, precision=4, unique=False, fractional=False))
            retry_reason = f"direction_agrees_cos_{cos_base:.3f}_prog_{prog_base:.4f}_scale_lr_to_{retry_lr:g}"
            candidates.append(_evaluate_candidate(retry_lr, 1, f"retry_sgd_lr{retry_lr:g}_s1"))
        else:
            retry_reason = f"fit_noise_dominates_cos_{cos_base:.3f}_use_s2"
            candidates.append(_evaluate_candidate(lr_base, 2, f"retry_sgd_lr{lr_base:g}_s2"))

    # Selection strictly on cal_1024 (never on heldout_2048!)
    passing_cal = [c for c in candidates if c["cal_1024"]["passed_projection_gate"]]
    if passing_cal:
        selected = min(passing_cal, key=lambda c: c["cal_1024"]["pooled_rel_residual_sq"])
    else:
        selected = min(
            candidates,
            key=lambda c: abs(c["cal_1024"]["pooled_progress"] - 1.0) + c["cal_1024"]["pooled_rel_residual_sq"],
        )

    wall_sec = time.perf_counter() - t0
    return {
        "start_label": start_label,
        "n_rounds": n_rounds,
        "alpha": float(alpha),
        "retry_used": retry_used,
        "retry_reason": retry_reason,
        "selected_tag": selected["tag"],
        "selected_tracker_lr": selected["tracker_lr"],
        "selected_s_fit_steps": selected["s_fit_steps"],
        "selected_cal_1024": selected["cal_1024"],
        "selected_heldout_2048_acceptance": selected["heldout_2048"],
        "candidates": candidates,
        "compute_accounting": {
            "tracker_updates": tracker_updates_used,
            "examples_processed_tracker": tracker_examples_used,
            "train_set_equivalents": float(tracker_examples_used) / float(n_train),
            "wall_time_sec": wall_sec,
        },
    }


def calibrate_inner_kernel_at_fixed_q(
    arch: ArchitectureSpec,
    tracker_arch: ArchitectureSpec,
    init_bank: jnp.ndarray,
    frozen_psi: jnp.ndarray,
    train_source: HostArrayBatchSource,
    cal_x: np.ndarray,
    cal_y: np.ndarray,
    audit_x: np.ndarray,
    audit_y: np.ndarray,
    eta_candidate: float = 0.0003,
    gamma: float = 0.1,
    c_d: float = 2345.21,
    b_theta: int = 512,
    r_moves: int = 2,
    seed: int = 11,
    start_type: str = "cold",
) -> Dict[str, Any]:
    """Section 8 Job 2: Calibrate the inner kernel at fixed q in a starting region:
      - Budget 4 move passes per start: 1 pass at eta, 2 passes at eta/2 (matched physical time T = 108*eta),
        plus 1 verification pass at the selected step size.
      - Compare block-mean probabilities, raw NLL, pre-noise drift and actual layer/logit displacement.
      - Two nearly static banks cannot certify mixing.
    """
    t0 = time.perf_counter()
    n_train = int(train_source.n_rows)
    n_particles = int(init_bank.shape[0])
    precond_D = arch.build_prior_variance_preconditioner(dtype=jnp.float32)

    init_layer_norms = arch.layer_norms(init_bank)
    init_cal_ev = stream_evaluate_bank_raw_log_score(arch, init_bank, cal_x, cal_y, chunk_size=512)
    init_lp_audit, init_lm_audit, _ = compute_labelled_log_probs_bank_and_tracker(
        arch, tracker_arch, init_bank, frozen_psi, audit_x, audit_y, chunk_size=256
    )

    kernels = build_compiled_two_stream_kernels(
        arch=arch, tracker_arch=tracker_arch, n_train=n_train, c_d=c_d, gamma=gamma, noise_on=True
    )

    def _run_fixed_q_arm(eta_val: float, n_passes: int, arm_seed_offset: int) -> Dict[str, Any]:
        cfg = TwoStreamConfig(
            n_particles=n_particles,
            n_train=n_train,
            c_d=c_d,
            eta=eta_val,
            gamma=gamma,
            b_theta=b_theta,
            b_z=512,
            r_moves=r_moves,
            s_fit_steps=0,
            alpha=0.0,
            tracker_lr=0.0,
            seed=seed + arm_seed_offset,
            start_type=start_type,
            stage_id=f"kernel_cal_{start_type}_eta{eta_val:g}",
        )
        loader = TwoStreamBatchLoader(train_source, n_particles=n_particles, seed=seed + arm_seed_offset)
        st = init_two_stream_state(arch, tracker_arch, cfg, init_bank, frozen_psi, loader, precond_D=precond_D)

        rounds_per_pass = cfg.rounds_per_pass
        prior_drifts = []
        data_drifts = []
        block_audit_lms = []
        pass_nlls = []

        for _ in range(n_passes):
            for _ in range(rounds_per_pass):
                info = perform_two_stream_round(
                    arch, tracker_arch, st, loader, kernels, run_audit=False
                )
                prior_drifts.append(info["prior_drift_norm"])
                data_drifts.append(info["data_drift_norm"])
            _, lm_aud, _ = compute_labelled_log_probs_bank_and_tracker(
                arch, tracker_arch, st.bank, frozen_psi, audit_x, audit_y, chunk_size=256
            )
            block_audit_lms.append(lm_aud)
            ev_p = stream_evaluate_bank_raw_log_score(arch, st.bank, cal_x, cal_y, chunk_size=512)
            pass_nlls.append(ev_p["mixture_nll"])

        end_lp_audit, end_lm_audit, _ = compute_labelled_log_probs_bank_and_tracker(
            arch, tracker_arch, st.bank, frozen_psi, audit_x, audit_y, chunk_size=256
        )
        end_cal_ev = stream_evaluate_bank_raw_log_score(arch, st.bank, cal_x, cal_y, chunk_size=512)
        end_layer_norms = arch.layer_norms(st.bank)
        disp_layer_norms = arch.layer_norms(st.bank - init_bank)

        logit_disp_rms = float(np.sqrt(np.mean((end_lp_audit - init_lp_audit) ** 2)))
        prob_disp_mae = float(np.mean(np.abs(np.exp(end_lm_audit) - np.exp(init_lm_audit))))
        block_mean_prob = np.mean(np.exp(np.stack(block_audit_lms, axis=0)), axis=0)

        return {
            "eta": float(eta_val),
            "passes": int(n_passes),
            "moves_per_particle": st.total_moves_per_particle,
            "end_cal_mixture_nll": float(end_cal_ev["mixture_nll"]),
            "end_cal_mixture_acc": float(end_cal_ev["mixture_acc"]),
            "end_cal_mean_member_acc": float(end_cal_ev["mean_member_acc"]),
            "pass_cal_nlls": pass_nlls,
            "mean_prior_drift_norm": float(np.mean(prior_drifts)),
            "mean_data_drift_norm": float(np.mean(data_drifts)),
            "audit_log_prob_displacement_rms": logit_disp_rms,
            "audit_mixture_prob_displacement_mae": prob_disp_mae,
            "end_layer_norms": end_layer_norms,
            "displacement_layer_norms": disp_layer_norms,
            "block_mean_prob_256": block_mean_prob,
            "end_bank": st.bank,
            "compute_accounting": {
                "moves_per_particle": st.total_moves_per_particle,
                "live_backward_passes": st.live_backward_passes,
                "examples_processed_particles": st.examples_processed_particles,
                "extra_tracker_forwards": st.extra_tracker_forwards,
            },
        }

    # 1 pass at eta, 2 passes at eta/2 (same seed offset for paired trajectory comparison)
    res_eta = _run_fixed_q_arm(float(eta_candidate), n_passes=1, arm_seed_offset=0)
    res_half = _run_fixed_q_arm(float(eta_candidate) * 0.5, n_passes=2, arm_seed_offset=0)

    # Compare block-mean probabilities at matched physical time (1 pass at eta vs 2 passes at eta/2)
    block_prob_diff_mae = float(
        np.mean(np.abs(res_eta["block_mean_prob_256"] - res_half["block_mean_prob_256"]))
    )
    nll_diff = abs(res_eta["end_cal_mixture_nll"] - res_half["end_cal_mixture_nll"])
    moved_eta = res_eta["audit_log_prob_displacement_rms"] > 1e-3
    moved_half = res_half["audit_log_prob_displacement_rms"] > 1e-3

    # Select eta if stable and consistent with eta/2; otherwise select eta/2
    if moved_eta and (res_eta["end_cal_mixture_nll"] <= res_half["end_cal_mixture_nll"] + 0.05):
        selected_eta = float(eta_candidate)
    else:
        selected_eta = float(eta_candidate) * 0.5

    # Spend the 4th budgeted pass on an independent verification pass at selected_eta
    res_verify = _run_fixed_q_arm(selected_eta, n_passes=1, arm_seed_offset=50)

    def _strip_arrays(d: Dict[str, Any]) -> Dict[str, Any]:
        return {k: v for k, v in d.items() if k not in ("block_mean_prob_256", "end_bank")}

    wall_sec = time.perf_counter() - t0
    total_passes_charged = 4  # 1 at eta + 2 at eta/2 + 1 verification
    return {
        "start_type": start_type,
        "passes_charged": total_passes_charged,
        "init_cal_mixture_nll": float(init_cal_ev["mixture_nll"]),
        "init_cal_mixture_acc": float(init_cal_ev["mixture_acc"]),
        "init_layer_norms": init_layer_norms,
        "eta_arm": _strip_arrays(res_eta),
        "half_eta_arm": _strip_arrays(res_half),
        "verify_arm": _strip_arrays(res_verify),
        "matched_time_block_prob_mae": block_prob_diff_mae,
        "matched_time_cal_nll_abs_diff": float(nll_diff),
        "non_static_certified": bool(moved_eta and moved_half),
        "selected_eta": selected_eta,
        "verify_end_bank": res_verify["end_bank"],
        "wall_time_sec": wall_sec,
    }


def run_two_stream_passes(
    arch: ArchitectureSpec,
    tracker_arch: ArchitectureSpec,
    state: TwoStreamCheckpointState,
    loader: TwoStreamBatchLoader,
    audit_state: TwoStreamAuditState,
    x_256: np.ndarray,
    y_256: np.ndarray,
    curve_x: np.ndarray,
    curve_y: np.ndarray,
    heldout_x: Optional[np.ndarray] = None,
    heldout_y: Optional[np.ndarray] = None,
    curve_hard_mask: Optional[np.ndarray] = None,
    target_passes: int = 24,
    block_size_passes: int = 4,
    checkpoint_dir: Optional[Path] = None,
    deadline_epoch_sec: Optional[float] = None,
    reserve_sec: float = 1200.0,
    record_frozen_blocks: bool = False,
) -> Dict[str, Any]:
    """Run coupled or frozen-tracker two-stream passes with atomic per-pass checkpointing,
    deadline enforcement, 256-point per-round audit, and 1,928-point per-pass validation curve (§3–8).
    """
    t0 = time.perf_counter()
    rounds_per_pass = max(
        1, math.ceil(math.ceil(float(state.n_train) / float(state.b_theta)) / float(state.r_moves))
    )
    start_pass = state.round_t // rounds_per_pass

    kernels = build_compiled_two_stream_kernels(
        arch=arch,
        tracker_arch=tracker_arch,
        n_train=state.n_train,
        c_d=state.c_d,
        gamma=state.gamma,
        noise_on=True,
    )

    # Sync loader from state in case we resumed from a checkpoint
    loader.set_state(
        particle_data_keys=state.rng_particle_data_keys,
        particle_positions=state.particle_loader_positions,
        tracker_data_key=state.rng_tracker_data_key,
        tracker_position=state.tracker_loader_position,
    )

    pass_records: List[Dict[str, Any]] = []
    frozen_block_log_means_curve: List[np.ndarray] = []
    frozen_block_banks: List[jnp.ndarray] = []
    stopped_by_deadline = False
    pre_onset_flagged_checkpoint: Optional[str] = None

    if checkpoint_dir is not None:
        checkpoint_dir = Path(checkpoint_dir)
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        pass_log_path = checkpoint_dir / "pass_records.json"
        if pass_log_path.exists() and start_pass > 0:
            try:
                with open(pass_log_path, "r", encoding="utf-8") as f:
                    pass_records = json.load(f)
            except Exception:
                pass_records = []

    best_curve_nll = min([p["curve_1928"]["mixture_nll"] for p in pass_records], default=float("inf"))

    for p_idx in range(start_pass + 1, int(target_passes) + 1):
        if deadline_epoch_sec is not None and (time.time() + reserve_sec >= deadline_epoch_sec):
            stopped_by_deadline = True
            break

        t_pass0 = time.perf_counter()
        pass_prior_drifts = []
        pass_data_drifts = []
        pass_trk_losses = []

        for _ in range(rounds_per_pass):
            r_info = perform_two_stream_round(
                arch=arch,
                tracker_arch=tracker_arch,
                state=state,
                loader=loader,
                kernels=kernels,
                audit_state=audit_state,
                x_256=x_256,
                y_256=y_256,
                run_audit=True,
                failure_dump_dir=checkpoint_dir,
            )
            pass_prior_drifts.append(r_info["prior_drift_norm"])
            pass_data_drifts.append(r_info["data_drift_norm"])
            pass_trk_losses.append(r_info["tracker_loss"])

        # Define curve_hard_mask at end of pass 1 for cold start if not yet provided
        Need_per_ex = (curve_hard_mask is None and p_idx == 1) or record_frozen_blocks
        curve_ev = stream_evaluate_bank_raw_log_score(
            arch,
            state.bank,
            curve_x,
            curve_y,
            chunk_size=512,
            hard_mask=curve_hard_mask,
            return_per_example=Need_per_ex,
        )
        if curve_hard_mask is None and p_idx == 1:
            lm_c1 = curve_ev["per_example_log_m_true"]
            dec_c1 = float(np.quantile(lm_c1, 0.10))
            curve_hard_mask = lm_c1 <= dec_c1
            curve_ev["hard_cohort_nll"] = float(np.mean(-lm_c1[curve_hard_mask]))
            curve_ev["ordinary_cohort_nll"] = float(np.mean(-lm_c1[~curve_hard_mask]))

        if record_frozen_blocks:
            frozen_block_log_means_curve.append(curve_ev["per_example_log_m_true"])
            frozen_block_banks.append(jnp.array(state.bank, copy=True))

        # Strip large per-example arrays before saving JSON record
        curve_summary = {
            k: v
            for k, v in curve_ev.items()
            if k not in ("per_example_log_m_true", "per_example_log_m_all")
        }
        trk_curve_ev = stream_evaluate_tracker_raw_log_score(
            tracker_arch,
            state.tracker_params,
            curve_x,
            curve_y,
            chunk_size=512,
            hard_mask=curve_hard_mask,
        )

        # Frozen-target / instantaneous ratio check on heldout_2048 at block boundaries
        heldout_check = None
        if heldout_x is not None and heldout_y is not None and (p_idx % block_size_passes == 0 or p_idx == target_passes):
            _, lm_h, lq_h = compute_labelled_log_probs_bank_and_tracker(
                arch, tracker_arch, state.bank, state.tracker_params, heldout_x, heldout_y, chunk_size=512
            )
            heldout_check = evaluate_heldout_ratio_gate(lm_h, lq_h)

        last_aud = audit_state.history[-1] if audit_state.history else {}
        pooled_proj = audit_state.pooled_projection_metrics()

        # Flag pre-onset checkpoint if NLL deteriorates significantly (> 0.05 nat)
        if curve_summary["mixture_nll"] < best_curve_nll:
            best_curve_nll = curve_summary["mixture_nll"]
        elif (
            pre_onset_flagged_checkpoint is None
            and p_idx > 1
            and (curve_summary["mixture_nll"] > best_curve_nll + 0.05)
        ):
            pre_onset_flagged_checkpoint = f"pass_{p_idx - 1}.npz"

        rec = {
            "pass": p_idx,
            "round_t": state.round_t,
            "total_moves_per_particle": state.total_moves_per_particle,
            "elapsed_sec": time.perf_counter() - t0,
            "pass_wall_sec": time.perf_counter() - t_pass0,
            "mean_prior_drift_norm": float(np.mean(pass_prior_drifts)),
            "mean_data_drift_norm": float(np.mean(pass_data_drifts)),
            "mean_tracker_batch_loss": float(np.mean(pass_trk_losses)),
            "curve_1928": curve_summary,
            "tracker_curve_1928": trk_curve_ev,
            "audit_256_round": last_aud,
            "pooled_projection_256": pooled_proj,
            "heldout_2048_instantaneous_m_over_q": heldout_check,
        }
        pass_records.append(rec)

        if checkpoint_dir is not None:
            # Save latest + rotate _prev, plus save per-pass checkpoint and block fork checkpoint
            state.save_atomic(checkpoint_dir / "latest_state.npz", keep_previous=True)
            audit_state.save_atomic(checkpoint_dir / "latest_audit.npz")
            state.save_atomic(checkpoint_dir / f"pass_{p_idx}.npz", keep_previous=False)
            audit_state.save_atomic(checkpoint_dir / f"audit_pass_{p_idx}.npz")
            with open(checkpoint_dir / "pass_records.json", "w", encoding="utf-8") as f:
                json.dump(pass_records, f, indent=2)

    wall_sec = time.perf_counter() - t0
    out_res: Dict[str, Any] = {
        "experiment_id": state.experiment_id,
        "stage_id": state.stage_id,
        "parent_checkpoint_id": state.parent_checkpoint_id,
        "planned_passes": int(target_passes),
        "completed_passes": state.round_t // rounds_per_pass,
        "stopped_by_deadline": stopped_by_deadline,
        "pre_onset_flagged_checkpoint": pre_onset_flagged_checkpoint,
        "pass_records": pass_records,
        "pooled_projection_256": audit_state.pooled_projection_metrics(),
        "wall_time_sec": wall_sec,
        "curve_hard_mask": curve_hard_mask,
    }
    if record_frozen_blocks and frozen_block_log_means_curve:
        out_res["frozen_block_log_means_curve"] = np.stack(frozen_block_log_means_curve, axis=0)
        out_res["frozen_block_banks"] = jnp.stack(frozen_block_banks, axis=0)
    return out_res
