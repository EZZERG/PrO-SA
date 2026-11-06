"""Implementations of Method A (Deep Ensemble), Method B (PrO-EFP), and Method C (PrO Joint SGHMC) (§3–6)."""

from __future__ import annotations

from dataclasses import dataclass
import math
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
    compute_local_gain_beta,
    cv_gradient_single,
    data_grad_batch,
    evaluate_bank_features_chunked,
    evaluate_features_batch,
    estimate_stiffness_nu_max_and_beta0,
    joint_pro_sghmc_step,
    plain_gradient_single,
    prepare_batch_images,
    ReferenceState,
    sghmc_step_vector,
    snapshot_reference,
)
from pro_efp.nn.data import NNDataset
from pro_efp.nn.metrics import (
    compute_probe_disagreement_and_movement,
    estimate_noise_ratio_rho,
    evaluate_predictor_on_split,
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
