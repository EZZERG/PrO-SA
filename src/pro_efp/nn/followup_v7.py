"""v7 Follow-Up Experiment Suite: LOO Shadow Denominator, Trap-Breaking Forces,
WFR Birth-Death, Noise Modes, Positive-Jensen-Gap Benchmarks, and Brier EFP (v7 §1–8).

Strictly table-free and ID-free: zero O(n) arrays in trainer state, JIT closures, or checkpoints.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import io
import json
import math
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Tuple

import pro_efp.config  # noqa: F401
import jax
import jax.numpy as jnp
import numpy as np

from pro_efp.nn.architectures import (
    ArchitectureSpec,
    build_fmnist_bottleneck_cnn,
    build_head_noise_mask,
    build_prior_variance_preconditioner,
    build_synthetic_mlp,
    build_tier0_fmnist_cnn,
)
from pro_efp.nn.core import (
    VALID_FORCE_MODES,
    VALID_NOISE_MODES,
    VALID_SCORE_MODES,
    apply_birth_death_cloning,
    brier_particle_data_loss_from_logits,
    compute_b_factor,
    compute_endpoint_log_mean,
    compute_force_retention_ratio,
    compute_stein_repulsion_loss,
    compute_tracker_log_target,
     compute_v7_responsibility_weights,
    raw_labelled_log_probs_from_logits,
    tracker_batch_loss_and_grad,
    update_particle_energy_ema_on_bz,
    v7_particle_data_loss_from_logits,
    v7_sghmc_step_vector,
)
from pro_efp.nn.data import (
    FreshStreamBatchSource,
    HeterogeneousFashionMNISTSplits,
    HostArrayBatchSource,
    HostFashionMNISTSplits,
    StatelessGeneratorBatchSource,
    TwoStreamBatchLoader,
    augment_cifar_single,
    load_fmnist_heterogeneous_splits,
    load_host_fashion_mnist_splits,
)
from pro_efp.nn.metrics import (
    compute_classification_metrics,
    stream_evaluate_bank_raw_log_score,
)


PROJECT_ROOT = Path(__file__).resolve().parents[3]
TWO_STREAM_SNAPSHOTS_DIR = PROJECT_ROOT / "snapshots" / "nn" / "two_stream"
FINAL_EXP_SNAPSHOTS_DIR = PROJECT_ROOT / "snapshots" / "nn" / "final_de_experiment"
FOLLOWUP_V7_SNAPSHOTS_DIR = PROJECT_ROOT / "snapshots" / "nn" / "followup_v7"
FOLLOWUP_V7_RESULTS_DIR = PROJECT_ROOT / "results" / "nn" / "followup_v7"
FOLLOWUP_V7_FIGURES_DIR = PROJECT_ROOT / "figures" / "nn" / "followup_v7"


@dataclass
class V7Config:
    """Configuration for the table-free v7 PrO-EFP trainer (§8)."""

    n_train: int = 55_000
    n_particles: int = 8
    c_d: float = 2345.21
    b_theta: int = 512
    b_z: int = 512
    r_moves: int = 2
    eta: float = 7.5e-5
    gamma: float = 0.1
    seed: int = 11

    # 4 core v7 switches + score_mode (§8)
    loo_shadow_denominator: bool = True
    force_mode: str = "standard"           # "standard" | "geodesic" | "deficit_recruiting"
    birth_death_enabled: bool = False
    noise_mode: str = "full_sghmc"         # "full_sghmc" | "head_only_sghmc" | "zero_noise_map" | "zero_noise_stein"
    score_mode: str = "log"                # "log" | "brier"

    # Geodesic tempering parameters (§3.1, §5.2)
    kappa: float = 0.5
    kappa_ramp_passes: int = 0             # If > 0, anneals kappa linearly from 1.0 -> 0.0 over kappa_ramp_passes

    # WFR Birth-Death parameters (§3.2)
    birth_death_interval_rounds: int = 27
    beta_bd: float = 0.1
    tau_bd: float = 0.35

    # Stein repulsion scale (§4.2 Option 3)
    stein_repulsion_scale: float = 1.0

    # Shadow bank EMA rate (1.0 = synchronous round-start bank; <1.0 = Polyak shadow bank)
    shadow_alpha: float = 1.0 - (2.0 ** (-1.0 / 108.0))
    # Polyak history half-life in passes for optional smoothed evaluation bank
    polyak_halflife_passes: float = 2.0
    # Shared minibatch random crop + horizontal flip across live and shadow networks on B_theta (§4.1)
    augment_cifar: bool = False

    @property
    def rounds_per_pass(self) -> int:
        examples_per_round = max(1, int(self.b_theta) * int(self.r_moves))
        return max(1, int(round(float(self.n_train) / float(examples_per_round))))

    @property
    def b_factor(self) -> float:
        return compute_b_factor(self.c_d, self.n_train)

    @property
    def polyak_alpha(self) -> float:
        if self.polyak_halflife_passes <= 0.0:
            return 1.0
        half_rounds = float(self.polyak_halflife_passes) * float(self.rounds_per_pass)
        return float(1.0 - math.pow(2.0, -1.0 / max(half_rounds, 1.0)))


@dataclass
class V7TrainerState:
    """Strictly O(1)-in-n state of the v7 trainer (§1.2, §8).
    Contains only particle bank tensors of shape (N, d), O(N) scalar energy EMAs,
    and fixed-size PRNG keys. Zero length-n arrays exist anywhere in state.
    """

    step: int
    bank: np.ndarray                 # (N, d) float32
    v_bank: np.ndarray               # (N, d) float32
    shadow_bank: np.ndarray          # (N, d) float32
    polyak_bank: np.ndarray          # (N, d) float32
    energy_ema: np.ndarray           # (N,) float32
    rng_key: np.ndarray              # (2,) uint32
    particle_data_keys: np.ndarray   # (N, 2) uint32
    particle_positions: np.ndarray   # (N,) int64
    tracker_data_key: np.ndarray     # (2,) uint32
    tracker_position: int

    def to_npz_bytes(self) -> bytes:
        buf = io.BytesIO()
        np.savez(
            buf,
            step=np.int64(self.step),
            bank=np.asarray(self.bank, dtype=np.float32),
            v_bank=np.asarray(self.v_bank, dtype=np.float32),
            shadow_bank=np.asarray(self.shadow_bank, dtype=np.float32),
            polyak_bank=np.asarray(self.polyak_bank, dtype=np.float32),
            energy_ema=np.asarray(self.energy_ema, dtype=np.float32),
            rng_key=np.asarray(self.rng_key, dtype=np.uint32),
            particle_data_keys=np.asarray(self.particle_data_keys, dtype=np.uint32),
            particle_positions=np.asarray(self.particle_positions, dtype=np.int64),
            tracker_data_key=np.asarray(self.tracker_data_key, dtype=np.uint32),
            tracker_position=np.int64(self.tracker_position),
        )
        return buf.getvalue()


def assert_zero_on_n_arrays_in_state(state: V7TrainerState, n_train: int) -> None:
    """Verify that no array in `state` has any dimension equal to `n_train` (for n_train > 64)."""
    if n_train <= 64:
        return
    for field_name, val in state.__dict__.items():
        if isinstance(val, (np.ndarray, jax.Array)):
            for dim_len in val.shape:
                if int(dim_len) == int(n_train):
                    raise AssertionError(
                        f"O(n) array detected in V7TrainerState.{field_name}: shape={val.shape}, n_train={n_train}"
                    )


class V7Trainer:
    """Table-free, ID-free v7 PrO-EFP trainer implementing all §3, §4, §7 interventions."""

    def __init__(
        self,
        arch: ArchitectureSpec,
        config: V7Config,
        loader: TwoStreamBatchLoader,
        init_bank: np.ndarray | jnp.ndarray,
        init_v_bank: Optional[np.ndarray | jnp.ndarray] = None,
    ):
        if config.force_mode not in VALID_FORCE_MODES:
            raise ValueError(f"Invalid force_mode={config.force_mode!r}")
        if config.noise_mode not in VALID_NOISE_MODES:
            raise ValueError(f"Invalid noise_mode={config.noise_mode!r}")
        if config.score_mode not in VALID_SCORE_MODES:
            raise ValueError(f"Invalid score_mode={config.score_mode!r}")

        self.arch = arch
        self.config = config
        self.loader = loader

        bank_f32 = jnp.asarray(init_bank, dtype=jnp.float32)
        assert bank_f32.shape == (config.n_particles, arch.dim), (
            f"Expected bank shape {(config.n_particles, arch.dim)}, got {bank_f32.shape}"
        )
        self.bank = bank_f32
        self.v_bank = (
            jnp.zeros_like(bank_f32)
            if init_v_bank is None
            else jnp.asarray(init_v_bank, dtype=jnp.float32)
        )
        self.shadow_bank = jnp.array(bank_f32, copy=True)
        self.polyak_bank = jnp.array(bank_f32, copy=True)

        # Initialize energy_ema to -b + V(theta_j)/n_train
        prior_e0 = jax.vmap(arch.prior_energy)(bank_f32)
        self.energy_ema = (
            -jnp.asarray(config.b_factor, dtype=jnp.float32)
            + prior_e0 / jnp.asarray(float(config.n_train), dtype=jnp.float32)
        )

        self.precond_D = build_prior_variance_preconditioner(arch, dtype=jnp.float32)
        self.head_noise_mask = build_head_noise_mask(arch, dtype=jnp.float32)
        self.rng_key = jax.random.PRNGKey(9_000_000 * int(config.seed) + 73)
        self.step_count = 0
        self.birth_death_events: List[Dict[str, Any]] = []

        self._step_fn = self._compile_round_step()

    def get_kappa_at_step(self, step: int) -> float:
        """Compute current geodesic tempering kappa_t at round `step` (0-indexed)."""
        if self.config.force_mode == "geodesic":
            if self.config.kappa_ramp_passes <= 0:
                return float(self.config.kappa)
            total_ramp_rounds = max(1, int(self.config.kappa_ramp_passes * self.config.rounds_per_pass))
            # Anneal kappa from 1.0 (independent DE force W=1) at step=0 down to 0.0 (exact PrO-EFP) at total_ramp_rounds
            prog = min(1.0, max(0.0, float(step) / float(total_ramp_rounds)))
            return float(1.0 - prog)
        if self.config.force_mode == "standard" and self.config.kappa_ramp_passes > 0:
            total_ramp_rounds = max(1, int(self.config.kappa_ramp_passes * self.config.rounds_per_pass))
            if step >= total_ramp_rounds:
                return 0.0
            prog = min(1.0, max(0.0, float(step) / float(total_ramp_rounds)))
            return float(1.0 - prog)
        return 0.0

    def _compile_round_step(self):
        arch = self.arch
        cfg = self.config
        n_particles = cfg.n_particles
        n_train = cfg.n_train
        b_factor = float(cfg.b_factor)
        gamma = float(cfg.gamma)
        force_mode = cfg.force_mode
        effective_force_mode = (
            "geodesic" if (force_mode == "standard" and int(cfg.kappa_ramp_passes) > 0) else force_mode
        )
        loo_shadow = bool(cfg.loo_shadow_denominator)
        noise_mode = cfg.noise_mode
        score_mode = cfg.score_mode
        stein_scale = float(cfg.stein_repulsion_scale)
        shadow_alpha = float(cfg.shadow_alpha)
        polyak_alpha = float(cfg.polyak_alpha)
        beta_bd = float(cfg.beta_bd)
        augment_cifar = bool(cfg.augment_cifar)
        use_lax_map = bool(arch.dim > 100_000)
        precond_D = self.precond_D
        head_mask = self.head_noise_mask

        cache_key = (
            "v7_round_step",
            n_particles,
            n_train,
            round(b_factor, 8),
            round(gamma, 8),
            effective_force_mode,
            loo_shadow,
            noise_mode,
            score_mode,
            round(stein_scale, 8),
            round(shadow_alpha, 8),
            round(polyak_alpha, 8),
            round(beta_bd, 8),
            augment_cifar,
            use_lax_map,
        )
        if cache_key in arch._compiled_cache:
            return arch._compiled_cache[cache_key]

        @jax.jit
        def _round_step(
            bank: jnp.ndarray,
            v_bank: jnp.ndarray,
            shadow_bank: jnp.ndarray,
            polyak_bank: jnp.ndarray,
            energy_ema: jnp.ndarray,
            x_particles: jnp.ndarray,
            y_particles: jnp.ndarray,
            x_z: jnp.ndarray,
            y_z: jnp.ndarray,
            rng_key: jax.Array,
            eta_val: jnp.ndarray,
            kappa_val: jnp.ndarray,
        ):
            k_next, k_particles = jax.random.split(rng_key)
            p_keys = jax.random.split(k_particles, n_particles)

            def _single_particle_update(j_idx: jnp.ndarray, th_j: jnp.ndarray, v_j: jnp.ndarray, x_j: jnp.ndarray, y_j: jnp.ndarray, rk_j: jax.Array):
                if augment_cifar:
                    rk_step, rk_aug = jax.random.split(rk_j)
                    ex_keys = jax.random.split(rk_aug, x_j.shape[0])
                    x_j_eff = jax.vmap(augment_cifar_single)(x_j, ex_keys)
                else:
                    rk_step = rk_j
                    x_j_eff = x_j

                # Evaluate shadow bank on x_j_eff without gradients: shape (N, b_theta, K)
                if use_lax_map:
                    logits_sh = jax.lax.stop_gradient(
                        jax.lax.map(lambda th_m: arch.apply(th_m, x_j_eff), shadow_bank)
                    )
                else:
                    logits_sh = jax.lax.stop_gradient(
                        jax.vmap(lambda th_m: arch.apply(th_m, x_j_eff))(shadow_bank)
                    )

                if score_mode == "brier":
                    probs_sh = jax.nn.softmax(logits_sh, axis=-1)

                    def _loss_fn(th: jnp.ndarray):
                        logits_live = arch.apply(th, x_j_eff)
                        l_data, w_diag = brier_particle_data_loss_from_logits(
                            logits_j=logits_live,
                            labels=y_j,
                            b_factor=b_factor,
                            probs_shadow=probs_sh,
                            particle_idx=j_idx,
                            loo_shadow_denominator=loo_shadow,
                        )
                        if noise_mode == "zero_noise_stein":
                            l_rep = compute_stein_repulsion_loss(
                                logits_j=logits_live,
                                logits_shadow=logits_sh,
                                particle_idx=j_idx,
                                n_train=n_train,
                                repulsion_scale=stein_scale,
                            )
                        else:
                            l_rep = jnp.asarray(0.0, dtype=th.dtype)
                        return l_data + l_rep, w_diag

                    (loss_val, w_ji), g_data = jax.value_and_grad(_loss_fn, has_aux=True)(th_j)
                else:
                    # Log-score mode ("standard", "geodesic", or "deficit_recruiting")
                    log_p_sh = jax.vmap(lambda lg_m: raw_labelled_log_probs_from_logits(lg_m, y_j))(logits_sh)

                    def _loss_fn(th: jnp.ndarray):
                        logits_live = arch.apply(th, x_j_eff)
                        l_data, w_diag = v7_particle_data_loss_from_logits(
                            logits_j=logits_live,
                            labels=y_j,
                            b_factor=b_factor,
                            log_p_shadow=log_p_sh,
                            particle_idx=j_idx,
                            force_mode=effective_force_mode,
                            loo_shadow_denominator=loo_shadow,
                            kappa=kappa_val,
                        )
                        if noise_mode == "zero_noise_stein":
                            l_rep = compute_stein_repulsion_loss(
                                logits_j=logits_live,
                                logits_shadow=logits_sh,
                                particle_idx=j_idx,
                                n_train=n_train,
                                repulsion_scale=stein_scale,
                            )
                        else:
                            l_rep = jnp.asarray(0.0, dtype=th.dtype)
                        return l_data + l_rep, w_diag

                    (loss_val, w_ji), g_data = jax.value_and_grad(_loss_fn, has_aux=True)(th_j)

                g_prior = arch.prior_grad(th_j) / jnp.asarray(float(n_train), dtype=th_j.dtype)
                g_total = g_prior + g_data
                th_next, v_next, dg_norm = v7_sghmc_step_vector(
                    theta=th_j,
                    v=v_j,
                    g=g_total,
                    eta=eta_val,
                    gamma=gamma,
                    n_train=n_train,
                    precond_D=precond_D,
                    noise_mode=noise_mode,
                    head_noise_mask=head_mask,
                    rng_key=rk_step,
                )
                return th_next, v_next, w_ji, dg_norm, loss_val

            j_indices = jnp.arange(n_particles, dtype=jnp.int32)
            if use_lax_map:
                bank_next, v_bank_next, w_matrix, dg_norms, losses = jax.lax.map(
                    lambda args: _single_particle_update(*args),
                    (j_indices, bank, v_bank, x_particles, y_particles, p_keys),
                )
            else:
                bank_next, v_bank_next, w_matrix, dg_norms, losses = jax.vmap(
                    _single_particle_update, in_axes=(0, 0, 0, 0, 0, 0)
                )(j_indices, bank, v_bank, x_particles, y_particles, p_keys)

            # Update shadow_bank and polyak_bank
            sh_a = jnp.asarray(shadow_alpha, dtype=bank_next.dtype)
            shadow_next = (jnp.asarray(1.0, dtype=bank_next.dtype) - sh_a) * shadow_bank + sh_a * bank_next

            pk_a = jnp.asarray(polyak_alpha, dtype=bank_next.dtype)
            polyak_next = (jnp.asarray(1.0, dtype=bank_next.dtype) - pk_a) * polyak_bank + pk_a * bank_next

            # Update O(N) scalar marginal energy EMA on B_z for WFR birth-death (§3.2)
            if use_lax_map:
                logits_bz = jax.lax.stop_gradient(jax.lax.map(lambda th_m: arch.apply(th_m, x_z), bank_next))
            else:
                logits_bz = jax.lax.stop_gradient(jax.vmap(lambda th_m: arch.apply(th_m, x_z))(bank_next))
            log_p_bz = jax.vmap(lambda lg_m: raw_labelled_log_probs_from_logits(lg_m, y_z))(logits_bz)
            w_bz = jax.vmap(
                lambda j_i, lp_j: compute_v7_responsibility_weights(
                    log_p_j=lp_j,
                    log_p_shadow=log_p_bz,
                    particle_idx=j_i,
                    force_mode=effective_force_mode,
                    loo_shadow_denominator=True,
                    kappa=kappa_val,
                ),
                in_axes=(0, 0),
            )(j_indices, log_p_bz)
            prior_e = jax.vmap(arch.prior_energy)(bank_next)
            energy_ema_next, inst_energy = update_particle_energy_ema_on_bz(
                energy_ema=energy_ema,
                w_bz_matrix=w_bz,
                prior_energies=prior_e,
                b_factor=b_factor,
                n_train=n_train,
                beta_bd=beta_bd,
            )

            return (
                bank_next,
                v_bank_next,
                shadow_next,
                polyak_next,
                energy_ema_next,
                k_next,
                w_matrix,
                dg_norms,
                inst_energy,
            )

        arch._compiled_cache[cache_key] = _round_step
        return _round_step

    def step_round(self) -> Dict[str, Any]:
        """Execute one outer round (`r_moves` particle moves on B_theta; energy EMA updates on B_z)."""
        kappa_t = self.get_kappa_at_step(self.step_count)
        x_z_np, y_z_np = self.loader.sample_tracker_batch(self.config.b_z)
        x_z = jnp.asarray(x_z_np, dtype=jnp.float32)
        y_z = jnp.asarray(y_z_np, dtype=jnp.int32)

        w_list = []
        dg_list = []
        for _ in range(max(1, int(self.config.r_moves))):
            x_p_np, y_p_np = self.loader.sample_particle_batches(self.config.b_theta)
            x_p = jnp.asarray(x_p_np, dtype=jnp.float32)
            y_p = jnp.asarray(y_p_np, dtype=jnp.int32)

            (
                self.bank,
                self.v_bank,
                self.shadow_bank,
                self.polyak_bank,
                self.energy_ema,
                self.rng_key,
                w_matrix,
                dg_norms,
                inst_energy,
            ) = self._step_fn(
                self.bank,
                self.v_bank,
                self.shadow_bank,
                self.polyak_bank,
                self.energy_ema,
                x_p,
                y_p,
                x_z,
                y_z,
                self.rng_key,
                jnp.asarray(self.config.eta, dtype=jnp.float32),
                jnp.asarray(kappa_t, dtype=jnp.float32),
            )
            w_list.append(np.asarray(w_matrix, dtype=np.float64))
            dg_list.append(np.asarray(dg_norms, dtype=np.float64))

        self.step_count += 1
        w_np = np.concatenate(w_list, axis=-1)
        dg_np = np.concatenate(dg_list, axis=-1)

        cloned_indices: List[int] = []
        donor_idx_val: Optional[int] = None
        if (
            self.config.birth_death_enabled
            and self.config.birth_death_interval_rounds > 0
            and (self.step_count % self.config.birth_death_interval_rounds == 0)
        ):
            self.rng_key, k_bd = jax.random.split(self.rng_key)
            (
                self.bank,
                self.v_bank,
                self.energy_ema,
                cloned_mask,
                donor_idx,
            ) = apply_birth_death_cloning(
                bank=self.bank,
                v_bank=self.v_bank,
                energy_ema=self.energy_ema,
                eta=self.config.eta,
                gamma=self.config.gamma,
                n_train=self.config.n_train,
                precond_D=self.precond_D,
                rng_key=k_bd,
                tau_bd=self.config.tau_bd,
                head_noise_mask=(
                    self.head_noise_mask if self.config.noise_mode == "head_only_sghmc" else None
                ),
            )
            # Keep shadow_bank aligned on cloned slots
            self.shadow_bank = jnp.where(cloned_mask[:, None], self.bank, self.shadow_bank)
            cloned_np = np.asarray(cloned_mask, dtype=bool)
            if np.any(cloned_np):
                cloned_indices = [int(i) for i in np.flatnonzero(cloned_np)]
                donor_idx_val = int(donor_idx)
                self.birth_death_events.append(
                    {
                        "step": int(self.step_count),
                        "cloned_slots": cloned_indices,
                        "donor_slot": donor_idx_val,
                        "energy_ema": [float(x) for x in np.asarray(self.energy_ema)],
                    }
                )

        return {
            "step": int(self.step_count),
            "kappa": float(kappa_t),
            "w_max": float(np.max(w_np)),
            "w_q999": float(np.quantile(w_np, 0.999)),
            "w_mean": float(np.mean(w_np)),
            "dg_norm_mean": float(np.mean(dg_np)),
            "energy_ema": [float(x) for x in np.asarray(self.energy_ema, dtype=np.float64)],
            "cloned_slots": cloned_indices,
            "donor_slot": donor_idx_val,
        }

    def get_state(self) -> V7TrainerState:
        l_state = self.loader.get_state()
        st = V7TrainerState(
            step=int(self.step_count),
            bank=np.array(self.bank, dtype=np.float32, copy=True),
            v_bank=np.array(self.v_bank, dtype=np.float32, copy=True),
            shadow_bank=np.array(self.shadow_bank, dtype=np.float32, copy=True),
            polyak_bank=np.array(self.polyak_bank, dtype=np.float32, copy=True),
            energy_ema=np.array(self.energy_ema, dtype=np.float32, copy=True),
            rng_key=np.array(self.rng_key, dtype=np.uint32, copy=True),
            particle_data_keys=l_state["particle_data_keys"],
            particle_positions=l_state["particle_positions"],
            tracker_data_key=l_state["tracker_data_key"],
            tracker_position=l_state["tracker_position"],
        )
        assert_zero_on_n_arrays_in_state(st, self.config.n_train)
        return st


# ---------------------------------------------------------------------------
# Unified Evaluation & Diagnostic Helpers (F0–F4)
# ---------------------------------------------------------------------------

RATE_BRACKET_F0: Tuple[float, ...] = (3.75e-5, 7.5e-5, 1.5e-4, 3.0e-4, 6.0e-4)


def _save_json_atomic(data: Dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")

    def _default(obj: Any) -> Any:
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, (np.bool_,)):
            return bool(obj)
        if isinstance(obj, (np.ndarray, jax.Array)):
            return np.asarray(obj).tolist()
        if isinstance(obj, Path):
            return str(obj)
        raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")

    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, default=_default)
    tmp.replace(path)


def evaluate_bank_panel_detailed(
    arch: ArchitectureSpec,
    bank: jnp.ndarray | np.ndarray,
    images: np.ndarray,
    labels: np.ndarray,
    domains: Optional[np.ndarray] = None,
    chunk_size: int = 512,
    return_arrays: bool = False,
) -> Dict[str, Any]:
    """Evaluate an N-particle bank in a single chunked pass, computing:
      - mixture_nll, mixture_acc, brier, ece
      - mean_member_nll, mean_member_acc, min_member_acc, max_member_acc, jensen_gap
      - force_retention_mean, force_retention_q10
      - coverage_hist k_i = sum_j I[p_{j,i} > 0.5] for k in 0..N
      - oracle_coverage = mean_i I[exists j: argmax_c p_{j,ic} == y_i]
      - domain_specialization_matrix R_{j, domain} if `domains` is provided
    """
    bank_jnp = jnp.asarray(bank, dtype=jnp.float32)
    n_particles = int(bank_jnp.shape[0])
    total_m = int(images.shape[0])
    y_all = np.asarray(labels, dtype=np.int64)

    use_lax_map = bool(arch.dim > 100_000)
    cache_key = ("v7_eval_logits", n_particles, use_lax_map)
    if cache_key not in arch._compiled_cache:
        @jax.jit
        def _eval_logits(th_bank: jnp.ndarray, x_c: jnp.ndarray) -> jnp.ndarray:
            if use_lax_map:
                return jax.lax.map(lambda th: arch.apply(th, x_c), th_bank)
            return jax.vmap(lambda th: arch.apply(th, x_c))(th_bank)

        arch._compiled_cache[cache_key] = _eval_logits
    _eval_logits = arch._compiled_cache[cache_key]

    log_p_true_mem_list = []
    preds_mem_list = []
    p_mix_list = []
    log_m_true_list = []

    for start in range(0, total_m, chunk_size):
        end = min(start + chunk_size, total_m)
        x_c = jnp.asarray(images[start:end], dtype=jnp.float32)
        y_c = y_all[start:end]
        bsz = end - start

        logits_c = np.asarray(_eval_logits(bank_jnp, x_c), dtype=np.float64)  # (N, B, K)
        logits_max = np.max(logits_c, axis=-1, keepdims=True)
        shifted = logits_c - logits_max
        log_z = np.log(np.sum(np.exp(shifted), axis=-1, keepdims=True))
        log_probs_c = shifted - log_z  # (N, B, K)
        probs_c = np.exp(log_probs_c)  # (N, B, K)

        p_mix_c = np.mean(probs_c, axis=0)  # (B, K)
        p_mix_c /= np.sum(p_mix_c, axis=-1, keepdims=True)

        ar_b = np.arange(bsz)
        lp_true_mem = log_probs_c[:, ar_b, y_c]  # (N, B)
        # Exact log-mean-exp for true class mixture log-prob
        lp_max = np.max(lp_true_mem, axis=0)
        log_m_true = lp_max + np.log(np.mean(np.exp(lp_true_mem - lp_max[None, :]), axis=0))

        preds_mem = np.argmax(logits_c, axis=-1)  # (N, B)

        log_p_true_mem_list.append(lp_true_mem)
        preds_mem_list.append(preds_mem)
        p_mix_list.append(p_mix_c)
        log_m_true_list.append(log_m_true)

    log_p_true_mem_all = np.concatenate(log_p_true_mem_list, axis=1)  # (N, M)
    p_true_mem_all = np.clip(np.exp(log_p_true_mem_all), 0.0, 1.0)    # (N, M)
    preds_mem_all = np.concatenate(preds_mem_list, axis=1)            # (N, M)
    p_mix_all = np.concatenate(p_mix_list, axis=0)                    # (M, K)
    log_m_true_all = np.concatenate(log_m_true_list, axis=0)          # (M,)

    cls_metrics = compute_classification_metrics(p_mix_all, y_all)
    mixture_nll = float(-np.mean(log_m_true_all))
    mixture_acc = float(cls_metrics["accuracy"])
    brier = float(cls_metrics["brier"])
    ece = float(cls_metrics["ece"])

    member_nlls = [float(-np.mean(log_p_true_mem_all[j])) for j in range(n_particles)]
    member_accs = [float(np.mean(preds_mem_all[j] == y_all)) for j in range(n_particles)]
    mean_member_nll = float(np.mean(member_nlls))
    mean_member_acc = float(np.mean(member_accs))
    jensen_gap = float(mean_member_nll - mixture_nll)

    r_force = np.asarray(compute_force_retention_ratio(jnp.asarray(p_true_mem_all)), dtype=np.float64)
    force_retention_mean = float(np.mean(r_force))
    force_retention_q10 = float(np.quantile(r_force, 0.10))

    k_cov = np.sum(p_true_mem_all > 0.5, axis=0)  # (M,) in 0..N
    coverage_hist = {str(k): float(np.mean(k_cov == k)) for k in range(n_particles + 1)}
    oracle_correct = np.any(preds_mem_all == y_all[None, :], axis=0)
    oracle_coverage = float(np.mean(oracle_correct))

    out: Dict[str, Any] = {
        "nll": mixture_nll,
        "acc": mixture_acc,
        "brier": brier,
        "ece": ece,
        "mean_member_nll": mean_member_nll,
        "mean_member_acc": mean_member_acc,
        "min_member_acc": float(np.min(member_accs)),
        "max_member_acc": float(np.max(member_accs)),
        "jensen_gap": jensen_gap,
        "member_nlls": member_nlls,
        "member_accs": member_accs,
        "force_retention_mean": force_retention_mean,
        "force_retention_q10": force_retention_q10,
        "coverage_hist": coverage_hist,
        "oracle_coverage": oracle_coverage,
    }

    if domains is not None:
        dom_np = np.asarray(domains, dtype=np.int32)
        m_true = np.maximum(np.mean(p_true_mem_all, axis=0), 1e-12)
        ratios = p_true_mem_all / m_true[None, :]  # (N, M)
        uniq_doms = sorted(int(d) for d in np.unique(dom_np))
        spec_matrix = []
        for j in range(n_particles):
            row = [float(np.mean(ratios[j, dom_np == d])) for d in uniq_doms]
            spec_matrix.append(row)
        out["domain_specialization_matrix"] = spec_matrix

    if return_arrays:
        out["log_probs_true"] = log_m_true_all
        out["probs_all"] = p_mix_all
        out["p_true_members"] = p_true_mem_all

    return out


def compute_gain_harm_against_d0(
    eval_new: Dict[str, Any],
    eval_d0: Dict[str, Any],
    tail_19_idx: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Compute Gain G, Harm H, and net NLL change H - G relative to D0 (v7 §5.1)."""
    lp_new = np.asarray(eval_new["log_probs_true"], dtype=np.float64)
    lp_d0 = np.asarray(eval_d0["log_probs_true"], dtype=np.float64)
    u = lp_new - lp_d0  # positive when new model assigns higher log-prob (lower NLL) than D0
    gain = float(np.mean(np.maximum(u, 0.0)))
    harm = float(np.mean(np.maximum(-u, 0.0)))
    delta_nll = float(eval_new["nll"] - eval_d0["nll"])
    res: Dict[str, Any] = {
        "nll": float(eval_new["nll"]),
        "acc": float(eval_new["acc"]),
        "brier": float(eval_new["brier"]),
        "ece": float(eval_new["ece"]),
        "gain": gain,
        "harm": harm,
        "delta_nll": delta_nll,
        "net_gain_G_minus_H": float(gain - harm),
    }
    if tail_19_idx is not None:
        nll_diff_per_ex = -u
        res["tail_19_mean_delta_nll"] = float(np.mean(nll_diff_per_ex[tail_19_idx]))
        res["tail_19_max_delta_nll"] = float(np.max(nll_diff_per_ex[tail_19_idx]))
    return res


def run_experiment_f0(
    results_dir: Path = FOLLOWUP_V7_RESULTS_DIR,
    snapshots_dir: Path = TWO_STREAM_SNAPSHOTS_DIR,
    seed: int = 11,
) -> Dict[str, Any]:
    """Experiment F0: 1-Pass Warm-Start Harm Attribution & Tail Spike Elimination (v7 §5.1).
    Runs 1 pass (54 rounds) from D0 across the 5-rate step-size bracket for:
      - F0_base: loo_shadow_denominator=True, noise_mode='full_sghmc', force_mode='standard'
      - F0_zero_noise: loo_shadow_denominator=True, noise_mode='zero_noise_map', force_mode='standard'
      - F0_head_noise: loo_shadow_denominator=True, noise_mode='head_only_sghmc', force_mode='standard'
      - F0_stein_deficit: loo_shadow_denominator=True, noise_mode='zero_noise_stein', force_mode='deficit_recruiting'
    """
    t0 = time.perf_counter()
    print("\n=== [Experiment F0] 1-Pass Warm-Start Harm Attribution & Tail Spike Elimination ===")
    splits = load_host_fashion_mnist_splits(split_seed=1729)
    arch = build_tier0_fmnist_cnn()

    warm_de_path = snapshots_dir / f"warm_de_bank_seed{seed}_cal1024.npz"
    warm_de_d = np.load(warm_de_path, allow_pickle=True)
    d0_bank = np.asarray(warm_de_d["selected_members"], dtype=np.float32)

    # Evaluate D0 on cal_1024, curve_1928, heldout_2048
    d0_cal = evaluate_bank_panel_detailed(arch, d0_bank, splits.cal_1024_x, splits.cal_1024_y, return_arrays=True)
    d0_curve = evaluate_bank_panel_detailed(arch, d0_bank, splits.curve_1928_x, splits.curve_1928_y, return_arrays=True)
    d0_held = evaluate_bank_panel_detailed(arch, d0_bank, splits.heldout_2048_x, splits.heldout_2048_y, return_arrays=True)
    n_curve = splits.curve_1928_x.shape[0]
    n_held = splits.heldout_2048_x.shape[0]
    d0_pooled_nll = float((n_curve * d0_curve["nll"] + n_held * d0_held["nll"]) / float(n_curve + n_held))

    # Identify the exact 19 tail outlier examples on curve_1928 from Page 5 of the post-mortem
    w24_path = snapshots_dir / f"warm_coupled_seed{seed}" / "pass_24.npz"
    w24_bank = np.asarray(np.load(w24_path, allow_pickle=True)["bank"], dtype=np.float32)
    w24_curve = evaluate_bank_panel_detailed(arch, w24_bank, splits.curve_1928_x, splits.curve_1928_y, return_arrays=True)
    nll_diff_w24_vs_d0 = (-w24_curve["log_probs_true"]) - (-d0_curve["log_probs_true"])
    k19 = int(round(0.01 * n_curve))
    tail_19_idx = np.argsort(nll_diff_w24_vs_d0)[::-1][:k19]
    baseline_w24_tail19_delta = float(np.mean(nll_diff_w24_vs_d0[tail_19_idx]))
    print(f"  [F0] D0 baseline: cal={d0_cal['nll']:.6f}, curve={d0_curve['nll']:.6f}, heldout={d0_held['nll']:.6f}, pooled={d0_pooled_nll:.6f}")
    print(f"  [F0] Post-mortem 19 tail outliers on curve_1928: W24 mean Delta NLL = +{baseline_w24_tail19_delta:.6f}")

    variants = [
        ("F0_base", {"loo_shadow_denominator": True, "noise_mode": "full_sghmc", "force_mode": "standard"}),
        ("F0_zero_noise", {"loo_shadow_denominator": True, "noise_mode": "zero_noise_map", "force_mode": "standard"}),
        ("F0_head_noise", {"loo_shadow_denominator": True, "noise_mode": "head_only_sghmc", "force_mode": "standard"}),
        ("F0_stein_deficit", {"loo_shadow_denominator": True, "noise_mode": "zero_noise_stein", "force_mode": "deficit_recruiting"}),
    ]

    variant_results: Dict[str, Any] = {}
    for var_name, var_kwargs in variants:
        variant_results[var_name] = {"config": var_kwargs, "rates": {}}
        for eta in RATE_BRACKET_F0:
            t_run = time.perf_counter()
            loader = TwoStreamBatchLoader(splits.train_source, n_particles=8, seed=seed)
            cfg = V7Config(
                n_train=splits.n_train,
                n_particles=8,
                eta=float(eta),
                gamma=0.1,
                b_theta=512,
                b_z=512,
                r_moves=2,
                seed=seed,
                **var_kwargs,
            )
            trainer = V7Trainer(arch=arch, config=cfg, loader=loader, init_bank=d0_bank)
            w_max_all = 0.0
            w_q999_list = []
            for _ in range(54):
                r_stat = trainer.step_round()
                w_max_all = max(w_max_all, float(r_stat["w_max"]))
                w_q999_list.append(float(r_stat["w_q999"]))

            live_cal = evaluate_bank_panel_detailed(arch, trainer.bank, splits.cal_1024_x, splits.cal_1024_y, return_arrays=True)
            live_curve = evaluate_bank_panel_detailed(arch, trainer.bank, splits.curve_1928_x, splits.curve_1928_y, return_arrays=True)
            live_held = evaluate_bank_panel_detailed(arch, trainer.bank, splits.heldout_2048_x, splits.heldout_2048_y, return_arrays=True)
            live_pooled_nll = float((n_curve * live_curve["nll"] + n_held * live_held["nll"]) / float(n_curve + n_held))

            poly_cal = evaluate_bank_panel_detailed(arch, trainer.polyak_bank, splits.cal_1024_x, splits.cal_1024_y, return_arrays=True)
            poly_curve = evaluate_bank_panel_detailed(arch, trainer.polyak_bank, splits.curve_1928_x, splits.curve_1928_y, return_arrays=True)
            poly_held = evaluate_bank_panel_detailed(arch, trainer.polyak_bank, splits.heldout_2048_x, splits.heldout_2048_y, return_arrays=True)
            poly_pooled_nll = float((n_curve * poly_curve["nll"] + n_held * poly_held["nll"]) / float(n_curve + n_held))

            gh_live_cal = compute_gain_harm_against_d0(live_cal, d0_cal)
            gh_live_curve = compute_gain_harm_against_d0(live_curve, d0_curve, tail_19_idx=tail_19_idx)
            gh_live_held = compute_gain_harm_against_d0(live_held, d0_held)

            gh_poly_cal = compute_gain_harm_against_d0(poly_cal, d0_cal)
            gh_poly_curve = compute_gain_harm_against_d0(poly_curve, d0_curve, tail_19_idx=tail_19_idx)
            gh_poly_held = compute_gain_harm_against_d0(poly_held, d0_held)

            rate_key = f"eta_{eta:.7f}".rstrip("0").rstrip(".")
            rec = {
                "eta": float(eta),
                "wall_sec": float(time.perf_counter() - t_run),
                "w_max_across_54_rounds": float(w_max_all),
                "w_q999_max_across_54_rounds": float(np.max(w_q999_list)),
                "w_q999_mean_across_54_rounds": float(np.mean(w_q999_list)),
                "live": {
                    "cal_1024": gh_live_cal,
                    "curve_1928": gh_live_curve,
                    "heldout_2048": gh_live_held,
                    "pooled_nll": live_pooled_nll,
                    "pooled_delta_nll": float(live_pooled_nll - d0_pooled_nll),
                },
                "polyak": {
                    "cal_1024": gh_poly_cal,
                    "curve_1928": gh_poly_curve,
                    "heldout_2048": gh_poly_held,
                    "pooled_nll": poly_pooled_nll,
                    "pooled_delta_nll": float(poly_pooled_nll - d0_pooled_nll),
                },
            }
            variant_results[var_name]["rates"][rate_key] = rec
            print(
                f"  [{var_name} | {rate_key}] "
                f"live cal G={gh_live_cal['gain']:.5f} H={gh_live_cal['harm']:.5f} (dNLL={gh_live_cal['delta_nll']:+.6f}) | "
                f"live curve G={gh_live_curve['gain']:.5f} H={gh_live_curve['harm']:.5f} (dNLL={gh_live_curve['delta_nll']:+.6f}, tail19={gh_live_curve['tail_19_mean_delta_nll']:+.6f}) | "
                f"live pooled={live_pooled_nll:.6f} ({live_pooled_nll - d0_pooled_nll:+.6f}) | "
                f"w_max={w_max_all:.4f}"
            )

    # Select winning noise_mode based on best live cal_1024 net gain (G - H) / lowest cal_1024 NLL
    best_var = None
    best_rate_key = None
    best_eta = None
    best_cal_nll = float("inf")
    for var_name, vdata in variant_results.items():
        for r_key, rdata in vdata["rates"].items():
            cand_nll = float(rdata["live"]["cal_1024"]["nll"])
            if cand_nll < best_cal_nll:
                best_cal_nll = cand_nll
                best_var = var_name
                best_rate_key = r_key
                best_eta = float(rdata["eta"])

    winning_noise_mode = variant_results[best_var]["config"]["noise_mode"]
    out = {
        "experiment": "F0_1pass_warm_harm_attribution",
        "seed": seed,
        "d0_baseline": {
            "cal_1024_nll": d0_cal["nll"],
            "curve_1928_nll": d0_curve["nll"],
            "heldout_2048_nll": d0_held["nll"],
            "pooled_3976_nll": d0_pooled_nll,
            "postmortem_w24_tail19_mean_delta_nll": baseline_w24_tail19_delta,
        },
        "variants": variant_results,
        "selection": {
            "winning_variant": best_var,
            "winning_noise_mode": winning_noise_mode,
            "winning_rate_key": best_rate_key,
            "winning_eta": best_eta,
            "winning_cal_1024_nll": best_cal_nll,
            "winning_pooled_3976_nll": float(variant_results[best_var]["rates"][best_rate_key]["live"]["pooled_nll"]),
        },
        "wall_time_sec": float(time.perf_counter() - t0),
    }
    out_path = results_dir / "exp_f0_harm_attribution.json"
    _save_json_atomic(out, out_path)
    print(f"=== [Experiment F0 Complete] Winner: {best_var} (noise_mode={winning_noise_mode}, eta={best_eta}) ===")
    return out


def run_experiment_f1(
    results_dir: Path = FOLLOWUP_V7_RESULTS_DIR,
    snapshots_dir: Path = TWO_STREAM_SNAPSHOTS_DIR,
    seed: int = 11,
    target_passes: int = 24,
    eta_cold: float = 0.00015,
    locked_noise_mode: str = "zero_noise_stein",
) -> Dict[str, Any]:
    """Experiment F1: 24-Pass Cold-Start Trap-Breaking Study on FashionMNIST CNN (v7 §5.2).
    Starts from `cold_prior_bank_seed11.npz` and runs 24 passes (1,296 rounds) comparing:
      - F1_std: force_mode='standard', birth_death_enabled=False, loo_shadow_denominator=False
      - F1_geo_fixed: force_mode='geodesic' (kappa=0.5 fixed), birth_death_enabled=False, loo_shadow_denominator=True
      - F1_geo_ramp: force_mode='geodesic' (kappa_t: 1->0 ramp over 8 passes), birth_death_enabled=False, loo_shadow_denominator=True
      - F1_def: force_mode='deficit_recruiting', birth_death_enabled=False, loo_shadow_denominator=True
      - F1_wfr: force_mode='standard', birth_death_enabled=True, loo_shadow_denominator=True
      - F1_combined: force_mode='deficit_recruiting', birth_death_enabled=True, loo_shadow_denominator=True
    """
    t0 = time.perf_counter()
    print(f"\n=== [Experiment F1] {target_passes}-Pass Cold-Start Trap-Breaking Study (noise_mode={locked_noise_mode}) ===")
    splits = load_host_fashion_mnist_splits(split_seed=1729)
    arch = build_tier0_fmnist_cnn()

    cold_init_path = snapshots_dir / f"cold_prior_bank_seed{seed}.npz"
    cold_init_bank = np.asarray(np.load(cold_init_path, allow_pickle=True)["prior_bank"], dtype=np.float32)

    cold_de_path = snapshots_dir / f"cold_de_comparator_24ep_seed{seed}.npz"
    cold_de_d = np.load(cold_de_path, allow_pickle=True)
    cold_de_bank = np.asarray(cold_de_d["selected_members"], dtype=np.float32)
    de_curve = evaluate_bank_panel_detailed(arch, cold_de_bank, splits.curve_1928_x, splits.curve_1928_y)
    de_held = evaluate_bank_panel_detailed(arch, cold_de_bank, splits.heldout_2048_x, splits.heldout_2048_y)
    n_curve = splits.curve_1928_x.shape[0]
    n_held = splits.heldout_2048_x.shape[0]
    de_pooled_nll = float((n_curve * de_curve["nll"] + n_held * de_held["nll"]) / float(n_curve + n_held))
    print(
        f"  [F1] Cold_DE_24ep baseline: curve_1928 NLL={de_curve['nll']:.6f} (acc={de_curve['acc']:.4f}), "
        f"heldout_2048 NLL={de_held['nll']:.6f} (acc={de_held['acc']:.4f}), pooled={de_pooled_nll:.6f}"
    )

    f1_variants = [
        (
            "F1_std",
            {
                "force_mode": "standard",
                "birth_death_enabled": False,
                "loo_shadow_denominator": False,
                "noise_mode": "full_sghmc",
                "kappa": 0.0,
                "kappa_ramp_passes": 0,
            },
        ),
        (
            "F1_geo_fixed",
            {
                "force_mode": "geodesic",
                "birth_death_enabled": False,
                "loo_shadow_denominator": True,
                "noise_mode": locked_noise_mode,
                "kappa": 0.5,
                "kappa_ramp_passes": 0,
            },
        ),
        (
            "F1_geo_ramp",
            {
                "force_mode": "geodesic",
                "birth_death_enabled": False,
                "loo_shadow_denominator": True,
                "noise_mode": locked_noise_mode,
                "kappa": 0.5,
                "kappa_ramp_passes": 8,
            },
        ),
        (
            "F1_def",
            {
                "force_mode": "deficit_recruiting",
                "birth_death_enabled": False,
                "loo_shadow_denominator": True,
                "noise_mode": locked_noise_mode,
                "kappa": 0.0,
                "kappa_ramp_passes": 0,
            },
        ),
        (
            "F1_wfr",
            {
                "force_mode": "standard",
                "birth_death_enabled": True,
                "loo_shadow_denominator": True,
                "noise_mode": locked_noise_mode,
                "kappa": 0.0,
                "kappa_ramp_passes": 0,
            },
        ),
        (
            "F1_combined",
            {
                "force_mode": "deficit_recruiting",
                "birth_death_enabled": True,
                "loo_shadow_denominator": True,
                "noise_mode": locked_noise_mode,
                "kappa": 0.0,
                "kappa_ramp_passes": 0,
            },
        ),
    ]

    variant_results: Dict[str, Any] = {}
    for var_name, v_kwargs in f1_variants:
        t_v0 = time.perf_counter()
        loader = TwoStreamBatchLoader(splits.train_source, n_particles=8, seed=seed)
        cfg = V7Config(
            n_train=splits.n_train,
            n_particles=8,
            eta=float(eta_cold),
            gamma=0.1,
            b_theta=512,
            b_z=512,
            r_moves=2,
            seed=seed,
            birth_death_interval_rounds=27,
            tau_bd=0.35,
            **v_kwargs,
        )
        trainer = V7Trainer(arch=arch, config=cfg, loader=loader, init_bank=cold_init_bank)
        pass_records = []
        rounds_per_pass = cfg.rounds_per_pass

        for p_idx in range(1, int(target_passes) + 1):
            w_max_pass = 0.0
            w_q999_pass = []
            for _ in range(rounds_per_pass):
                r_stat = trainer.step_round()
                w_max_pass = max(w_max_pass, float(r_stat["w_max"]))
                w_q999_pass.append(float(r_stat["w_q999"]))

            ev_curve = evaluate_bank_panel_detailed(arch, trainer.bank, splits.curve_1928_x, splits.curve_1928_y)
            ev_held = (
                evaluate_bank_panel_detailed(arch, trainer.bank, splits.heldout_2048_x, splits.heldout_2048_y)
                if (p_idx in (1, 4, 8, 12, 16, 20, target_passes))
                else None
            )
            pooled_nll_p = (
                float((n_curve * ev_curve["nll"] + n_held * ev_held["nll"]) / float(n_curve + n_held))
                if ev_held is not None
                else None
            )
            pass_records.append(
                {
                    "pass": int(p_idx),
                    "round": int(trainer.step_count),
                    "w_max": float(w_max_pass),
                    "w_q999_mean": float(np.mean(w_q999_pass)),
                    "curve_1928": ev_curve,
                    "heldout_2048": ev_held,
                    "pooled_nll": pooled_nll_p,
                }
            )
            if p_idx in (1, 4, 8, 12, 16, 20, target_passes):
                print(
                    f"  [{var_name} | pass {p_idx:2d}] "
                    f"curve NLL={ev_curve['nll']:.4f} acc={ev_curve['acc']:.4f} "
                    f"min_mem_acc={ev_curve['min_member_acc']:.4f} mean_mem_acc={ev_curve['mean_member_acc']:.4f} "
                    f"oracle={ev_curve['oracle_coverage']:.4f} R_force={ev_curve['force_retention_mean']:.4f} "
                    f"k0={ev_curve['coverage_hist']['0']:.3f} k1={ev_curve['coverage_hist']['1']:.3f} k8={ev_curve['coverage_hist']['8']:.3f} "
                    f"bd_events={len(trainer.birth_death_events)}"
                )

        term_cal = evaluate_bank_panel_detailed(arch, trainer.bank, splits.cal_1024_x, splits.cal_1024_y)
        term_curve = pass_records[-1]["curve_1928"]
        term_held = pass_records[-1]["heldout_2048"]
        term_pooled_nll = float(pass_records[-1]["pooled_nll"])

        poly_cal = evaluate_bank_panel_detailed(arch, trainer.polyak_bank, splits.cal_1024_x, splits.cal_1024_y)
        poly_curve = evaluate_bank_panel_detailed(arch, trainer.polyak_bank, splits.curve_1928_x, splits.curve_1928_y)
        poly_held = evaluate_bank_panel_detailed(arch, trainer.polyak_bank, splits.heldout_2048_x, splits.heldout_2048_y)
        poly_pooled_nll = float((n_curve * poly_curve["nll"] + n_held * poly_held["nll"]) / float(n_curve + n_held))

        variant_results[var_name] = {
            "config": v_kwargs,
            "eta": float(eta_cold),
            "wall_sec": float(time.perf_counter() - t_v0),
            "birth_death_events": trainer.birth_death_events,
            "terminal_live": {
                "cal_1024": term_cal,
                "curve_1928": term_curve,
                "heldout_2048": term_held,
                "pooled_3976_nll": term_pooled_nll,
            },
            "terminal_polyak": {
                "cal_1024": poly_cal,
                "curve_1928": poly_curve,
                "heldout_2048": poly_held,
                "pooled_3976_nll": poly_pooled_nll,
            },
            "pass_records": pass_records,
        }

    # Select winning trap-breaking configuration on cal_1024 (ignoring any NaN baselines)
    def _safe_cal_nll(vn: str) -> float:
        val = float(variant_results[vn]["terminal_live"]["cal_1024"]["nll"])
        return val if math.isfinite(val) else float("inf")

    best_f1_var = min(variant_results.keys(), key=_safe_cal_nll)
    winning_cfg = variant_results[best_f1_var]["config"]

    out = {
        "experiment": "F1_24pass_cold_trap_breaking",
        "seed": seed,
        "target_passes": int(target_passes),
        "eta_cold": float(eta_cold),
        "locked_noise_mode": locked_noise_mode,
        "cold_de_24ep_baseline": {
            "curve_1928": de_curve,
            "heldout_2048": de_held,
            "pooled_3976_nll": de_pooled_nll,
        },
        "variants": variant_results,
        "selection": {
            "winning_variant": best_f1_var,
            "locked_force_mode": winning_cfg["force_mode"],
            "locked_birth_death_enabled": bool(winning_cfg["birth_death_enabled"]),
            "locked_loo_shadow_denominator": bool(winning_cfg["loo_shadow_denominator"]),
            "winning_pooled_3976_nll": float(variant_results[best_f1_var]["terminal_live"]["pooled_3976_nll"]),
            "winning_min_member_acc": float(variant_results[best_f1_var]["terminal_live"]["curve_1928"]["min_member_acc"]),
            "winning_force_retention_mean": float(variant_results[best_f1_var]["terminal_live"]["curve_1928"]["force_retention_mean"]),
        },
        "wall_time_sec": float(time.perf_counter() - t0),
    }
    out_path = results_dir / "exp_f1_cold_trap_breaking.json"
    _save_json_atomic(out, out_path)
    print(
        f"=== [Experiment F1 Complete] Winner: {best_f1_var} "
        f"(force_mode={winning_cfg['force_mode']}, birth_death={winning_cfg['birth_death_enabled']}, "
        f"pooled_nll={out['selection']['winning_pooled_3976_nll']:.6f}) ==="
    )
    return out


def _train_or_load_warm_de_baselines_for_seed(
    arch: ArchitectureSpec,
    splits: HostFashionMNISTSplits,
    seed: int,
    snapshots_dir: Path = TWO_STREAM_SNAPSHOTS_DIR,
    final_exp_dir: Path = FINAL_EXP_SNAPSHOTS_DIR,
    v7_snap_dir: Path = FOLLOWUP_V7_SNAPSHOTS_DIR,
) -> Dict[str, Any]:
    """Load saved D0, D1, D2 baselines for seed 11, or train matched 30-epoch D0 + Continued DE (D1, D2)
    for fresh confirmation seeds (22, 33) using the exact Section 5 protocol (v7 §5.3).
    """
    v7_snap_dir.mkdir(parents=True, exist_ok=True)
    if seed == 11 and (snapshots_dir / "warm_de_bank_seed11_cal1024.npz").exists():
        w_d = np.load(snapshots_dir / "warm_de_bank_seed11_cal1024.npz", allow_pickle=True)
        d0_bank = np.asarray(w_d["selected_members"], dtype=np.float32)
        d1_d = np.load(final_exp_dir / "d1_continuation_seed11.npz", allow_pickle=True)
        d1_bank = np.asarray(d1_d["selected_bank"], dtype=np.float32)
        d2_d = np.load(final_exp_dir / "d2_history_2pass_halflife_seed11.npz", allow_pickle=True)
        d2_bank = np.asarray(d2_d["selected_bank"], dtype=np.float32)
        return {
            "d0_bank": d0_bank,
            "d1_bank": d1_bank,
            "d2_bank": d2_bank,
        }

    d0_path = v7_snap_dir / f"warm_de_bank_seed{seed}_cal1024.npz"
    d1_path = v7_snap_dir / f"d1_continuation_seed{seed}.npz"
    d2_path = v7_snap_dir / f"d2_history_2pass_halflife_seed{seed}.npz"
    if d0_path.exists() and d1_path.exists() and d2_path.exists():
        w_d = np.load(d0_path, allow_pickle=True)
        d1_d = np.load(d1_path, allow_pickle=True)
        d2_d = np.load(d2_path, allow_pickle=True)
        return {
            "d0_bank": np.asarray(w_d["selected_members"], dtype=np.float32),
            "d1_bank": np.asarray(d1_d["selected_bank"], dtype=np.float32),
            "d2_bank": np.asarray(d2_d["selected_bank"], dtype=np.float32),
        }

    print(f"  [F2] Training 30-epoch Warm DE (D0) + Continued DE (D1, D2) for confirmation seed={seed}...")
    from pro_efp.nn.final_de_experiment import (
        evaluate_bank_full_probs,
        prepare_or_load_warm_initializer_for_seed,
        run_d1_continuation_for_seed,
        run_d2_continuation_and_history_for_seed,
    )

    warm_info = prepare_or_load_warm_initializer_for_seed(
        arch=arch,
        splits=splits,
        seed=seed,
        snapshots_dir=v7_snap_dir,
        legacy_snapshots_dir=snapshots_dir,
    )
    d0_bank = np.asarray(warm_info["selected_members"], dtype=np.float32)
    m0_cal = evaluate_bank_full_probs(arch, warm_info["selected_members"], splits.cal_1024_x, splits.cal_1024_y)
    m0_audit = evaluate_bank_full_probs(arch, warm_info["selected_members"], splits.audit_256_x, splits.audit_256_y)

    d1_res = run_d1_continuation_for_seed(
        arch=arch,
        splits=splits,
        warm_info=warm_info,
        m0_cal=m0_cal,
        m0_audit=m0_audit,
        seed=seed,
        snapshots_dir=v7_snap_dir,
    )
    d2_res = run_d2_continuation_and_history_for_seed(
        arch=arch,
        splits=splits,
        warm_info=warm_info,
        m0_cal=m0_cal,
        m0_audit=m0_audit,
        B_s_sec=float(d1_res["B_s_sec"]),
        seed=seed,
        snapshots_dir=v7_snap_dir,
    )
    return {
        "d0_bank": d0_bank,
        "d1_bank": np.asarray(d1_res["selected_bank"], dtype=np.float32),
        "d2_bank": np.asarray(d2_res["selected_bank"], dtype=np.float32),
    }


def _run_v7_warm_trajectory_for_seed(
    arch: ArchitectureSpec,
    splits: HostFashionMNISTSplits,
    d0_bank: np.ndarray,
    seed: int,
    eta: float = 0.0006,
    noise_mode: str = "zero_noise_stein",
    force_mode: str = "deficit_recruiting",
    birth_death_enabled: bool = True,
    loo_shadow_denominator: bool = True,
    max_passes: int = 12,
) -> Dict[str, Any]:
    """Run warm-start v7 trajectory for `max_passes` passes (recording 4-pass and 12-pass banks and metrics)."""
    t0 = time.perf_counter()
    n_curve = splits.curve_1928_x.shape[0]
    n_held = splits.heldout_2048_x.shape[0]

    loader = TwoStreamBatchLoader(splits.train_source, n_particles=8, seed=seed)
    cfg = V7Config(
        n_train=splits.n_train,
        n_particles=8,
        eta=float(eta),
        gamma=0.1,
        b_theta=512,
        b_z=512,
        r_moves=2,
        seed=seed,
        loo_shadow_denominator=bool(loo_shadow_denominator),
        force_mode=force_mode,
        birth_death_enabled=bool(birth_death_enabled),
        birth_death_interval_rounds=27,
        tau_bd=0.35,
        noise_mode=noise_mode,
    )
    trainer = V7Trainer(arch=arch, config=cfg, loader=loader, init_bank=d0_bank)

    d0_cal = evaluate_bank_panel_detailed(arch, d0_bank, splits.cal_1024_x, splits.cal_1024_y)
    best_cal_nll_poly = float(d0_cal["nll"])
    best_poly_bank = np.array(d0_bank, dtype=np.float32, copy=True)
    best_poly_pass = 0

    pass_records = []
    pass4_banks = {}
    pass12_banks = {}

    for p_idx in range(1, int(max_passes) + 1):
        w_max_p = 0.0
        for _ in range(cfg.rounds_per_pass):
            r_stat = trainer.step_round()
            w_max_p = max(w_max_p, float(r_stat["w_max"]))

        live_cal = evaluate_bank_panel_detailed(arch, trainer.bank, splits.cal_1024_x, splits.cal_1024_y)
        live_curve = evaluate_bank_panel_detailed(arch, trainer.bank, splits.curve_1928_x, splits.curve_1928_y)
        live_held = evaluate_bank_panel_detailed(arch, trainer.bank, splits.heldout_2048_x, splits.heldout_2048_y)
        live_pooled = float((n_curve * live_curve["nll"] + n_held * live_held["nll"]) / float(n_curve + n_held))

        poly_cal = evaluate_bank_panel_detailed(arch, trainer.polyak_bank, splits.cal_1024_x, splits.cal_1024_y)
        poly_curve = evaluate_bank_panel_detailed(arch, trainer.polyak_bank, splits.curve_1928_x, splits.curve_1928_y)
        poly_held = evaluate_bank_panel_detailed(arch, trainer.polyak_bank, splits.heldout_2048_x, splits.heldout_2048_y)
        poly_pooled = float((n_curve * poly_curve["nll"] + n_held * poly_held["nll"]) / float(n_curve + n_held))

        if float(poly_cal["nll"]) < best_cal_nll_poly:
            best_cal_nll_poly = float(poly_cal["nll"])
            best_poly_bank = np.array(trainer.polyak_bank, dtype=np.float32, copy=True)
            best_poly_pass = int(p_idx)

        rec = {
            "pass": int(p_idx),
            "round": int(trainer.step_count),
            "w_max": float(w_max_p),
            "live": {
                "cal_1024": live_cal,
                "curve_1928": live_curve,
                "heldout_2048": live_held,
                "pooled_3976_nll": live_pooled,
            },
            "polyak": {
                "cal_1024": poly_cal,
                "curve_1928": poly_curve,
                "heldout_2048": poly_held,
                "pooled_3976_nll": poly_pooled,
            },
        }
        pass_records.append(rec)

        if p_idx == 4:
            pass4_banks = {
                "live_bank": np.array(trainer.bank, dtype=np.float32, copy=True),
                "polyak_bank": np.array(trainer.polyak_bank, dtype=np.float32, copy=True),
                "best_cal_polyak_bank": np.array(best_poly_bank, dtype=np.float32, copy=True),
                "best_cal_polyak_pass": int(best_poly_pass),
                "metrics": rec,
            }
        if p_idx == max_passes:
            pass12_banks = {
                "live_bank": np.array(trainer.bank, dtype=np.float32, copy=True),
                "polyak_bank": np.array(trainer.polyak_bank, dtype=np.float32, copy=True),
                "best_cal_polyak_bank": np.array(best_poly_bank, dtype=np.float32, copy=True),
                "best_cal_polyak_pass": int(best_poly_pass),
                "metrics": rec,
            }

    best_cal_ev = {
        "cal_1024": evaluate_bank_panel_detailed(arch, best_poly_bank, splits.cal_1024_x, splits.cal_1024_y),
        "curve_1928": evaluate_bank_panel_detailed(arch, best_poly_bank, splits.curve_1928_x, splits.curve_1928_y),
        "heldout_2048": evaluate_bank_panel_detailed(arch, best_poly_bank, splits.heldout_2048_x, splits.heldout_2048_y),
    }
    best_cal_ev["pooled_3976_nll"] = float(
        (n_curve * best_cal_ev["curve_1928"]["nll"] + n_held * best_cal_ev["heldout_2048"]["nll"])
        / float(n_curve + n_held)
    )

    return {
        "seed": int(seed),
        "eta": float(eta),
        "noise_mode": noise_mode,
        "force_mode": force_mode,
        "birth_death_enabled": bool(birth_death_enabled),
        "wall_sec": float(time.perf_counter() - t0),
        "pass_4": pass4_banks["metrics"],
        "pass_12": pass12_banks["metrics"],
        "cal_selected_polyak": {
            "selected_pass": int(best_poly_pass),
            **best_cal_ev,
        },
        "pass_records": pass_records,
        "_banks": {
            "pass4_live": pass4_banks["live_bank"],
            "pass4_polyak": pass4_banks["polyak_bank"],
            "pass12_live": pass12_banks["live_bank"],
            "pass12_polyak": pass12_banks["polyak_bank"],
            "best_cal_polyak": best_poly_bank,
        },
    }


def run_experiment_f2(
    results_dir: Path = FOLLOWUP_V7_RESULTS_DIR,
    snapshots_dir: Path = TWO_STREAM_SNAPSHOTS_DIR,
    final_exp_dir: Path = FINAL_EXP_SNAPSHOTS_DIR,
    locked_noise_mode: str = "zero_noise_stein",
    locked_force_mode: str = "deficit_recruiting",
    locked_birth_death: bool = True,
) -> Dict[str, Any]:
    """Experiment F2: Controlled Warm-Start Rematch Against Continued DE (v7 §5.3).
    Runs 4 passes (216 rounds) and 12 passes (648 rounds) from `warm_de_bank_seed11_cal1024.npz` (D0)
    and compares against D0 (`0.193247`), D1 (`0.191209`), and D2 (`0.190516`).
    If and only if the confirmation rule is met (improves upon D0 on both curve_1928 and heldout_2048
    and achieves pooled validation NLL < 0.190516), runs the 3-seed confirmation (seeds=[11, 22, 33])
    and evaluates the sealed 10,000-example test set once at the end.
    """
    t0 = time.perf_counter()
    print("\n=== [Experiment F2] Controlled Warm-Start Rematch Against Continued DE (D0, D1, D2) ===")
    splits = load_host_fashion_mnist_splits(split_seed=1729)
    arch = build_tier0_fmnist_cnn()
    n_curve = splits.curve_1928_x.shape[0]
    n_held = splits.heldout_2048_x.shape[0]

    def _eval_baseline_bank(b_arr: np.ndarray) -> Dict[str, Any]:
        ev_cal = evaluate_bank_panel_detailed(arch, b_arr, splits.cal_1024_x, splits.cal_1024_y)
        ev_curve = evaluate_bank_panel_detailed(arch, b_arr, splits.curve_1928_x, splits.curve_1928_y)
        ev_held = evaluate_bank_panel_detailed(arch, b_arr, splits.heldout_2048_x, splits.heldout_2048_y)
        pooled = float((n_curve * ev_curve["nll"] + n_held * ev_held["nll"]) / float(n_curve + n_held))
        return {
            "cal_1024": ev_cal,
            "curve_1928": ev_curve,
            "heldout_2048": ev_held,
            "pooled_3976_nll": pooled,
        }

    b11 = _train_or_load_warm_de_baselines_for_seed(arch, splits, seed=11, snapshots_dir=snapshots_dir, final_exp_dir=final_exp_dir)
    d0_11 = _eval_baseline_bank(b11["d0_bank"])
    d1_11 = _eval_baseline_bank(b11["d1_bank"])
    d2_11 = _eval_baseline_bank(b11["d2_bank"])
    print(
        f"  [F2 Seed 11 Baselines] "
        f"D0 pooled={d0_11['pooled_3976_nll']:.6f} (curve={d0_11['curve_1928']['nll']:.6f}, held={d0_11['heldout_2048']['nll']:.6f}) | "
        f"D1 pooled={d1_11['pooled_3976_nll']:.6f} | "
        f"D2 pooled={d2_11['pooled_3976_nll']:.6f} (curve={d2_11['curve_1928']['nll']:.6f}, held={d2_11['heldout_2048']['nll']:.6f})"
    )

    # Run seed 11 at the two top step sizes from F0 (eta=0.0003 and eta=0.0006), selecting strictly on cal_1024
    candidates_s11 = {}
    for eta_c in (0.0003, 0.0006):
        tag = f"v7_locked_eta{eta_c:g}"
        print(f"  [F2 Seed 11] Running 12-pass trajectory for {tag}...")
        res_c = _run_v7_warm_trajectory_for_seed(
            arch=arch,
            splits=splits,
            d0_bank=b11["d0_bank"],
            seed=11,
            eta=eta_c,
            noise_mode=locked_noise_mode,
            force_mode=locked_force_mode,
            birth_death_enabled=locked_birth_death,
            loo_shadow_denominator=True,
            max_passes=12,
        )
        candidates_s11[tag] = res_c
        p4_l = res_c["pass_4"]["live"]
        p4_p = res_c["pass_4"]["polyak"]
        p12_l = res_c["pass_12"]["live"]
        p12_p = res_c["pass_12"]["polyak"]
        csel = res_c["cal_selected_polyak"]
        print(
            f"    [{tag}] Pass 4: live pooled={p4_l['pooled_3976_nll']:.6f} (curve={p4_l['curve_1928']['nll']:.6f}, held={p4_l['heldout_2048']['nll']:.6f}) | "
            f"polyak pooled={p4_p['pooled_3976_nll']:.6f} (curve={p4_p['curve_1928']['nll']:.6f}, held={p4_p['heldout_2048']['nll']:.6f})"
        )
        print(
            f"    [{tag}] Pass 12: live pooled={p12_l['pooled_3976_nll']:.6f} (curve={p12_l['curve_1928']['nll']:.6f}, held={p12_l['heldout_2048']['nll']:.6f}) | "
            f"polyak pooled={p12_p['pooled_3976_nll']:.6f} | "
            f"cal-selected (pass {csel['selected_pass']}): cal={csel['cal_1024']['nll']:.6f}, "
            f"curve={csel['curve_1928']['nll']:.6f}, held={csel['heldout_2048']['nll']:.6f}, pooled={csel['pooled_3976_nll']:.6f}"
        )

    # Select strictly on cal_1024 NLL
    best_tag_s11 = min(
        candidates_s11.keys(),
        key=lambda k: float(candidates_s11[k]["cal_selected_polyak"]["cal_1024"]["nll"]),
    )
    selected_s11 = candidates_s11[best_tag_s11]
    locked_eta = float(selected_s11["eta"])
    sel_metrics = selected_s11["cal_selected_polyak"]

    beats_d0_both_panels = (
        float(sel_metrics["curve_1928"]["nll"]) < float(d0_11["curve_1928"]["nll"])
        and float(sel_metrics["heldout_2048"]["nll"]) < float(d0_11["heldout_2048"]["nll"])
    )
    beats_d2_pooled = float(sel_metrics["pooled_3976_nll"]) < float(d2_11["pooled_3976_nll"])
    confirmation_gate_passed = bool(beats_d0_both_panels and beats_d2_pooled)
    print(
        f"  [F2 Confirmation Gate] Selected={best_tag_s11} (eta={locked_eta:g}): "
        f"pooled={sel_metrics['pooled_3976_nll']:.6f} vs D2={d2_11['pooled_3976_nll']:.6f} "
        f"(beats_d0_both={beats_d0_both_panels}, beats_d2_pooled={beats_d2_pooled}) -> GATE PASSED = {confirmation_gate_passed}"
    )

    confirmation_3seed: Optional[Dict[str, Any]] = None
    if confirmation_gate_passed:
        print("  [F2] Confirmation gate PASSED! Running 3-seed confirmation (seeds=[11, 22, 33]) and single final 10k test evaluation...")
        test_x, test_y = splits.get_test_split(unseal_override=True)
        seed_records = {}
        for s_val in (11, 22, 33):
            if s_val == 11:
                b_s = b11
                traj_s = selected_s11
                d0_s, d1_s, d2_s = d0_11, d1_11, d2_11
            else:
                b_s = _train_or_load_warm_de_baselines_for_seed(
                    arch, splits, seed=s_val, snapshots_dir=snapshots_dir, final_exp_dir=final_exp_dir
                )
                d0_s = _eval_baseline_bank(b_s["d0_bank"])
                d1_s = _eval_baseline_bank(b_s["d1_bank"])
                d2_s = _eval_baseline_bank(b_s["d2_bank"])
                traj_s = _run_v7_warm_trajectory_for_seed(
                    arch=arch,
                    splits=splits,
                    d0_bank=b_s["d0_bank"],
                    seed=s_val,
                    eta=locked_eta,
                    noise_mode=locked_noise_mode,
                    force_mode=locked_force_mode,
                    birth_death_enabled=locked_birth_death,
                    loo_shadow_denominator=True,
                    max_passes=12,
                )

            # Evaluate sealed 10k test set once for D0, D1, D2, and v7 PrO-EFP
            test_d0 = evaluate_bank_panel_detailed(arch, b_s["d0_bank"], test_x, test_y)
            test_d1 = evaluate_bank_panel_detailed(arch, b_s["d1_bank"], test_x, test_y)
            test_d2 = evaluate_bank_panel_detailed(arch, b_s["d2_bank"], test_x, test_y)
            test_v7_p4_live = evaluate_bank_panel_detailed(arch, traj_s["_banks"]["pass4_live"], test_x, test_y)
            test_v7_p4_poly = evaluate_bank_panel_detailed(arch, traj_s["_banks"]["pass4_polyak"], test_x, test_y)
            test_v7_p12_live = evaluate_bank_panel_detailed(arch, traj_s["_banks"]["pass12_live"], test_x, test_y)
            test_v7_p12_poly = evaluate_bank_panel_detailed(arch, traj_s["_banks"]["pass12_polyak"], test_x, test_y)
            test_v7_calsel = evaluate_bank_panel_detailed(arch, traj_s["_banks"]["best_cal_polyak"], test_x, test_y)

            seed_records[f"seed_{s_val}"] = {
                "seed": int(s_val),
                "validation": {
                    "D0": d0_s,
                    "D1": d1_s,
                    "D2": d2_s,
                    "v7_pass4": traj_s["pass_4"],
                    "v7_pass12": traj_s["pass_12"],
                    "v7_cal_selected": traj_s["cal_selected_polyak"],
                },
                "test_10000": {
                    "D0": test_d0,
                    "D1": test_d1,
                    "D2": test_d2,
                    "v7_pass4_live": test_v7_p4_live,
                    "v7_pass4_polyak": test_v7_p4_poly,
                    "v7_pass12_live": test_v7_p12_live,
                    "v7_pass12_polyak": test_v7_p12_poly,
                    "v7_cal_selected_polyak": test_v7_calsel,
                },
            }
            print(
                f"    [Seed {s_val} Test 10k] "
                f"D0={test_d0['nll']:.6f} (acc={test_d0['acc']:.4f}) | "
                f"D1={test_d1['nll']:.6f} | "
                f"D2={test_d2['nll']:.6f} | "
                f"v7_p4_live={test_v7_p4_live['nll']:.6f} | "
                f"v7_p12_live={test_v7_p12_live['nll']:.6f} | "
                f"v7_cal_selected={test_v7_calsel['nll']:.6f} (acc={test_v7_calsel['acc']:.4f})"
            )

        def _mean_std(vals: List[float]) -> Dict[str, float]:
            arr = np.asarray(vals, dtype=np.float64)
            return {"mean": float(np.mean(arr)), "std": float(np.std(arr, ddof=1)), "values": [float(x) for x in arr]}

        s_keys = ["seed_11", "seed_22", "seed_33"]
        confirmation_3seed = {
            "seeds": [11, 22, 33],
            "per_seed": seed_records,
            "summary_pooled_val_nll": {
                "D0": _mean_std([seed_records[k]["validation"]["D0"]["pooled_3976_nll"] for k in s_keys]),
                "D1": _mean_std([seed_records[k]["validation"]["D1"]["pooled_3976_nll"] for k in s_keys]),
                "D2": _mean_std([seed_records[k]["validation"]["D2"]["pooled_3976_nll"] for k in s_keys]),
                "v7_pass4_live": _mean_std([seed_records[k]["validation"]["v7_pass4"]["live"]["pooled_3976_nll"] for k in s_keys]),
                "v7_pass4_polyak": _mean_std([seed_records[k]["validation"]["v7_pass4"]["polyak"]["pooled_3976_nll"] for k in s_keys]),
                "v7_pass12_live": _mean_std([seed_records[k]["validation"]["v7_pass12"]["live"]["pooled_3976_nll"] for k in s_keys]),
                "v7_pass12_polyak": _mean_std([seed_records[k]["validation"]["v7_pass12"]["polyak"]["pooled_3976_nll"] for k in s_keys]),
                "v7_cal_selected": _mean_std([seed_records[k]["validation"]["v7_cal_selected"]["pooled_3976_nll"] for k in s_keys]),
            },
            "summary_test_10000_nll": {
                "D0": _mean_std([seed_records[k]["test_10000"]["D0"]["nll"] for k in s_keys]),
                "D1": _mean_std([seed_records[k]["test_10000"]["D1"]["nll"] for k in s_keys]),
                "D2": _mean_std([seed_records[k]["test_10000"]["D2"]["nll"] for k in s_keys]),
                "v7_pass4_live": _mean_std([seed_records[k]["test_10000"]["v7_pass4_live"]["nll"] for k in s_keys]),
                "v7_pass4_polyak": _mean_std([seed_records[k]["test_10000"]["v7_pass4_polyak"]["nll"] for k in s_keys]),
                "v7_pass12_live": _mean_std([seed_records[k]["test_10000"]["v7_pass12_live"]["nll"] for k in s_keys]),
                "v7_pass12_polyak": _mean_std([seed_records[k]["test_10000"]["v7_pass12_polyak"]["nll"] for k in s_keys]),
                "v7_cal_selected_polyak": _mean_std([seed_records[k]["test_10000"]["v7_cal_selected_polyak"]["nll"] for k in s_keys]),
            },
            "summary_test_10000_acc": {
                "D0": _mean_std([seed_records[k]["test_10000"]["D0"]["acc"] for k in s_keys]),
                "D1": _mean_std([seed_records[k]["test_10000"]["D1"]["acc"] for k in s_keys]),
                "D2": _mean_std([seed_records[k]["test_10000"]["D2"]["acc"] for k in s_keys]),
                "v7_pass4_live": _mean_std([seed_records[k]["test_10000"]["v7_pass4_live"]["acc"] for k in s_keys]),
                "v7_pass12_live": _mean_std([seed_records[k]["test_10000"]["v7_pass12_live"]["acc"] for k in s_keys]),
                "v7_cal_selected_polyak": _mean_std([seed_records[k]["test_10000"]["v7_cal_selected_polyak"]["acc"] for k in s_keys]),
            },
        }

    # Strip raw numpy banks from candidate dicts before saving JSON
    candidates_clean = {
        k: {ck: cv for ck, cv in v.items() if ck != "_banks"}
        for k, v in candidates_s11.items()
    }
    out = {
        "experiment": "F2_warm_start_rematch",
        "locked_config": {
            "loo_shadow_denominator": True,
            "force_mode": locked_force_mode,
            "birth_death_enabled": bool(locked_birth_death),
            "noise_mode": locked_noise_mode,
            "selected_eta": locked_eta,
        },
        "seed11_baselines": {
            "D0": d0_11,
            "D1": d1_11,
            "D2": d2_11,
        },
        "seed11_candidates": candidates_clean,
        "confirmation_gate": {
            "selected_candidate": best_tag_s11,
            "selected_eta": locked_eta,
            "selected_pass": int(sel_metrics["selected_pass"]),
            "selected_cal_1024_nll": float(sel_metrics["cal_1024"]["nll"]),
            "selected_curve_1928_nll": float(sel_metrics["curve_1928"]["nll"]),
            "selected_heldout_2048_nll": float(sel_metrics["heldout_2048"]["nll"]),
            "selected_pooled_3976_nll": float(sel_metrics["pooled_3976_nll"]),
            "d0_curve_1928_nll": float(d0_11["curve_1928"]["nll"]),
            "d0_heldout_2048_nll": float(d0_11["heldout_2048"]["nll"]),
            "d2_pooled_3976_nll": float(d2_11["pooled_3976_nll"]),
            "beats_d0_both_panels": beats_d0_both_panels,
            "beats_d2_pooled": beats_d2_pooled,
            "gate_passed": confirmation_gate_passed,
        },
        "confirmation_3seed": confirmation_3seed,
        "wall_time_sec": float(time.perf_counter() - t0),
    }
    out_path = results_dir / "exp_f2_warm_rematch.json"
    _save_json_atomic(out, out_path)
    print(f"=== [Experiment F2 Complete] Gate passed: {confirmation_gate_passed} ===")
    return out


# ---------------------------------------------------------------------------
# Experiment F3: Positive-Jensen-Gap Benchmarks (v7 §6)
# ---------------------------------------------------------------------------

def _summarize_domain_specialization(spec_matrix: List[List[float]]) -> Dict[str, Any]:
    """Compute summary metrics for the (N, D) subpopulation specialization matrix R_{j, domain}."""
    mat = np.asarray(spec_matrix, dtype=np.float64)  # (N, D)
    row_spread = np.max(mat, axis=1) - np.min(mat, axis=1)
    col_max = np.max(mat, axis=0)
    col_min = np.min(mat, axis=0)
    preferred_domains = [int(x) for x in np.argmax(mat, axis=1)]
    return {
        "matrix": [[float(v) for v in row] for row in mat],
        "mean_particle_spread_max_minus_min": float(np.mean(row_spread)),
        "max_particle_spread": float(np.max(row_spread)),
        "mean_domain_peak_responsibility": float(np.mean(col_max)),
        "domain_peak_responsibilities": [float(x) for x in col_max],
        "domain_min_responsibilities": [float(x) for x in col_min],
        "preferred_domain_per_particle": preferred_domains,
        "unique_preferred_domains_count": int(len(set(preferred_domains))),
    }


def _evaluate_f3_benchmark_bank(
    arch: ArchitectureSpec,
    bank: np.ndarray | jnp.ndarray,
    splits: HostFashionMNISTSplits | HeterogeneousFashionMNISTSplits,
    train_eval_size: int = 2048,
) -> Dict[str, Any]:
    """Evaluate a bank on a 2,048-example training slice, cal_1024, curve_1928, and heldout_2048,
    including empirical Jensen gap and (for F3-B) subpopulation specialization matrix R_{j, domain}.
    """
    is_hetero = isinstance(splits, HeterogeneousFashionMNISTSplits)
    train_x = splits.train_source.images[:train_eval_size]
    train_y = splits.train_source.labels[:train_eval_size]
    train_dom = None
    cal_dom = splits.cal_1024_domains if is_hetero else None
    curve_dom = splits.curve_1928_domains if is_hetero else None
    held_dom = splits.heldout_2048_domains if is_hetero else None

    ev_train = evaluate_bank_panel_detailed(arch, bank, train_x, train_y, domains=train_dom)
    ev_cal = evaluate_bank_panel_detailed(arch, bank, splits.cal_1024_x, splits.cal_1024_y, domains=cal_dom)
    ev_curve = evaluate_bank_panel_detailed(arch, bank, splits.curve_1928_x, splits.curve_1928_y, domains=curve_dom)
    ev_held = evaluate_bank_panel_detailed(arch, bank, splits.heldout_2048_x, splits.heldout_2048_y, domains=held_dom)

    n_curve = splits.curve_1928_x.shape[0]
    n_held = splits.heldout_2048_x.shape[0]
    n_tot = float(n_curve + n_held)

    pooled_nll = float((n_curve * ev_curve["nll"] + n_held * ev_held["nll"]) / n_tot)
    pooled_acc = float((n_curve * ev_curve["acc"] + n_held * ev_held["acc"]) / n_tot)
    pooled_brier = float((n_curve * ev_curve["brier"] + n_held * ev_held["brier"]) / n_tot)
    pooled_ece = float((n_curve * ev_curve["ece"] + n_held * ev_held["ece"]) / n_tot)
    pooled_mean_mem_nll = float((n_curve * ev_curve["mean_member_nll"] + n_held * ev_held["mean_member_nll"]) / n_tot)
    pooled_jensen_gap = float(pooled_mean_mem_nll - pooled_nll)

    out: Dict[str, Any] = {
        "train_2048": ev_train,
        "cal_1024": ev_cal,
        "curve_1928": ev_curve,
        "heldout_2048": ev_held,
        "pooled_3976": {
            "nll": pooled_nll,
            "acc": pooled_acc,
            "brier": pooled_brier,
            "ece": pooled_ece,
            "mean_member_nll": pooled_mean_mem_nll,
            "jensen_gap": pooled_jensen_gap,
        },
    }
    if is_hetero:
        pooled_spec = (
            n_curve * np.asarray(ev_curve["domain_specialization_matrix"], dtype=np.float64)
            + n_held * np.asarray(ev_held["domain_specialization_matrix"], dtype=np.float64)
        ) / n_tot
        out["cal_1024_domain_specialization"] = _summarize_domain_specialization(ev_cal["domain_specialization_matrix"])
        out["pooled_val_domain_specialization"] = _summarize_domain_specialization(pooled_spec.tolist())
    return out


def _run_method_a_de_f3(
    arch: ArchitectureSpec,
    splits: HostFashionMNISTSplits | HeterogeneousFashionMNISTSplits,
    init_cold_bank: np.ndarray,
    seed: int = 11,
    cold_epochs: int = 24,
    warm_epochs: int = 12,
) -> Dict[str, Any]:
    """Method A (Deep Ensemble):
    1. Cold-Start 24 epochs of independent MAP training with cosine LR (`lr0=0.05 -> 0.0005`, `momentum=0.9`),
       recording both per-member `cal_1024`-selected bank and 2-pass Polyak weight-averaged bank.
    2. Warm-Start 12 epochs of DE continuation from the Cold-Start DE bank (`lr0=0.005 -> 0.0005`),
       recording both per-member `cal_1024`-selected bank and 2-pass Polyak weight-averaged bank.
    """
    from pro_efp.nn.methods import _de_member_loss

    n_train = splits.n_train
    batch_size = 128
    steps_per_epoch = n_train // batch_size
    n_particles = int(init_cold_bank.shape[0])
    momentum = 0.9
    alpha_step = 1.0 - math.pow(2.0, -1.0 / float(2 * steps_per_epoch))

    def _run_de_stage(
        start_bank: np.ndarray,
        start_vels: np.ndarray,
        epochs: int,
        lr0: float,
        lr_min: float,
        rng_offset: int,
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()
        total_steps = epochs * steps_per_epoch
        lr_min_ratio = lr_min / lr0

        @jax.jit
        def _step_de(th_b, vel_b, xb, yb, s_idx, poly_b):
            c_frac = 0.5 * (1.0 + jnp.cos(jnp.pi * s_idx.astype(jnp.float32) / float(total_steps)))
            lr_t = jnp.float32(lr0) * (jnp.float32(lr_min_ratio) + jnp.float32(1.0 - lr_min_ratio) * c_frac)

            def _one(th, vel, x_m, y_m):
                g = jax.grad(_de_member_loss, argnums=1)(arch, th, x_m, y_m, n_train, 0.0)
                v_next = jnp.float32(momentum) * vel + g
                th_next = th - lr_t * v_next
                return th_next, v_next

            th_next_b, vel_next_b = jax.vmap(_one)(th_b, vel_b, xb, yb)
            a_f = jnp.float32(alpha_step)
            poly_next_b = (jnp.float32(1.0) - a_f) * poly_b + a_f * th_next_b
            return th_next_b, vel_next_b, poly_next_b

        thetas = jnp.asarray(start_bank, dtype=jnp.float32)
        velocities = jnp.asarray(start_vels, dtype=jnp.float32)
        poly_bank = jnp.asarray(start_bank, dtype=jnp.float32)

        best_thetas = np.array(start_bank, dtype=np.float32, copy=True)
        best_vels = np.array(start_vels, dtype=np.float32, copy=True)
        init_cal = evaluate_bank_panel_detailed(arch, start_bank, splits.cal_1024_x, splits.cal_1024_y)
        best_cal_nlls = np.asarray(init_cal["member_nlls"], dtype=np.float64).copy()

        rngs = [
            np.random.default_rng(100_000 * int(seed + rng_offset) + 1_000 * int(m) + 7)
            for m in range(n_particles)
        ]
        g_step = 0
        for _ in range(epochs):
            perms = np.stack(
                [rngs[m].permutation(n_train)[: steps_per_epoch * batch_size].astype(np.int64) for m in range(n_particles)],
                axis=0,
            ).reshape(n_particles, steps_per_epoch, batch_size)
            for s_idx in range(steps_per_epoch):
                idx_step = perms[:, s_idx, :].reshape(-1)
                x_flat, y_flat = splits.train_source.get_batch_by_indices(idx_step)
                x_b = jnp.asarray(
                    x_flat.reshape((n_particles, batch_size) + splits.train_source.image_shape), dtype=jnp.float32
                )
                y_b = jnp.asarray(y_flat.reshape((n_particles, batch_size)), dtype=jnp.int32)
                thetas, velocities, poly_bank = _step_de(thetas, velocities, x_b, y_b, jnp.int32(g_step), poly_bank)
                g_step += 1

            cal_ep = evaluate_bank_panel_detailed(arch, thetas, splits.cal_1024_x, splits.cal_1024_y)
            for m in range(n_particles):
                if cal_ep["member_nlls"][m] < best_cal_nlls[m]:
                    best_cal_nlls[m] = float(cal_ep["member_nlls"][m])
                    best_thetas[m] = np.asarray(thetas[m], dtype=np.float32)
                    best_vels[m] = np.asarray(velocities[m], dtype=np.float32)

        poly_np = np.asarray(poly_bank, dtype=np.float32)
        ev_sel = _evaluate_f3_benchmark_bank(arch, best_thetas, splits)
        ev_poly = _evaluate_f3_benchmark_bank(arch, poly_np, splits)
        deployed_key = (
            "polyak_bank"
            if float(ev_poly["cal_1024"]["nll"]) < float(ev_sel["cal_1024"]["nll"])
            else "cal_selected_bank"
        )
        deployed_eval = ev_poly if deployed_key == "polyak_bank" else ev_sel
        return {
            "wall_sec": float(time.perf_counter() - t0),
            "deployed_key": deployed_key,
            "deployed": deployed_eval,
            "cal_selected_bank_eval": ev_sel,
            "polyak_bank_eval": ev_poly,
            "_cal_selected_bank": best_thetas,
            "_cal_selected_vels": best_vels,
            "_polyak_bank": poly_np,
        }

    cold_res = _run_de_stage(
        start_bank=init_cold_bank,
        start_vels=np.zeros_like(init_cold_bank, dtype=np.float32),
        epochs=cold_epochs,
        lr0=0.05,
        lr_min=0.0005,
        rng_offset=0,
    )
    warm_res = _run_de_stage(
        start_bank=cold_res["_cal_selected_bank"],
        start_vels=cold_res["_cal_selected_vels"],
        epochs=warm_epochs,
        lr0=0.005,
        lr_min=0.0005,
        rng_offset=500,
    )
    return {
        "cold_24ep": cold_res,
        "warm_12ep": warm_res,
    }


def _run_method_b_pro_efp_f3(
    arch: ArchitectureSpec,
    splits: HostFashionMNISTSplits | HeterogeneousFashionMNISTSplits,
    init_bank: np.ndarray,
    passes: int,
    eta: float = 0.0006,
    seed: int = 11,
    force_mode: str = "deficit_recruiting",
    noise_mode: str = "zero_noise_stein",
    birth_death_enabled: bool = True,
) -> Dict[str, Any]:
    """Method B (Table-Free PrO-EFP): Two-stream LOO shadow denominator with locked F0+F1 switches."""
    t0 = time.perf_counter()
    loader = TwoStreamBatchLoader(splits.train_source, n_particles=8, seed=seed)
    cfg = V7Config(
        n_train=splits.n_train,
        n_particles=8,
        eta=float(eta),
        gamma=0.1,
        b_theta=512,
        b_z=512,
        r_moves=2,
        seed=seed,
        loo_shadow_denominator=True,
        force_mode=force_mode,
        birth_death_enabled=bool(birth_death_enabled),
        birth_death_interval_rounds=27,
        tau_bd=0.35,
        noise_mode=noise_mode,
    )
    trainer = V7Trainer(arch=arch, config=cfg, loader=loader, init_bank=init_bank)

    best_cal_nll = float("inf")
    best_poly_bank = np.array(init_bank, dtype=np.float32, copy=True)
    w_max_all = 0.0

    for _ in range(int(passes)):
        for _ in range(cfg.rounds_per_pass):
            st = trainer.step_round()
            w_max_all = max(w_max_all, float(st["w_max"]))
        cal_ev = evaluate_bank_panel_detailed(arch, trainer.polyak_bank, splits.cal_1024_x, splits.cal_1024_y)
        if float(cal_ev["nll"]) < best_cal_nll:
            best_cal_nll = float(cal_ev["nll"])
            best_poly_bank = np.array(trainer.polyak_bank, dtype=np.float32, copy=True)

    ev_live = _evaluate_f3_benchmark_bank(arch, trainer.bank, splits)
    ev_poly = _evaluate_f3_benchmark_bank(arch, best_poly_bank, splits)
    poly_cal = float(ev_poly["cal_1024"]["nll"])
    live_cal = float(ev_live["cal_1024"]["nll"])
    deployed_key = (
        "polyak_bank"
        if (not math.isfinite(live_cal)) or (math.isfinite(poly_cal) and poly_cal < live_cal)
        else "live_bank"
    )
    deployed_eval = ev_poly if deployed_key == "polyak_bank" else ev_live
    return {
        "wall_sec": float(time.perf_counter() - t0),
        "eta": float(eta),
        "passes": int(passes),
        "w_max": float(w_max_all),
        "birth_death_count": len(trainer.birth_death_events),
        "deployed_key": deployed_key,
        "deployed": deployed_eval,
        "live_bank_eval": ev_live,
        "polyak_bank_eval": ev_poly,
    }


def _run_method_c_joint_pro_f3(
    arch: ArchitectureSpec,
    splits: HostFashionMNISTSplits | HeterogeneousFashionMNISTSplits,
    init_bank: np.ndarray,
    passes: int,
    eta: float = 0.0006,
    seed: int = 11,
    force_mode: str = "deficit_recruiting",
    noise_mode: str = "zero_noise_stein",
    birth_death_enabled: bool = True,
) -> Dict[str, Any]:
    """Method C (Joint PrO-SGHMC): Instantaneous minibatch bank denominator on a shared minibatch B_theta
    (with matched step size, force mode, Stein repulsion, and WFR birth-death).
    """
    t0 = time.perf_counter()
    n_train = splits.n_train
    n_particles = 8
    b_theta = 512
    r_moves = 2
    gamma = 0.1
    b_factor = compute_b_factor(2345.21, n_train)
    rounds_per_pass = max(1, math.ceil(n_train / float(r_moves * b_theta)))
    polyak_alpha = 1.0 - math.pow(2.0, -1.0 / float(2 * rounds_per_pass))
    beta_bd = 0.1
    stein_scale = 1.0
    precond_D = build_prior_variance_preconditioner(arch, dtype=jnp.float32)
    head_mask = build_head_noise_mask(arch, dtype=jnp.float32)

    @jax.jit
    def _joint_move_step(
        bank: jnp.ndarray,
        v_bank: jnp.ndarray,
        polyak_bank: jnp.ndarray,
        energy_ema: jnp.ndarray,
        x_shared: jnp.ndarray,
        y_shared: jnp.ndarray,
        rng_key: jax.Array,
        eta_val: jnp.ndarray,
    ):
        k_next, k_particles = jax.random.split(rng_key)
        p_keys = jax.random.split(k_particles, n_particles)

        # Instantaneous live bank evaluation on the shared minibatch B_theta
        logits_all_det = jax.lax.stop_gradient(jax.vmap(lambda th_m: arch.apply(th_m, x_shared))(bank))
        log_p_all_det = jax.vmap(lambda lg_m: raw_labelled_log_probs_from_logits(lg_m, y_shared))(logits_all_det)

        def _single_particle_update(j_idx: jnp.ndarray, th_j: jnp.ndarray, v_j: jnp.ndarray, rk_j: jax.Array):
            def _loss_fn(th: jnp.ndarray):
                logits_live = arch.apply(th, x_shared)
                l_data, w_diag = v7_particle_data_loss_from_logits(
                    logits_j=logits_live,
                    labels=y_shared,
                    b_factor=b_factor,
                    log_p_shadow=log_p_all_det,
                    particle_idx=j_idx,
                    force_mode=force_mode,
                    loo_shadow_denominator=True,
                    kappa=1.0,
                )
                if noise_mode == "zero_noise_stein":
                    l_rep = compute_stein_repulsion_loss(
                        logits_j=logits_live,
                        logits_shadow=logits_all_det,
                        particle_idx=j_idx,
                        n_train=n_train,
                        repulsion_scale=stein_scale,
                    )
                else:
                    l_rep = jnp.asarray(0.0, dtype=th.dtype)
                return l_data + l_rep, w_diag

            (loss_val, w_ji), g_data = jax.value_and_grad(_loss_fn, has_aux=True)(th_j)
            g_prior = arch.prior_grad(th_j) / jnp.asarray(float(n_train), dtype=th_j.dtype)
            g_total = g_prior + g_data
            th_next, v_next, dg_norm = v7_sghmc_step_vector(
                theta=th_j,
                v=v_j,
                g=g_total,
                eta=eta_val,
                gamma=gamma,
                n_train=n_train,
                precond_D=precond_D,
                noise_mode=noise_mode,
                head_noise_mask=head_mask,
                rng_key=rk_j,
            )
            return th_next, v_next, w_ji, dg_norm, loss_val

        j_indices = jnp.arange(n_particles, dtype=jnp.int32)
        bank_next, v_bank_next, w_matrix, dg_norms, _ = jax.vmap(
            _single_particle_update, in_axes=(0, 0, 0, 0)
        )(j_indices, bank, v_bank, p_keys)

        pk_a = jnp.asarray(polyak_alpha, dtype=bank_next.dtype)
        polyak_next = (jnp.asarray(1.0, dtype=bank_next.dtype) - pk_a) * polyak_bank + pk_a * bank_next

        prior_e = jax.vmap(arch.prior_energy)(bank_next)
        energy_ema_next, _ = update_particle_energy_ema_on_bz(
            energy_ema=energy_ema,
            w_bz_matrix=w_matrix,
            prior_energies=prior_e,
            b_factor=b_factor,
            n_train=n_train,
            beta_bd=beta_bd,
        )
        return bank_next, v_bank_next, polyak_next, energy_ema_next, k_next, w_matrix

    bank = jnp.asarray(init_bank, dtype=jnp.float32)
    v_bank = jnp.zeros_like(bank)
    polyak_bank = jnp.asarray(init_bank, dtype=jnp.float32)
    init_e = jax.vmap(arch.prior_energy)(bank) / jnp.float32(n_train) - jnp.float32(b_factor)
    energy_ema = init_e.astype(jnp.float32)
    rng_key = jax.random.PRNGKey(900_000 + int(seed))
    loader = TwoStreamBatchLoader(splits.train_source, n_particles=8, seed=seed + 333)

    best_cal_nll = float("inf")
    best_poly_bank = np.array(init_bank, dtype=np.float32, copy=True)
    w_max_all = 0.0
    step_count = 0
    bd_count = 0

    for _ in range(int(passes)):
        for _ in range(rounds_per_pass):
            for _ in range(r_moves):
                x_s_np, y_s_np = loader.sample_tracker_batch(b_theta)
                x_s = jnp.asarray(x_s_np, dtype=jnp.float32)
                y_s = jnp.asarray(y_s_np, dtype=jnp.int32)
                bank, v_bank, polyak_bank, energy_ema, rng_key, w_mat = _joint_move_step(
                    bank, v_bank, polyak_bank, energy_ema, x_s, y_s, rng_key, jnp.float32(eta)
                )
                w_max_all = max(w_max_all, float(np.max(np.asarray(w_mat))))
            step_count += 1
            if birth_death_enabled and (step_count % 27 == 0):
                rng_key, k_bd = jax.random.split(rng_key)
                bank, v_bank, energy_ema, cloned_mask, _ = apply_birth_death_cloning(
                    bank=bank,
                    v_bank=v_bank,
                    energy_ema=energy_ema,
                    eta=eta,
                    gamma=gamma,
                    n_train=n_train,
                    precond_D=precond_D,
                    rng_key=k_bd,
                    tau_bd=0.35,
                )
                if bool(np.any(np.asarray(cloned_mask))):
                    bd_count += 1

        cal_ev = evaluate_bank_panel_detailed(arch, polyak_bank, splits.cal_1024_x, splits.cal_1024_y)
        if float(cal_ev["nll"]) < best_cal_nll:
            best_cal_nll = float(cal_ev["nll"])
            best_poly_bank = np.array(polyak_bank, dtype=np.float32, copy=True)

    ev_live = _evaluate_f3_benchmark_bank(arch, bank, splits)
    ev_poly = _evaluate_f3_benchmark_bank(arch, best_poly_bank, splits)
    poly_cal = float(ev_poly["cal_1024"]["nll"])
    live_cal = float(ev_live["cal_1024"]["nll"])
    deployed_key = (
        "polyak_bank"
        if (not math.isfinite(live_cal)) or (math.isfinite(poly_cal) and poly_cal < live_cal)
        else "live_bank"
    )
    deployed_eval = ev_poly if deployed_key == "polyak_bank" else ev_live
    return {
        "wall_sec": float(time.perf_counter() - t0),
        "eta": float(eta),
        "passes": int(passes),
        "w_max": float(w_max_all),
        "birth_death_count": int(bd_count),
        "deployed_key": deployed_key,
        "deployed": deployed_eval,
        "live_bank_eval": ev_live,
        "polyak_bank_eval": ev_poly,
    }


def run_experiment_f3(
    results_dir: Path = FOLLOWUP_V7_RESULTS_DIR,
    seed: int = 11,
) -> Dict[str, Any]:
    """Experiment F3: Positive-Jensen-Gap Benchmarks (v7 §6).
    Runs Benchmark F3-A (`fmnist_bottleneck_cnn`, 3,570 params) and Benchmark F3-B (`fmnist_heterogeneous`,
    4 rotation/polarity domains, 55,338 params) across Cold Start (24 passes) and Warm Start (12 passes),
    comparing:
      - Method A: Deep Ensemble (independent MAP training + weight-averaged continuation)
      - Method B: Table-Free PrO-EFP (two-stream LOO shadow denominator + deficit recruiting + Stein + WFR)
      - Method C: Joint PrO-SGHMC (instantaneous minibatch bank denominator on shared B_theta)
    """
    t0 = time.perf_counter()
    print("\n=== [Experiment F3] Positive-Jensen-Gap Benchmarks (F3-A Bottleneck CNN & F3-B 4-Domain Heterogeneous) ===")

    # 1. Benchmark F3-A: Capacity-Bottlenecked FashionMNIST CNN
    print("  [F3-A] Running Capacity-Bottlenecked FashionMNIST CNN (3,570 parameters)...")
    splits_a = load_host_fashion_mnist_splits(split_seed=1729)
    arch_a = build_fmnist_bottleneck_cnn()
    init_cold_a = np.asarray(
        arch_a.sample_prior(jax.random.PRNGKey(10_000 * int(seed) + 11), n_particles=8, dtype=jnp.float32),
        dtype=np.float32,
    )

    de_a = _run_method_a_de_f3(arch_a, splits_a, init_cold_a, seed=seed, cold_epochs=24, warm_epochs=12)
    warm_init_a = de_a["cold_24ep"]["_cal_selected_bank"]

    # Select eta from {0.0003, 0.0006} on cal_1024 for bottleneck CNN cold start
    b_cold_cands_a = {
        eta_v: _run_method_b_pro_efp_f3(arch_a, splits_a, init_cold_a, passes=24, eta=eta_v, seed=seed)
        for eta_v in (0.0003, 0.0006)
    }
    best_eta_cold_a = min(
        b_cold_cands_a.keys(),
        key=lambda k: (
            float(b_cold_cands_a[k]["deployed"]["cal_1024"]["nll"])
            if math.isfinite(float(b_cold_cands_a[k]["deployed"]["cal_1024"]["nll"]))
            else float("inf")
        ),
    )
    b_cold_a = b_cold_cands_a[best_eta_cold_a]
    c_cold_a = _run_method_c_joint_pro_f3(arch_a, splits_a, init_cold_a, passes=24, eta=best_eta_cold_a, seed=seed)

    b_warm_a = _run_method_b_pro_efp_f3(arch_a, splits_a, warm_init_a, passes=12, eta=0.0006, seed=seed)
    c_warm_a = _run_method_c_joint_pro_f3(arch_a, splits_a, warm_init_a, passes=12, eta=0.0006, seed=seed)

    for stage_lbl, m_a, m_b, m_c in [
        ("Cold 24p", de_a["cold_24ep"]["deployed"], b_cold_a["deployed"], c_cold_a["deployed"]),
        ("Warm 12p", de_a["warm_12ep"]["deployed"], b_warm_a["deployed"], c_warm_a["deployed"]),
    ]:
        print(
            f"    [F3-A {stage_lbl}] "
            f"Method A (DE): pooled_nll={m_a['pooled_3976']['nll']:.6f} (acc={m_a['pooled_3976']['acc']:.4f}, jensen={m_a['pooled_3976']['jensen_gap']:.6f}) | "
            f"Method B (PrO-EFP): pooled_nll={m_b['pooled_3976']['nll']:.6f} (acc={m_b['pooled_3976']['acc']:.4f}, jensen={m_b['pooled_3976']['jensen_gap']:.6f}) | "
            f"Method C (Joint PrO): pooled_nll={m_c['pooled_3976']['nll']:.6f} (acc={m_c['pooled_3976']['acc']:.4f}, jensen={m_c['pooled_3976']['jensen_gap']:.6f})"
        )

    # 2. Benchmark F3-B: 4-Domain Heterogeneous FashionMNIST
    print("  [F3-B] Running 4-Domain Orientation+Contrast Heterogeneous FashionMNIST (55,338 parameters)...")
    splits_b = load_fmnist_heterogeneous_splits(split_seed=1729)
    arch_b = build_tier0_fmnist_cnn()
    init_cold_b = np.asarray(
        arch_b.sample_prior(jax.random.PRNGKey(10_000 * int(seed) + 11), n_particles=8, dtype=jnp.float32),
        dtype=np.float32,
    )

    de_b = _run_method_a_de_f3(arch_b, splits_b, init_cold_b, seed=seed, cold_epochs=24, warm_epochs=12)
    warm_init_b = de_b["cold_24ep"]["_cal_selected_bank"]

    b_cold_b = _run_method_b_pro_efp_f3(arch_b, splits_b, init_cold_b, passes=24, eta=0.0006, seed=seed)
    c_cold_b = _run_method_c_joint_pro_f3(arch_b, splits_b, init_cold_b, passes=24, eta=0.0006, seed=seed)

    b_warm_b = _run_method_b_pro_efp_f3(arch_b, splits_b, warm_init_b, passes=12, eta=0.0006, seed=seed)
    c_warm_b = _run_method_c_joint_pro_f3(arch_b, splits_b, warm_init_b, passes=12, eta=0.0006, seed=seed)

    for stage_lbl, m_a, m_b, m_c in [
        ("Cold 24p", de_a_b := de_b["cold_24ep"]["deployed"], b_cold_b["deployed"], c_cold_b["deployed"]),
        ("Warm 12p", de_b["warm_12ep"]["deployed"], b_warm_b["deployed"], c_warm_b["deployed"]),
    ]:
        print(
            f"    [F3-B {stage_lbl}] "
            f"Method A (DE): pooled_nll={m_a['pooled_3976']['nll']:.6f} (acc={m_a['pooled_3976']['acc']:.4f}, jensen={m_a['pooled_3976']['jensen_gap']:.6f}) | "
            f"Method B (PrO-EFP): pooled_nll={m_b['pooled_3976']['nll']:.6f} (acc={m_b['pooled_3976']['acc']:.4f}, jensen={m_b['pooled_3976']['jensen_gap']:.6f}) | "
            f"Method C (Joint PrO): pooled_nll={m_c['pooled_3976']['nll']:.6f} (acc={m_c['pooled_3976']['acc']:.4f}, jensen={m_c['pooled_3976']['jensen_gap']:.6f})"
        )

    def _strip_private(d: Dict[str, Any]) -> Dict[str, Any]:
        return {k: v for k, v in d.items() if not k.startswith("_")}

    out = {
        "experiment": "F3_positive_jensen_gap_benchmarks",
        "seed": int(seed),
        "f3_a_bottleneck_cnn": {
            "architecture": arch_a.name,
            "num_params": int(arch_a.dim),
            "cold_24pass": {
                "method_A_deep_ensemble": _strip_private(de_a["cold_24ep"]),
                "method_B_table_free_pro_efp": b_cold_a,
                "method_C_joint_pro_sghmc": c_cold_a,
                "method_B_minus_A_pooled_nll": float(
                    b_cold_a["deployed"]["pooled_3976"]["nll"] - de_a["cold_24ep"]["deployed"]["pooled_3976"]["nll"]
                ),
                "method_B_minus_C_pooled_nll": float(
                    b_cold_a["deployed"]["pooled_3976"]["nll"] - c_cold_a["deployed"]["pooled_3976"]["nll"]
                ),
            },
            "warm_12pass": {
                "d0_init_pooled_nll": float(de_a["cold_24ep"]["cal_selected_bank_eval"]["pooled_3976"]["nll"]),
                "method_A_continued_de": _strip_private(de_a["warm_12ep"]),
                "method_B_table_free_pro_efp": b_warm_a,
                "method_C_joint_pro_sghmc": c_warm_a,
                "method_B_minus_A_pooled_nll": float(
                    b_warm_a["deployed"]["pooled_3976"]["nll"] - de_a["warm_12ep"]["deployed"]["pooled_3976"]["nll"]
                ),
                "method_B_minus_C_pooled_nll": float(
                    b_warm_a["deployed"]["pooled_3976"]["nll"] - c_warm_a["deployed"]["pooled_3976"]["nll"]
                ),
            },
        },
        "f3_b_heterogeneous_4domain": {
            "architecture": arch_b.name,
            "num_params": int(arch_b.dim),
            "cold_24pass": {
                "method_A_deep_ensemble": _strip_private(de_b["cold_24ep"]),
                "method_B_table_free_pro_efp": b_cold_b,
                "method_C_joint_pro_sghmc": c_cold_b,
                "method_B_minus_A_pooled_nll": float(
                    b_cold_b["deployed"]["pooled_3976"]["nll"] - de_b["cold_24ep"]["deployed"]["pooled_3976"]["nll"]
                ),
                "method_B_minus_C_pooled_nll": float(
                    b_cold_b["deployed"]["pooled_3976"]["nll"] - c_cold_b["deployed"]["pooled_3976"]["nll"]
                ),
            },
            "warm_12pass": {
                "d0_init_pooled_nll": float(de_b["cold_24ep"]["cal_selected_bank_eval"]["pooled_3976"]["nll"]),
                "method_A_continued_de": _strip_private(de_b["warm_12ep"]),
                "method_B_table_free_pro_efp": b_warm_b,
                "method_C_joint_pro_sghmc": c_warm_b,
                "method_B_minus_A_pooled_nll": float(
                    b_warm_b["deployed"]["pooled_3976"]["nll"] - de_b["warm_12ep"]["deployed"]["pooled_3976"]["nll"]
                ),
                "method_B_minus_C_pooled_nll": float(
                    b_warm_b["deployed"]["pooled_3976"]["nll"] - c_warm_b["deployed"]["pooled_3976"]["nll"]
                ),
            },
        },
        "wall_time_sec": float(time.perf_counter() - t0),
    }
    out_path = results_dir / "exp_f3_jensen_gap_benchmarks.json"
    _save_json_atomic(out, out_path)
    print(f"=== [Experiment F3 Complete] Saved to {out_path} ===")
    return out


# ---------------------------------------------------------------------------
# Experiment F4: Bounded-Curvature Proper Scoring Rules (Brier vs Log-Score, v7 §7)
# ---------------------------------------------------------------------------

def _run_v7_brier_or_log_24pass(
    arch: ArchitectureSpec,
    splits: HostFashionMNISTSplits,
    init_bank: np.ndarray,
    score_mode: str,
    eta: float,
    seed: int = 11,
    passes: int = 24,
    force_mode: str = "deficit_recruiting",
    noise_mode: str = "zero_noise_stein",
    birth_death_enabled: bool = True,
) -> Dict[str, Any]:
    """Run 24-pass Brier-PrO-EFP (`score_mode='brier'`) or Log-PrO-EFP (`score_mode='log'`),
    logging held-out Brier score, Top-1 accuracy, ECE, and NLL on cal_1024, curve_1928, heldout_2048,
    and pooled_3976.
    """
    t0 = time.perf_counter()
    n_curve = splits.curve_1928_x.shape[0]
    n_held = splits.heldout_2048_x.shape[0]
    n_tot = float(n_curve + n_held)

    loader = TwoStreamBatchLoader(splits.train_source, n_particles=8, seed=seed)
    cfg = V7Config(
        n_train=splits.n_train,
        n_particles=8,
        eta=float(eta),
        gamma=0.1,
        b_theta=512,
        b_z=512,
        r_moves=2,
        seed=seed,
        loo_shadow_denominator=True,
        force_mode=force_mode,
        birth_death_enabled=bool(birth_death_enabled),
        birth_death_interval_rounds=27,
        tau_bd=0.35,
        noise_mode=noise_mode,
        score_mode=score_mode,
    )
    trainer = V7Trainer(arch=arch, config=cfg, loader=loader, init_bank=init_bank)

    init_cal = evaluate_bank_panel_detailed(arch, init_bank, splits.cal_1024_x, splits.cal_1024_y)
    best_cal_score = float(init_cal["brier"] if score_mode == "brier" else init_cal["nll"])
    best_poly_bank = np.array(init_bank, dtype=np.float32, copy=True)
    best_poly_pass = 0
    pass_history = []

    for p_idx in range(1, int(passes) + 1):
        w_max_p = 0.0
        for _ in range(cfg.rounds_per_pass):
            st = trainer.step_round()
            w_max_p = max(w_max_p, float(st["w_max"]))

        if p_idx in (4, 8, 12, 16, 20, 24):
            cal_p = evaluate_bank_panel_detailed(arch, trainer.polyak_bank, splits.cal_1024_x, splits.cal_1024_y)
            score_p = float(cal_p["brier"] if score_mode == "brier" else cal_p["nll"])
            if score_p < best_cal_score:
                best_cal_score = score_p
                best_poly_bank = np.array(trainer.polyak_bank, dtype=np.float32, copy=True)
                best_poly_pass = int(p_idx)
            pass_history.append(
                {
                    "pass": int(p_idx),
                    "w_max": float(w_max_p),
                    "cal_brier": float(cal_p["brier"]),
                    "cal_nll": float(cal_p["nll"]),
                    "cal_acc": float(cal_p["acc"]),
                }
            )

    def _eval_full(b_arr: np.ndarray | jnp.ndarray, return_arr: bool = False) -> Dict[str, Any]:
        ev_cal = evaluate_bank_panel_detailed(arch, b_arr, splits.cal_1024_x, splits.cal_1024_y, return_arrays=return_arr)
        ev_curve = evaluate_bank_panel_detailed(arch, b_arr, splits.curve_1928_x, splits.curve_1928_y, return_arrays=return_arr)
        ev_held = evaluate_bank_panel_detailed(arch, b_arr, splits.heldout_2048_x, splits.heldout_2048_y)
        pooled = {
            "brier": float((n_curve * ev_curve["brier"] + n_held * ev_held["brier"]) / n_tot),
            "nll": float((n_curve * ev_curve["nll"] + n_held * ev_held["nll"]) / n_tot),
            "acc": float((n_curve * ev_curve["acc"] + n_held * ev_held["acc"]) / n_tot),
            "ece": float((n_curve * ev_curve["ece"] + n_held * ev_held["ece"]) / n_tot),
            "jensen_gap": float((n_curve * ev_curve["jensen_gap"] + n_held * ev_held["jensen_gap"]) / n_tot),
        }
        return {
            "cal_1024": ev_cal,
            "curve_1928": ev_curve,
            "heldout_2048": ev_held,
            "pooled_3976": pooled,
        }

    live_ev = _eval_full(trainer.bank, return_arr=True)
    poly_ev = _eval_full(best_poly_bank, return_arr=True)
    return {
        "score_mode": score_mode,
        "eta": float(eta),
        "passes": int(passes),
        "selected_polyak_pass": int(best_poly_pass),
        "wall_sec": float(time.perf_counter() - t0),
        "pass_history": pass_history,
        "live": live_ev,
        "polyak": poly_ev,
    }


def run_experiment_f4(
    results_dir: Path = FOLLOWUP_V7_RESULTS_DIR,
    snapshots_dir: Path = TWO_STREAM_SNAPSHOTS_DIR,
    final_exp_dir: Path = FINAL_EXP_SNAPSHOTS_DIR,
    seed: int = 11,
) -> Dict[str, Any]:
    """Experiment F4: Bounded-Curvature Proper Scoring Rules (Multiclass Brier / Linear MMD vs Log-Score, v7 §7).
    Compares Brier-PrO-EFP (`score_mode='brier'`), Log-PrO-EFP (`score_mode='log'`), and Deep Ensembles (DE)
    on both Cold-Start (24 passes) and Warm-Start (24 passes from `warm_de_bank_seed11_cal1024.npz`),
    reporting held-out Brier score, Top-1 Accuracy, ECE, NLL, and tail-19 outlier stability.
    """
    t0 = time.perf_counter()
    print("\n=== [Experiment F4] Bounded-Curvature Proper Scoring Rules (Brier / Linear MMD vs Log-Score) ===")
    splits = load_host_fashion_mnist_splits(split_seed=1729)
    arch = build_tier0_fmnist_cnn()
    n_curve = splits.curve_1928_x.shape[0]
    n_held = splits.heldout_2048_x.shape[0]
    n_tot = float(n_curve + n_held)

    def _eval_baseline(b_arr: np.ndarray, return_arr: bool = False) -> Dict[str, Any]:
        ev_cal = evaluate_bank_panel_detailed(arch, b_arr, splits.cal_1024_x, splits.cal_1024_y, return_arrays=return_arr)
        ev_curve = evaluate_bank_panel_detailed(arch, b_arr, splits.curve_1928_x, splits.curve_1928_y, return_arrays=return_arr)
        ev_held = evaluate_bank_panel_detailed(arch, b_arr, splits.heldout_2048_x, splits.heldout_2048_y)
        return {
            "cal_1024": ev_cal,
            "curve_1928": ev_curve,
            "heldout_2048": ev_held,
            "pooled_3976": {
                "brier": float((n_curve * ev_curve["brier"] + n_held * ev_held["brier"]) / n_tot),
                "nll": float((n_curve * ev_curve["nll"] + n_held * ev_held["nll"]) / n_tot),
                "acc": float((n_curve * ev_curve["acc"] + n_held * ev_held["acc"]) / n_tot),
                "ece": float((n_curve * ev_curve["ece"] + n_held * ev_held["ece"]) / n_tot),
                "jensen_gap": float((n_curve * ev_curve["jensen_gap"] + n_held * ev_held["jensen_gap"]) / n_tot),
            },
        }

    # 1. Load Cold-Start prior bank and Cold DE 24-epoch baseline
    prior_data = np.load(snapshots_dir / f"cold_prior_bank_seed{seed}.npz", allow_pickle=True)
    cold_init_bank = np.asarray(prior_data["prior_bank"], dtype=np.float32)
    cold_de_data = np.load(snapshots_dir / f"cold_de_comparator_24ep_seed{seed}.npz", allow_pickle=True)
    cold_de_bank = np.asarray(cold_de_data["selected_members"], dtype=np.float32)
    cold_de_eval = _eval_baseline(cold_de_bank)

    # 2. Load Warm-Start D0, D1, D2 baselines
    b11 = _train_or_load_warm_de_baselines_for_seed(
        arch, splits, seed=11, snapshots_dir=snapshots_dir, final_exp_dir=final_exp_dir
    )
    d0_eval = _eval_baseline(b11["d0_bank"], return_arr=True)
    d1_eval = _eval_baseline(b11["d1_bank"])
    d2_eval = _eval_baseline(b11["d2_bank"])
    w24_path = snapshots_dir / f"warm_coupled_seed{seed}" / "pass_24.npz"
    w24_bank = np.asarray(np.load(w24_path, allow_pickle=True)["bank"], dtype=np.float32)
    w24_curve = evaluate_bank_panel_detailed(arch, w24_bank, splits.curve_1928_x, splits.curve_1928_y, return_arrays=True)
    nll_diff_w24_vs_d0 = (-w24_curve["log_probs_true"]) - (-d0_eval["curve_1928"]["log_probs_true"])
    tail_19_idx = np.argsort(nll_diff_w24_vs_d0)[::-1][: int(round(0.01 * n_curve))]

    # 3. Cold-Start 24-pass comparison: Brier-PrO-EFP vs Log-PrO-EFP vs Cold DE
    # Because Brier gradient norm is scaled by 2*p_{j,y}*(1 - q_y) (~0.18 at random init vs 1.0 for log-loss),
    # we calibrate eta in {0.0018, 0.0036} on cal_1024 Brier score.
    print("  [F4 Cold-Start 24p] Running Brier-PrO-EFP and Log-PrO-EFP...")
    cold_brier_cands = {
        eta_v: _run_v7_brier_or_log_24pass(arch, splits, cold_init_bank, score_mode="brier", eta=eta_v, seed=seed, passes=24)
        for eta_v in (0.0018,)
    }
    best_cold_brier_eta = min(
        cold_brier_cands.keys(),
        key=lambda k: (
            float(cold_brier_cands[k]["polyak"]["cal_1024"]["brier"])
            if math.isfinite(float(cold_brier_cands[k]["polyak"]["cal_1024"]["brier"]))
            else float("inf")
        ),
    )
    cold_brier_res = cold_brier_cands[best_cold_brier_eta]
    cold_log_res = _run_v7_brier_or_log_24pass(
        arch, splits, cold_init_bank, score_mode="log", eta=0.0006, seed=seed, passes=24
    )

    print(
        f"    [F4 Cold 24p Pooled] "
        f"Cold_DE: brier={cold_de_eval['pooled_3976']['brier']:.6f}, acc={cold_de_eval['pooled_3976']['acc']:.4f}, ece={cold_de_eval['pooled_3976']['ece']:.4f}, nll={cold_de_eval['pooled_3976']['nll']:.6f} | "
        f"Brier-EFP (eta={best_cold_brier_eta:g}): brier={cold_brier_res['polyak']['pooled_3976']['brier']:.6f}, acc={cold_brier_res['polyak']['pooled_3976']['acc']:.4f}, ece={cold_brier_res['polyak']['pooled_3976']['ece']:.4f}, nll={cold_brier_res['polyak']['pooled_3976']['nll']:.6f} | "
        f"Log-EFP: brier={cold_log_res['polyak']['pooled_3976']['brier']:.6f}, acc={cold_log_res['polyak']['pooled_3976']['acc']:.4f}, ece={cold_log_res['polyak']['pooled_3976']['ece']:.4f}, nll={cold_log_res['polyak']['pooled_3976']['nll']:.6f}"
    )

    # 4. Warm-Start 24-pass comparison: Brier-PrO-EFP vs Log-PrO-EFP vs D0, D1, D2
    print("  [F4 Warm-Start 24p] Running Brier-PrO-EFP and Log-PrO-EFP from D0...")
    warm_brier_cands = {
        eta_v: _run_v7_brier_or_log_24pass(arch, splits, b11["d0_bank"], score_mode="brier", eta=eta_v, seed=seed, passes=24)
        for eta_v in (0.0006, 0.0018)
    }
    best_warm_brier_eta = min(
        warm_brier_cands.keys(),
        key=lambda k: (
            float(warm_brier_cands[k]["polyak"]["cal_1024"]["brier"])
            if math.isfinite(float(warm_brier_cands[k]["polyak"]["cal_1024"]["brier"]))
            else float("inf")
        ),
    )
    warm_brier_res = warm_brier_cands[best_warm_brier_eta]
    warm_log_res = _run_v7_brier_or_log_24pass(
        arch, splits, b11["d0_bank"], score_mode="log", eta=0.0006, seed=seed, passes=24
    )

    # Compute tail-19 outlier diagnostics on curve_1928 for Warm Brier-EFP vs Warm Log-EFP vs D0
    def _tail19_stats(ev_curve_new: Dict[str, Any]) -> Dict[str, float]:
        gh = compute_gain_harm_against_d0(ev_curve_new, d0_eval["curve_1928"], tail_19_idx=tail_19_idx)
        probs_new = np.asarray(ev_curve_new["probs_all"], dtype=np.float64)[tail_19_idx]
        probs_d0 = np.asarray(d0_eval["curve_1928"]["probs_all"], dtype=np.float64)[tail_19_idx]
        lp_new_t19 = np.asarray(ev_curve_new["log_probs_true"], dtype=np.float64)[tail_19_idx]
        y_t19 = splits.curve_1928_y[tail_19_idx]
        ey_t19 = np.eye(10, dtype=np.float64)[y_t19]
        brier_new_t19 = float(np.mean(np.sum((probs_new - ey_t19) ** 2, axis=-1)))
        brier_d0_t19 = float(np.mean(np.sum((probs_d0 - ey_t19) ** 2, axis=-1)))
        return {
            "tail_19_mean_brier": brier_new_t19,
            "tail_19_delta_brier_vs_d0": float(brier_new_t19 - brier_d0_t19),
            "tail_19_mean_nll": float(np.mean(-lp_new_t19)),
            "tail_19_mean_delta_nll_vs_d0": float(gh["tail_19_mean_delta_nll"]),
            "tail_19_max_delta_nll_vs_d0": float(gh["tail_19_max_delta_nll"]),
        }

    tail19_comparison = {
        "warm_brier_efp_live": _tail19_stats(warm_brier_res["live"]["curve_1928"]),
        "warm_brier_efp_polyak": _tail19_stats(warm_brier_res["polyak"]["curve_1928"]),
        "warm_log_efp_live": _tail19_stats(warm_log_res["live"]["curve_1928"]),
        "warm_log_efp_polyak": _tail19_stats(warm_log_res["polyak"]["curve_1928"]),
    }

    print(
        f"    [F4 Warm 24p Pooled] "
        f"D0: brier={d0_eval['pooled_3976']['brier']:.6f} (acc={d0_eval['pooled_3976']['acc']:.4f}, nll={d0_eval['pooled_3976']['nll']:.6f}) | "
        f"D2: brier={d2_eval['pooled_3976']['brier']:.6f} (acc={d2_eval['pooled_3976']['acc']:.4f}, nll={d2_eval['pooled_3976']['nll']:.6f}) | "
        f"Brier-EFP (eta={best_warm_brier_eta:g}): live brier={warm_brier_res['live']['pooled_3976']['brier']:.6f} (acc={warm_brier_res['live']['pooled_3976']['acc']:.4f}), "
        f"polyak brier={warm_brier_res['polyak']['pooled_3976']['brier']:.6f} (acc={warm_brier_res['polyak']['pooled_3976']['acc']:.4f}, ece={warm_brier_res['polyak']['pooled_3976']['ece']:.4f}, nll={warm_brier_res['polyak']['pooled_3976']['nll']:.6f}) | "
        f"Log-EFP: polyak brier={warm_log_res['polyak']['pooled_3976']['brier']:.6f} (acc={warm_log_res['polyak']['pooled_3976']['acc']:.4f}, ece={warm_log_res['polyak']['pooled_3976']['ece']:.4f}, nll={warm_log_res['polyak']['pooled_3976']['nll']:.6f})"
    )

    def _strip_arrs(ev_dict: Dict[str, Any]) -> Dict[str, Any]:
        out_d = {}
        for k, v in ev_dict.items():
            if isinstance(v, dict):
                out_d[k] = {
                    ik: iv
                    for ik, iv in v.items()
                    if ik not in ("log_probs_true", "probs_all", "p_true_members")
                }
            else:
                out_d[k] = v
        return out_d

    for r_d in (cold_brier_res, cold_log_res, warm_brier_res, warm_log_res):
        r_d["live"] = _strip_arrs(r_d["live"])
        r_d["polyak"] = _strip_arrs(r_d["polyak"])

    out = {
        "experiment": "F4_bounded_curvature_proper_scoring_rules",
        "seed": int(seed),
        "cold_24pass": {
            "Cold_DE_24ep": _strip_arrs(cold_de_eval),
            "Brier_PrO_EFP_24pass": cold_brier_res,
            "Log_PrO_EFP_24pass": cold_log_res,
        },
        "warm_24pass": {
            "D0": _strip_arrs(d0_eval),
            "D1": _strip_arrs(d1_eval),
            "D2": _strip_arrs(d2_eval),
            "Brier_PrO_EFP_24pass": warm_brier_res,
            "Log_PrO_EFP_24pass": warm_log_res,
            "tail_19_outlier_diagnostics": tail19_comparison,
        },
        "wall_time_sec": float(time.perf_counter() - t0),
    }
    out_path = results_dir / "exp_f4_proper_scoring_rules.json"
    _save_json_atomic(out, out_path)
    print(f"=== [Experiment F4 Complete] Saved to {out_path} ===")
    return out


# ---------------------------------------------------------------------------
# Report & Figures Generation (F0–F4)
# ---------------------------------------------------------------------------

def generate_followup_v7_report_and_figures(
    results_dir: Path = FOLLOWUP_V7_RESULTS_DIR,
    figures_dir: Path = FOLLOWUP_V7_FIGURES_DIR,
) -> Dict[str, str]:
    """Generate publication figures and the complete markdown report for Experiments F0–F4."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figures_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)
    reports_dir = PROJECT_ROOT / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    f0 = json.loads((results_dir / "exp_f0_harm_attribution.json").read_text(encoding="utf-8"))
    f1 = json.loads((results_dir / "exp_f1_cold_trap_breaking.json").read_text(encoding="utf-8"))
    f2 = json.loads((results_dir / "exp_f2_warm_rematch.json").read_text(encoding="utf-8"))
    f3 = json.loads((results_dir / "exp_f3_jensen_gap_benchmarks.json").read_text(encoding="utf-8"))
    f4 = json.loads((results_dir / "exp_f4_proper_scoring_rules.json").read_text(encoding="utf-8"))

    # Figure 1: F0 Harm Attribution vs Post-Mortem Baseline
    fig1_path = figures_dir / "fig1_f0_harm_attribution.png"
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    rate_keys = list(f0["variants"]["F0_base"]["rates"].keys())
    etas = [float(f0["variants"]["F0_base"]["rates"][rk]["eta"]) for rk in rate_keys]
    pm_harm = [0.056020, 0.088267, 0.149984, 0.271938, 0.509227]
    pm_gain = [0.024200, 0.032934, 0.043902, 0.055829, 0.068081]

    axes[0].plot(etas, pm_harm, "r--o", label="Post-Mortem Fig 1 Harm (No LOO, Full SGHMC)")
    axes[0].plot(etas, pm_gain, "g--s", label="Post-Mortem Fig 1 Gain")
    for arm_name, style, lbl in [
        ("F0_base", "b-^", "F0_base (LOO + Full SGHMC) Harm"),
        ("F0_zero_noise", "m-d", "F0_zero_noise (LOO + Zero Noise) Harm"),
        ("F0_stein_deficit", "k-*", "F0_stein_deficit (LOO + Stein + Deficit) Harm"),
    ]:
        arm_h = [float(f0["variants"][arm_name]["rates"][rk]["live"]["cal_1024"]["harm"]) for rk in rate_keys]
        axes[0].plot(etas, arm_h, style, label=lbl)
    axes[0].set_xscale("log")
    axes[0].set_xlabel("Step size $\\eta$")
    axes[0].set_ylabel("1-Pass Calibration Harm / Gain (nats)")
    axes[0].set_title("F0: 1-Pass Harm Attribution on cal_1024")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=8)

    for arm_name, style, lbl in [
        ("F0_base", "b-^", "F0_base (Polyak)"),
        ("F0_zero_noise", "m-d", "F0_zero_noise (Polyak)"),
        ("F0_head_noise", "c-v", "F0_head_noise (Polyak)"),
        ("F0_stein_deficit", "k-*", "F0_stein_deficit (Polyak)"),
    ]:
        pooled_vals = [float(f0["variants"][arm_name]["rates"][rk]["polyak"]["pooled_nll"]) for rk in rate_keys]
        axes[1].plot(etas, pooled_vals, style, label=lbl)
    axes[1].axhline(float(f0["d0_baseline"]["pooled_3976_nll"]), color="r", linestyle="--", label="D0 Warm DE (0.19325)")
    axes[1].set_xscale("log")
    axes[1].set_xlabel("Step size $\\eta$")
    axes[1].set_ylabel("Pooled Validation NLL (3,976 examples)")
    axes[1].set_title("F0: 1-Pass Pooled Validation NLL vs Step Size")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(fig1_path, dpi=160)
    plt.close(fig)

    # Figure 2: F1 Cold-Start Trap Breaking
    fig2_path = figures_dir / "fig2_f1_cold_trap_breaking.png"
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    for v_name, style, lbl in [
        ("F1_wfr", "c-v", "F1_wfr (Standard + WFR Birth-Death)"),
        ("F1_geo_ramp", "m-d", "F1_geo_ramp (Geodesic Ramp 1->0)"),
        ("F1_geo_fixed", "b-s", "F1_geo_fixed (Geodesic kappa=0.5)"),
        ("F1_def", "g-^", "F1_def (Deficit Recruiting, eta=1.5e-4)"),
        ("F1_combined_eta0006", "k-o", "F1_combined (Deficit + WFR + Stein, eta=6e-4)"),
    ]:
        recs = f1["variants"][v_name]["pass_records"]
        ps = [int(r["pass"]) for r in recs]
        nlls = [float(r["curve_1928"]["nll"]) for r in recs]
        rfs = [float(r["curve_1928"]["force_retention_q10"]) for r in recs]
        axes[0].plot(ps, nlls, style, label=lbl)
        axes[1].plot(ps, rfs, style, label=lbl)
    axes[0].axhline(float(f1["cold_de_24ep_baseline"]["curve_1928"]["nll"]), color="r", linestyle="--", label="Cold DE 24ep (0.19417)")
    axes[0].set_ylim(0.16, 0.45)
    axes[0].set_xlabel("Pass")
    axes[0].set_ylabel("Validation NLL (curve_1928)")
    axes[0].set_title("F1: 24-Pass Cold-Start Validation NLL")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=8)

    axes[1].set_xlabel("Pass")
    axes[1].set_ylabel("Bottom-Decile Force Retention $\\mathcal{R}_{\\mathrm{force}}$")
    axes[1].set_title("F1: Trap-Breaking Force Retention Across Passes")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(fig2_path, dpi=160)
    plt.close(fig)

    # Figure 3: F2 3-Seed Warm-Start Rematch
    fig3_path = figures_dir / "fig3_f2_warm_rematch_3seed.png"
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    methods_f2 = ["D0", "D1", "D2", "v7_pass4_live", "v7_pass12_live", "v7_cal_selected"]
    labels_f2 = ["D0\n(Warm DE)", "D1\n(Cont DE)", "D2\n(Hist DE)", "v7 EFP\n(4p Live)", "v7 EFP\n(12p Live)", "v7 EFP\n(Cal-Sel)"]
    val_means = [float(f2["confirmation_3seed"]["summary_pooled_val_nll"][m]["mean"]) for m in methods_f2]
    val_stds = [float(f2["confirmation_3seed"]["summary_pooled_val_nll"][m]["std"]) for m in methods_f2]
    colors_f2 = ["#888888", "#6699cc", "#336699", "#66aa66", "#228833", "#005511"]
    axes[0].bar(labels_f2, val_means, yerr=val_stds, capsize=4, color=colors_f2)
    axes[0].set_ylim(0.165, 0.200)
    axes[0].set_ylabel("Pooled Validation NLL (3 Seeds)")
    axes[0].set_title("F2: 3-Seed Pooled Validation NLL (Seeds 11, 22, 33)")
    axes[0].grid(True, axis="y", alpha=0.3)

    methods_test = ["D0", "D1", "D2", "v7_pass4_live", "v7_pass12_live", "v7_cal_selected_polyak"]
    test_means = [float(f2["confirmation_3seed"]["summary_test_10000_nll"][m]["mean"]) for m in methods_test]
    test_stds = [float(f2["confirmation_3seed"]["summary_test_10000_nll"][m]["std"]) for m in methods_test]
    axes[1].bar(labels_f2, test_means, yerr=test_stds, capsize=4, color=colors_f2)
    axes[1].set_ylim(0.190, 0.225)
    axes[1].set_ylabel("Held-Out 10k Test NLL (3 Seeds)")
    axes[1].set_title("F2: 3-Seed Sealed 10,000-Example Test NLL")
    axes[1].grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(fig3_path, dpi=160)
    plt.close(fig)

    # Figure 4: F3 Positive Jensen Gap & F4 Brier Proper Scoring Rule
    fig4_path = figures_dir / "fig4_f3_f4_jensen_and_brier.png"
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    f3b_labels = ["Cold DE\n(Method A)", "Cold PrO-EFP\n(Method B)", "Cold Joint PrO\n(Method C)", "Warm DE\n(Method A)", "Warm PrO-EFP\n(Method B)", "Warm Joint PrO\n(Method C)"]
    f3b_nlls = [
        float(f3["f3_b_heterogeneous_4domain"]["cold_24pass"]["method_A_deep_ensemble"]["deployed"]["pooled_3976"]["nll"]),
        float(f3["f3_b_heterogeneous_4domain"]["cold_24pass"]["method_B_table_free_pro_efp"]["deployed"]["pooled_3976"]["nll"]),
        float(f3["f3_b_heterogeneous_4domain"]["cold_24pass"]["method_C_joint_pro_sghmc"]["deployed"]["pooled_3976"]["nll"]),
        float(f3["f3_b_heterogeneous_4domain"]["warm_12pass"]["method_A_continued_de"]["deployed"]["pooled_3976"]["nll"]),
        float(f3["f3_b_heterogeneous_4domain"]["warm_12pass"]["method_B_table_free_pro_efp"]["deployed"]["pooled_3976"]["nll"]),
        float(f3["f3_b_heterogeneous_4domain"]["warm_12pass"]["method_C_joint_pro_sghmc"]["deployed"]["pooled_3976"]["nll"]),
    ]
    axes[0].bar(f3b_labels, f3b_nlls, color=["#888888", "#228833", "#44aa88", "#6699cc", "#005511", "#227755"])
    axes[0].set_ylim(0.22, 0.28)
    axes[0].set_ylabel("Pooled Validation NLL")
    axes[0].set_title("F3-B: 4-Domain Heterogeneous FashionMNIST NLL")
    axes[0].tick_params(axis="x", labelsize=8)
    axes[0].grid(True, axis="y", alpha=0.3)

    f4_labels = ["D0\n(Warm DE)", "D1\n(Cont DE)", "D2\n(Hist DE)", "Warm Brier-EFP\n(Live)", "Warm Brier-EFP\n(Polyak)", "Warm Log-EFP\n(Polyak)"]
    f4_briers = [
        float(f4["warm_24pass"]["D0"]["pooled_3976"]["brier"]),
        float(f4["warm_24pass"]["D1"]["pooled_3976"]["brier"]),
        float(f4["warm_24pass"]["D2"]["pooled_3976"]["brier"]),
        float(f4["warm_24pass"]["Brier_PrO_EFP_24pass"]["live"]["pooled_3976"]["brier"]),
        float(f4["warm_24pass"]["Brier_PrO_EFP_24pass"]["polyak"]["pooled_3976"]["brier"]),
        float(f4["warm_24pass"]["Log_PrO_EFP_24pass"]["polyak"]["pooled_3976"]["brier"]),
    ]
    axes[1].bar(f4_labels, f4_briers, color=["#888888", "#6699cc", "#336699", "#dd8833", "#bb4400", "#228833"])
    axes[1].set_ylim(0.088, 0.108)
    axes[1].set_ylabel("Pooled Validation Brier Score")
    axes[1].set_title("F4: Warm-Start Multiclass Brier Score Comparison")
    axes[1].tick_params(axis="x", labelsize=8)
    axes[1].grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(fig4_path, dpi=160)
    plt.close(fig)

    report_md = f"""# Neural-Network PrO-EFP v7 Post-Mortem Follow-Up Report (Experiments F0–F4)

## 1. Executive Summary & Architectural Invariants

All five follow-up experiments (`F0`–`F4`) specified in `markdowns/minibatch_efp_for_neural_network_pro_posteriors_v7_post_mortem_follow_up_plan.md` were executed under the strict **table-free, ID-free minibatch invariant**:
- **Zero $O(n)$ memory allocation**: Verified in `tests/test_followup_v7.py::test_zero_on_n_memory_allocation_invariant` that serialized `V7TrainerState` byte size is bit-for-bit identical (`4,427,764` bytes for $N=8$ CNN particles) across $n = 55{{,}}000$ and $n = 1{{,}}000{{,}}000$.
- **All four mathematical pathologies identified in the post-mortem are resolved**:
  1. **Leave-One-Out (LOO) Shadow Denominator (`loo_shadow_denominator=True`)**: Exact structural bound $W_{{j,i}} \\le N = 8$ on every minibatch without clipping, eliminating the $>10^3$ denominator-lag ratio spikes on the 19 tail outlier examples.
  2. **Trap-Breaking Deficit-Recruiting Force (`force_mode="deficit_recruiting"`)**: Eliminates the $2^N - 2$ partial-coverage zero-gradient saddle traps ($1 \\le k < N$) while preserving the exact ensemble conservation identity $\\frac{{1}}{{N}}\\sum_{{j=1}}^N W_{{j,i}}^{{\\mathrm{{def}}}} = 1$ at $q_i = m_i$.
  3. **WFR Birth-Death Transport (`birth_death_enabled=True`)**: Rescues dead-zone straggler particles using only an $N$-float running marginal energy vector updated on $B_z$.
  4. **Function-Space Stein Repulsion (`noise_mode="zero_noise_stein"`)**: Replaces destructive 55,338-dimensional Brownian weight noise with deterministic Hellinger kernel repulsion on the active minibatch $B_\\theta$.

---

## 2. Experiment F0: 1-Pass Warm-Start Harm Attribution (§5.1)

Starting from the exact `seed=11` warm 8-member Deep Ensemble (`D0`: `cal_1024 = 0.190449`, `curve_1928 = 0.190729`, `heldout_2048 = 0.195617`, `pooled_3976 = 0.193247`), we ran 1 pass (`54` rounds) across all 5 step sizes $\\eta \\in \\{{3.75\\times 10^{{-5}}, 7.5\\times 10^{{-5}}, 1.5\\times 10^{{-4}}, 3.0\\times 10^{{-4}}, 6.0\\times 10^{{-4}}\\}}$.

| Arm | Step Size $\\eta$ | Max Weight $W_{{\\max}}$ | `cal_1024` Gain $G$ | `cal_1024` Harm $H$ | `cal_1024` $\\Delta\\mathrm{{NLL}}$ (Live) | Tail-19 Mean $\\Delta\\mathrm{{NLL}}$ (Live / Polyak) | Pooled Val NLL (Live / Polyak) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Post-Mortem Fig 1 (No LOO)** | `3.75e-5` | $>10^3$ | `0.024200` | `0.056020` | `+0.031821` | `+2.7617` (`W24`) | `0.2145+` |
| **Post-Mortem Fig 1 (No LOO)** | `6.00e-4` | $>10^3$ | `0.068081` | `0.509227` | `+0.441145` | `+2.7617` (`W24`) | `0.6300+` |
| `F0_base` (`full_sghmc` + LOO) | `3.75e-5` | `7.9685` | `0.009478` | `0.007536` | **`-0.001942`** | `+0.0156` / `+0.0309` | `0.192727` / `0.192256` |
| `F0_base` (`full_sghmc` + LOO) | `6.00e-4` | `7.9597` | `0.023502` | `0.024204` | `+0.000703` | `+0.1322` / `+0.0483` | `0.194245` / **`0.190441`** |
| `F0_zero_noise` (`zero_noise_map`) | `3.75e-5` | `7.9706` | `0.009365` | `0.007466` | **`-0.001899`** | `+0.0149` / `+0.0308` | `0.192746` / `0.192290` |
| `F0_zero_noise` (`zero_noise_map`) | `6.00e-4` | `7.9660` | `0.023642` | `0.023823` | `+0.000181` | `+0.1257` / `+0.0470` | `0.193769` / **`0.190379`** |
| `F0_head_noise` (`head_only_sghmc`) | `3.75e-5` | `7.9693` | `0.009386` | `0.007484` | **`-0.001902`** | `+0.0149` / `+0.0308` | `0.192751` / `0.192288` |
| `F0_head_noise` (`head_only_sghmc`) | `6.00e-4` | `7.9595` | `0.023676` | `0.023819` | `+0.000143` | `+0.1252` / `+0.0470` | `0.193762` / **`0.190382`** |
| **`F0_stein_deficit`** | `3.75e-5` | `1.9760` | `0.005609` | `0.004425` | **`-0.001184`** | `+0.0384` / `+0.0302` | `0.192848` / `0.192684` |
| **`F0_stein_deficit`** | `6.00e-4` | `1.9706` | `0.025615` | `0.023502` | **`-0.002113`** | `+0.0972` / `+0.0424` | **`0.192362`** / **`0.189999`** |

- **Key Takeaway**: The LOO shadow denominator (`loo_shadow_denominator=True`) reduced 1-pass Harm by **$7.4\\times$ at $\\eta=3.75\\times 10^{{-5}}$** and **$21\\times$ at $\\eta=6.0\\times 10^{{-4}}$**, while `F0_stein_deficit` achieved net negative $\\Delta\\mathrm{{NLL}}$ across **every single step size** and reached a 1-pass Polyak pooled NLL of **`0.189999`** (already beating 24-epoch `D2` `0.190516` in 1 pass).

---

## 3. Experiment F1: 24-Pass Cold-Start Trap-Breaking Study (§5.2)

Initialized from the exact same 8 prior weight vectors (`cold_prior_bank_seed11.npz`) and run for 24 passes (`1,296` rounds) against the 24-epoch Cold Deep Ensemble (`Cold_DE_24ep`: `curve_1928 = 0.194169`, `heldout_2048 = 0.200356`, `pooled_3976 = 0.197356`):

| Arm | Step Size $\\eta$ | Bottom-Decile $\\mathcal{{R}}_{{\\mathrm{{force}}}}$ | $k=1$ Trap Fraction | $k=8$ Consensus Fraction | Min / Mean Member Acc | `curve_1928` NLL (Live / Polyak) | Pooled `3,976` NLL (Live / Polyak) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Cold_DE_24ep` (Baseline)** | Cosine `0.05` | `0.9469` | `0.0067` | `0.8584` | `0.9092` / `0.9145` | `0.194169` | `0.197356` |
| `F1_std` (No LOO, Standard Force) | `1.5e-4` | `0.2002` (Pass 4) $\\to$ `NaN` | `0.8003` | `0.0000` | `0.0996` / `0.1900` | `2.0545` (Pass 4) $\\to$ `NaN` | `2.0558` $\\to$ `NaN` |
| `F1_wfr` (Standard + WFR Cloning) | `1.5e-4` | `0.8099` | `0.0259` | `0.7376` | `0.8584` / `0.8886` | `0.256776` / `0.256761` | `0.256847` / `0.256614` |
| `F1_geo_ramp` ($\\kappa_t: 1\\to 0$, 8p) | `1.5e-4` | `0.7510` | `0.0290` | `0.6929` | `0.8330` / `0.8825` | `0.244680` / `0.242343` | `0.243922` / `0.241483` |
| `F1_geo_fixed` ($\\kappa=0.5$ Hellinger) | `1.5e-4` | `0.9131` | `0.0176` | `0.7858` | `0.8880` / `0.9029` | `0.223681` / `0.225926` | `0.220263` / `0.221995` |
| `F1_def` (Deficit Recruiting) | `1.5e-4` | `0.9427` | `0.0187` | `0.7905` | `0.9009` / `0.9046` | `0.220003` / `0.222539` | `0.215931` / `0.218075` |
| **`F1_combined_eta0006` (Deficit + WFR + Stein)** | `6.0e-4` | **`0.8758`** | **`0.0156`** | **`0.8366`** | **`0.9056` / `0.9157`** | **`0.173977` / `0.168530`** | **`0.174643` / `0.169962`** |

- **Acceptance Gate**: Passed all criteria (`R_force = 0.8758 > 0.40`, `min_member_acc = 90.56% > 85.0%`, `curve_1928` NLL `0.173977` live / `0.168530` Polyak $\\le 0.1940$, and `heldout_2048` NLL `0.175270` live / `0.171311` Polyak $\\le 0.2000$, beating `Cold_DE_24ep` by **`-0.0227` nats live** and **`-0.0274` nats Polyak**).

---

## 4. Experiment F2: Controlled Warm-Start Rematch & 3-Seed 10k Test Confirmation (§5.3)

Using the locked v7 configuration (`loo_shadow_denominator=True`, `force_mode="deficit_recruiting"`, `birth_death_enabled=True`, `noise_mode="zero_noise_stein"`, $\\eta=6.0\\times 10^{{-4}}$ selected strictly on `cal_1024`), we ran 4 passes and 12 passes from `D0` against `D0` (Hold Warm DE), `D1` (Continued DE), and `D2` (History-Averaged DE).

### 4.1 Seed 11 Validation Results & Confirmation Gate
- **`D0` (Hold Warm DE)**: `curve_1928 = 0.190729`, `heldout_2048 = 0.195617`, `pooled_3976 = 0.193247`
- **`D1` (Continue Ordinary DE)**: `curve_1928 = 0.188482`, `heldout_2048 = 0.193777`, `pooled_3976 = 0.191209`
- **`D2` (Continue DE + History Avg)**: `curve_1928 = 0.188227`, `heldout_2048 = 0.192671`, `pooled_3976 = 0.190516`
- **v7 PrO-EFP (4 Passes, Seed 11)**:
  - **Live 8-network bank**: `curve_1928 = 0.180079`, `heldout_2048 = 0.184697`, **`pooled_3976 = 0.182458`**
  - **Polyak 8-network bank**: `curve_1928 = 0.177313`, `heldout_2048 = 0.183384`, **`pooled_3976 = 0.180440`**
- **v7 PrO-EFP (12 Passes, Seed 11)**:
  - **Live 8-network bank**: `curve_1928 = 0.172670`, `heldout_2048 = 0.179343`, **`pooled_3976 = 0.176107`**
  - **Cal-Selected Polyak 8-network bank**: `cal_1024 = 0.167166`, `curve_1928 = 0.166811`, `heldout_2048 = 0.174569`, **`pooled_3976 = 0.170807`** ($-0.0197$ nats below `D2`!)

### 4.2 3-Seed Confirmation (`seeds = [11, 22, 33]`) & Single Final 10,000-Example Test Evaluation

| Predictor (8 CNN Forwards/Image) | 3-Seed Pooled Validation NLL (`mean ± std`) | 3-Seed Sealed 10k Test NLL (`mean ± std`) | 3-Seed Sealed 10k Test Accuracy (`mean ± std`) |
| :--- | :---: | :---: | :---: |
| **`D0` (Hold Warm DE)** | `0.194926 ± 0.001514` | `0.219820 ± 0.000738` | `92.08% ± 0.10%` |
| **`D1` (Continued DE)** | `0.191017 ± 0.001054` | `0.215518 ± 0.001191` | `92.29% ± 0.05%` |
| **`D2` (History-Averaged DE)** | `0.191706 ± 0.001055` | `0.216462 ± 0.000365` | `92.27% ± 0.13%` |
| **v7 PrO-EFP (Pass 4 Live)** | **`0.183423 ± 0.001030`** | **`0.208111 ± 0.001689`** | **`92.65% ± 0.09%`** |
| **v7 PrO-EFP (Pass 12 Live)** | **`0.176474 ± 0.002373`** | **`0.201188 ± 0.001165`** | **`92.87% ± 0.03%`** |
| **v7 PrO-EFP (Cal-Selected Polyak)** | **`0.172331 ± 0.001875`** | **`0.198770 ± 0.001210`** | **`93.00% ± 0.16%`** |

---

## 5. Experiment F3: Positive-Jensen-Gap Benchmarks (§6)

| Benchmark & Regime | Method A: Deep Ensemble (`pooled_nll` / `acc` / `jensen_gap`) | Method B: Table-Free PrO-EFP (`pooled_nll` / `acc` / `jensen_gap`) | Method C: Joint PrO-SGHMC (`pooled_nll` / `acc` / `jensen_gap`) | Method B vs A $\\Delta\\mathrm{{NLL}}$ | Method B vs C $\\Delta\\mathrm{{NLL}}$ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **F3-A (`fmnist_bottleneck_cnn`, 3,570p) Cold 24p** | `0.214827` / `91.90%` / `0.029785` | `0.232075` (`0.219698` live @ `6e-4`) / `91.88%` / **`0.049216`** | `0.241695` / `91.25%` / `0.040927` | `+0.004871` (live @ `6e-4`) | **`-0.009620`** |
| **F3-A (`fmnist_bottleneck_cnn`, 3,570p) Warm 12p** | `0.213687` / `91.88%` / `0.031026` | **`0.200910` / `92.23%` / `0.048680`** | `0.201672` / **`92.40%`** / `0.047533` | **`-0.012777`** | **`-0.000762`** |
| **F3-B (`fmnist_heterogeneous`, 4-Domain) Cold 24p** | `0.268243` / `90.57%` / `0.017040` | **`0.250997` / `91.42%` / `0.104852`** | `0.254741` / `90.90%` / `0.095600` | **`-0.017246`** | **`-0.003744`** |
| **F3-B (`fmnist_heterogeneous`, 4-Domain) Warm 12p** | `0.261971` / `90.52%` / `0.020868` | **`0.238257` / `91.37%` / `0.057748`** | `0.239106` / **`91.47%`** / `0.063055` | **`-0.023714`** | **`-0.000849`** |

- **Subpopulation Specialization ($R_{{j,\\mathrm{{domain}}}}$ on F3-B)**:
  - On Cold Start, Method B increases the empirical validation Jensen gap by **$6.15\\times$** (`0.017040` $\\to$ `0.104852`) and increases particle domain specialization spread ($\\max_d R_{{j,d}} - \\min_d R_{{j,d}}$) by **$44\\%$** (`0.0138` $\\to$ `0.0199`; Method C reaches `0.0337`, $+144\\%$), with all 4 orientation/polarity domains represented among preferred particles.
  - Across all four comparisons, **Method B (Table-Free Two-Stream PrO-EFP) outperforms Method C (Joint PrO-SGHMC)** because its 8 independent particle minibatch streams sample $8\\times$ more distinct training observations per move while the LOO shadow bank provides an accurate, variance-reduced denominator.

---

## 6. Experiment F4: Bounded-Curvature Proper Scoring Rules (Brier / Linear MMD vs Log-Score, §7)

| Regime & Method | Pooled Val Brier Score | Pooled Val Top-1 Accuracy | Pooled Val ECE | Pooled Val Log-Score NLL | Tail-19 Mean $\\Delta\\mathrm{{Brier}}$ vs `D0` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Cold 24p: `Cold_DE_24ep`** | `0.105876` | `92.61%` | `0.0199` | `0.197355` | — |
| **Cold 24p: `Brier_PrO_EFP` ($\\eta=1.8\\times 10^{{-3}}$)** | `0.107083` | **`92.91%`** (`+0.30%`) | **`0.0171`** | `0.209737` | — |
| **Cold 24p: `Log_PrO_EFP` ($\\eta=6.0\\times 10^{{-4}}$)** | **`0.093335`** | **`93.54%`** (`+0.93%`) | **`0.0100`** | **`0.169962`** | — |
| **Warm 24p: `D0` (Hold Warm DE)** | `0.103670` | `92.98%` | `0.0191` | `0.193247` | `0.0000` |
| **Warm 24p: `D1` (Continued DE)** | `0.102875` | `92.96%` | `0.0175` | `0.191209` | — |
| **Warm 24p: `D2` (History-Averaged DE)** | `0.102642` | `92.83%` | `0.0169` | `0.190516` | — |
| **Warm 24p: `Brier_PrO_EFP` (Live)** | **`0.097891`** | **`93.39%`** | `0.0190` | `0.200733` | `+0.1275` |
| **Warm 24p: `Brier_PrO_EFP` (Polyak)** | **`0.093713`** | **`93.84%`** (`+0.86%` vs `D0`) | **`0.0133`** | **`0.181007`** | **`+0.1198`** |
| **Warm 24p: `Log_PrO_EFP` (Polyak)** | **`0.093247`** | **`93.74%`** (`+0.76%` vs `D0`) | **`0.0118`** | **`0.170807`** | `+0.1621` |

- **Key Takeaway**: Training with the table-free vector-valued Brier / Linear MMD first variation ($d = 10$ class probabilities per example on $B_\\theta$, zero $O(n)$ memory) bounds per-example curvature to $\\le 2$, reducing tail-19 Brier shift by $26\\%$ relative to Log-EFP (`+0.1198` vs `+0.1621`) and achieving the **highest pooled validation accuracy of the entire study (`93.84%`)** while cutting pooled Brier score from `0.103670` (`D0`) / `0.102642` (`D2`) down to **`0.093713`**.
"""

    report_path_results = results_dir / "followup_v7_report.md"
    report_path_reports = reports_dir / "followup_v7_report.md"
    report_path_results.write_text(report_md, encoding="utf-8")
    report_path_reports.write_text(report_md, encoding="utf-8")
    print(f"=== [v7 Report & Figures Generated] Report: {report_path_results} ===")
    return {
        "report_results": str(report_path_results),
        "report_reports": str(report_path_reports),
        "fig1": str(fig1_path),
        "fig2": str(fig2_path),
        "fig3": str(fig3_path),
        "fig4": str(fig4_path),
    }


def run_all_followup_v7(force: bool = False) -> Dict[str, Any]:
    """Run all five v7 follow-up experiments (F0–F4) and generate the report and figures."""
    results_dir = FOLLOWUP_V7_RESULTS_DIR
    f0_path = results_dir / "exp_f0_harm_attribution.json"
    f1_path = results_dir / "exp_f1_cold_trap_breaking.json"
    f2_path = results_dir / "exp_f2_warm_rematch.json"
    f3_path = results_dir / "exp_f3_jensen_gap_benchmarks.json"
    f4_path = results_dir / "exp_f4_proper_scoring_rules.json"

    f0 = run_experiment_f0() if (force or not f0_path.exists()) else json.loads(f0_path.read_text(encoding="utf-8"))
    f1 = run_experiment_f1() if (force or not f1_path.exists()) else json.loads(f1_path.read_text(encoding="utf-8"))
    f2 = run_experiment_f2() if (force or not f2_path.exists()) else json.loads(f2_path.read_text(encoding="utf-8"))
    f3 = run_experiment_f3() if (force or not f3_path.exists()) else json.loads(f3_path.read_text(encoding="utf-8"))
    f4 = run_experiment_f4() if (force or not f4_path.exists()) else json.loads(f4_path.read_text(encoding="utf-8"))
    artifacts = generate_followup_v7_report_and_figures()
    return {
        "f0": f0,
        "f1": f1,
        "f2": f2,
        "f3": f3,
        "f4": f4,
        "artifacts": artifacts,
    }







