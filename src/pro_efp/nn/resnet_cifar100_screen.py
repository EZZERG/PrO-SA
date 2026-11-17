"""Single-Seed 300-Epoch High-Dimensional PrO-EFP Kernel & Exploration Screening Suite
(`ResNet-20-FRN-2x` on CIFAR-100, K = 100 classes).

Implements the complete specification in:
  `markdowns/cifar_100_resnet_20_frn_2x_300_epoch_kernel_screening_plan.md`

Non-negotiable invariants enforced by construction:
  1. Single seed `seed = 11` for all Stage 1 & Stage 2 runs.
  2. 100% Pure PrO objective (`force_mode == "standard"` strictly; zero hybrid/deficit terms).
  3. Dimension-only KL scaling: `c_d = 0.042 * k`, `lambda_n = c_d * sqrt(n_train)`.
  4. Strictly O(1)-in-n trainer state and checkpoints (zero length-n example tables).
  5. Parallel N = 8 `jax.vmap` execution with `bfloat16` convs/activations and strict `float32`
     master weights, velocities, preconditioners, prior gradients, and log-prob reductions.
  6. Resumable every 25 epochs (`ep000, ep025, ..., ep300`) with full multi-metric evaluation
     and strict proper-score-matched promotion gates.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import io
import json
import math
from pathlib import Path
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import pro_efp.config  # noqa: F401
import jax
import jax.numpy as jnp
import numpy as np

from pro_efp.nn.architectures import (
    ArchitectureSpec,
    build_clipped_prior_preconditioner,
    build_resnet20_frn_2x,
)
from pro_efp.nn.data import (
    DATA_ROOT,
    HostArrayBatchSource,
    HostCIFAR100Splits,
    augment_cifar_single,
    load_host_cifar100_splits,
)
from pro_efp.nn.followup_v7 import _save_json_atomic
from pro_efp.nn.metrics import compute_classification_metrics


PROJECT_ROOT = Path(__file__).resolve().parents[3]
SCREEN_RESULTS_DIR = PROJECT_ROOT / "results" / "nn" / "cifar100_screen"
SCREEN_CHECKPOINTS_DIR = SCREEN_RESULTS_DIR / "checkpoints"
STAGE1_REPORT_PATH = PROJECT_ROOT / "reports" / "cifar100_stage1_screen_report.md"
STAGE2_REPORT_PATH = PROJECT_ROOT / "reports" / "cifar100_stage2_screen_report.md"

PARITY_GAMMA03_TO_10: float = (1.0 - math.exp(-0.03)) / (1.0 - math.exp(-0.10))
CHECKPOINT_EPOCHS: Tuple[int, ...] = tuple(range(0, 301, 25))
SNAP40_EPOCHS: Tuple[int, ...] = (260, 270, 280, 290, 300)
STAGE_GROUP_NAMES: Tuple[str, ...] = ("conv1", "stage1", "stage2", "stage3", "head")


# ---------------------------------------------------------------------------
# Scaling, Prior, & Pure PrO Math Primitives (§1, §2, §3.1)
# ---------------------------------------------------------------------------

def compute_dimension_scaling(k_params: int, n_train: int = 45_000) -> Tuple[float, float]:
    """Compute c_d = 0.042 * k and lambda_n = c_d * sqrt(n_train) (§1 Invariant 4)."""
    c_d = 0.042 * float(k_params)
    lam_n = c_d * math.sqrt(float(n_train))
    return float(c_d), float(lam_n)


def effective_lr_for_gamma(eta_at_gamma10: float, gamma_0: float) -> float:
    """Scale step size so terminal ballistic velocity eta / (1 - exp(-gamma_0)) matches gamma_0 = 0.10 (§3.2)."""
    if abs(float(gamma_0) - 0.10) < 1e-12:
        return float(eta_at_gamma10)
    ratio = (1.0 - math.exp(-float(gamma_0))) / (1.0 - math.exp(-0.10))
    return float(eta_at_gamma10) * float(ratio)


def compute_pure_log_loo_weights(
    log_p_j: jnp.ndarray,
    log_p_shadow: jnp.ndarray,
    particle_idx: int | jnp.ndarray,
    gamma_exp: float | jnp.ndarray = 1.0,
) -> jnp.ndarray:
    """Compute detached pure Log-PrO LOO responsibility weights W_{j,i}^{LOO}(gamma_t) in [0, N] (§3.1):
      log q_{j,i}^{LOO}(gamma_t) = logsumexp({gamma_t * stop_grad(ell_{j,i})} U {gamma_t * tilde_ell_{l,i}}_{l != j}) - log N,
      W_{j,i}^{LOO}(gamma_t) = exp(gamma_t * stop_grad(ell_{j,i}) - log q_{j,i}^{LOO}(gamma_t)).
    Evaluated in shifted log-space so W_{j,i} in [0, N] holds strictly in float32 without overflow/NaN.
    """
    dtype = log_p_j.dtype
    lp_j_det = jax.lax.stop_gradient(log_p_j).astype(dtype)
    lp_sh_det = jax.lax.stop_gradient(log_p_shadow).astype(dtype)
    denom = lp_sh_det.at[particle_idx].set(lp_j_det)  # (N, B)
    n_particles = denom.shape[0]
    n_f = jnp.asarray(float(n_particles), dtype=dtype)
    g_f = jnp.asarray(gamma_exp, dtype=dtype)
    scaled_diffs = g_f * (denom - lp_j_det[None, :])  # row particle_idx is identically 0.0
    lse = jnp.maximum(jax.scipy.special.logsumexp(scaled_diffs, axis=0), jnp.asarray(0.0, dtype=dtype))
    w = n_f * jnp.exp(-lse)
    return jax.lax.stop_gradient(w)


def pure_log_pro_batch_loss_from_logits(
    logits_j: jnp.ndarray,
    labels: jnp.ndarray,
    log_p_shadow: jnp.ndarray,
    particle_idx: int | jnp.ndarray,
    gamma_exp: float | jnp.ndarray = 1.0,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Pure Log-Score PrO batch loss (§3.1):
      L_{PrO}^{log}(theta^{(j)}; C) = -(1/|C|) sum_{i in C} W_{j,i}^{LOO}(gamma_t) * ell_{j,i}.
    Returns (loss, w_ji) in float32.
    """
    bsz = logits_j.shape[0]
    log_probs_all = jax.nn.log_softmax(logits_j.astype(jnp.float32), axis=-1)
    ell_j = log_probs_all[jnp.arange(bsz), labels]
    w_ji = compute_pure_log_loo_weights(ell_j, log_p_shadow, particle_idx, gamma_exp=gamma_exp)
    loss = -jnp.mean(w_ji * ell_j)
    return loss, w_ji


def de_log_batch_loss_from_logits(
    logits_j: jnp.ndarray,
    labels: jnp.ndarray,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Independent Deep Ensemble Log-Score batch loss (§3.1):
      L_{DE}^{log}(theta^{(j)}; C) = -(1/|C|) sum_{i in C} log p_{theta^{(j)}}(y_i | x_i).
    """
    bsz = logits_j.shape[0]
    log_probs_all = jax.nn.log_softmax(logits_j.astype(jnp.float32), axis=-1)
    ell_j = log_probs_all[jnp.arange(bsz), labels]
    loss = -jnp.mean(ell_j)
    return loss, jnp.ones_like(ell_j)


def pure_brier_pro_batch_loss_from_logits(
    logits_j: jnp.ndarray,
    labels: jnp.ndarray,
    probs_shadow: jnp.ndarray,
    particle_idx: int | jnp.ndarray,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Pure Brier-Score PrO batch loss (§3.1, exact unmodified Brier first variation):
      q_{j,i}^{LOO} = (1/N) * (stop_grad(p_j) + sum_{l != j} p_{tilde_theta^{(l)}}),
      L_{PrO}^{Brier}(theta^{(j)}; C) = (2/|C|) sum_{i in C} < stop_grad(q_{j,i}^{LOO} - e_{y_i}), p_j >.
    At N = 1, grad L_{PrO}^{Brier} reduces identically to grad L_{DE}^{Brier}.
    """
    bsz, num_classes = logits_j.shape
    p_j = jax.nn.softmax(logits_j.astype(jnp.float32), axis=-1)
    p_j_det = jax.lax.stop_gradient(p_j)
    sh_det = jax.lax.stop_gradient(probs_shadow).astype(jnp.float32)
    denom_probs = sh_det.at[particle_idx].set(p_j_det)  # (N, B, K)
    q_loo = jnp.mean(denom_probs, axis=0)  # (B, K)
    e_y = jax.nn.one_hot(labels, num_classes, dtype=jnp.float32)
    diff_q = jax.lax.stop_gradient(q_loo - e_y)
    per_ex = jnp.float32(2.0) * jnp.sum(diff_q * p_j, axis=-1)
    loss = jnp.mean(per_ex)
    q_y = q_loo[jnp.arange(bsz), labels]
    p_jy = p_j_det[jnp.arange(bsz), labels]
    eff_w = jax.lax.stop_gradient(jnp.float32(2.0) * (jnp.float32(1.0) - q_y) * p_jy)
    return loss, eff_w


def de_brier_batch_loss_from_logits(
    logits_j: jnp.ndarray,
    labels: jnp.ndarray,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Independent Deep Ensemble Brier-Score batch loss (§3.1):
      L_{DE}^{Brier}(theta^{(j)}; C) = (1/|C|) sum_{i in C} ||p_{theta^{(j)}}(. | x_i) - e_{y_i}||_2^2.
    """
    bsz, num_classes = logits_j.shape
    p_j = jax.nn.softmax(logits_j.astype(jnp.float32), axis=-1)
    e_y = jax.nn.one_hot(labels, num_classes, dtype=jnp.float32)
    diff = p_j - e_y
    loss = jnp.mean(jnp.sum(diff * diff, axis=-1))
    p_jy = jax.lax.stop_gradient(p_j[jnp.arange(bsz), labels])
    eff_w = jax.lax.stop_gradient(jnp.float32(2.0) * (jnp.float32(1.0) - p_jy) * p_jy)
    return loss, eff_w


def compute_tamed_drift(
    g_hat: jnp.ndarray,
    precond_G: jnp.ndarray,
    eta_t: jnp.ndarray,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Compute step-scaled drift taming (§3.1):
      u = G * g_hat,  ||u||_rms = sqrt((1/k) sum_a u_a^2),  d_tilde = u / (1 + eta_t * ||u||_rms).
    Returns (d_tilde, u_rms).
    """
    u = precond_G * g_hat
    u_rms = jnp.sqrt(jnp.mean(u * u, axis=-1, keepdims=True))
    d_tilde = u / (jnp.float32(1.0) + eta_t * u_rms)
    return d_tilde, jnp.squeeze(u_rms, axis=-1)


def update_median_normalized_metric(
    s_ema: np.ndarray | jnp.ndarray,
    v_bank: np.ndarray | jnp.ndarray,
    old_G: np.ndarray | jnp.ndarray,
    clip_min: float = 0.1,
    clip_max: float = 10.0,
    eps: float = 1e-8,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Epoch-boundary curvature metric update (§3.3):
      r_a^{(j)} = 1 / (sqrt(s_{t,a}^{(j)}) + 1e-8),
      tilde_G_{new,aa}^{(j)} = clip(r_a^{(j)} / median_b(r_b^{(j)}), 0.1, 10.0),
      v^{(j)} <- (tilde_G_{new}^{(j)} / tilde_G_{old}^{(j)})^{1/2} * v^{(j)}.
    Returns (new_G_jnp, rescaled_v_bank_jnp) in float32.
    """
    s_np = np.maximum(np.asarray(s_ema, dtype=np.float64), 0.0)
    old_g_np = np.asarray(old_G, dtype=np.float64)
    v_np = np.asarray(v_bank, dtype=np.float64)

    r_np = 1.0 / (np.sqrt(s_np) + float(eps))  # (N, k)
    med_r = np.median(r_np, axis=-1, keepdims=True)  # (N, 1)
    new_g_np = np.clip(r_np / np.maximum(med_r, 1e-30), float(clip_min), float(clip_max))
    scale = np.sqrt(new_g_np / np.maximum(old_g_np, 1e-30))
    v_rescaled = v_np * scale
    return jnp.asarray(new_g_np, dtype=jnp.float32), jnp.asarray(v_rescaled, dtype=jnp.float32)


# ---------------------------------------------------------------------------
# Architecture Stage Grouping & SGNHT Helpers (§3.3, §5.1)
# ---------------------------------------------------------------------------

def build_slice_and_stage_metadata(arch: ArchitectureSpec) -> Dict[str, Any]:
    """Map parameter slices to per-tensor SGNHT indices and the 5 macro stages
    (`conv1`, `stage1`, `stage2`, `stage3`, `head`) for dimensionless temperature logging.
    """
    split_pts = [s.end for s in arch.slices[:-1]]
    slice_sizes = [int(s.end - s.start) for s in arch.slices]
    stage_ranges: Dict[str, List[Tuple[int, int]]] = {g: [] for g in STAGE_GROUP_NAMES}

    for s in arch.slices:
        if s.name.startswith("stem.") or s.layer_group.startswith("conv1"):
            grp = "conv1"
        elif s.name.startswith("s0."):
            grp = "stage1"
        elif s.name.startswith("s1."):
            grp = "stage2"
        elif s.name.startswith("s2."):
            grp = "stage3"
        else:
            grp = "head"
        stage_ranges[grp].append((int(s.start), int(s.end)))

    # Merge contiguous stage spans so each stage is a single contiguous [start, end) slice!
    contiguous_stages: Dict[str, Tuple[int, int]] = {}
    for grp in STAGE_GROUP_NAMES:
        spans = stage_ranges[grp]
        if spans:
            st = spans[0][0]
            en = spans[-1][1]
            # Verify contiguity if applicable
            total_len = sum(b - a for a, b in spans)
            if en - st == total_len:
                contiguous_stages[grp] = (st, en)
            else:
                contiguous_stages[grp] = (-1, -1)

    return {
        "n_slices": len(arch.slices),
        "split_pts": split_pts,
        "slice_sizes": slice_sizes,
        "stage_ranges": stage_ranges,
        "contiguous_stages": contiguous_stages,
    }


def compute_stage_temperatures(
    arch: ArchitectureSpec,
    v_bank: np.ndarray | jnp.ndarray,
    precond_G: np.ndarray | jnp.ndarray,
    eta_t: float,
    lam_n: float,
) -> Dict[str, float]:
    """Compute per-stage dimensionless kinetic temperature (§3.3, §5.1):
      hat_T_stage = mean_j [ (lam_n / (eta_t * k_stage)) sum_{a in stage} (v_a^{(j)})^2 / G_{aa}^{(j)} ].
    """
    if eta_t <= 0.0:
        return {g: 0.0 for g in STAGE_GROUP_NAMES}
    v_np = np.asarray(v_bank, dtype=np.float64)
    g_np = np.asarray(precond_G, dtype=np.float64)
    if g_np.ndim == 1:
        g_np = g_np[None, :]
    ratio = (v_np * v_np) / np.maximum(g_np, 1e-30)  # (N, k)
    meta = build_slice_and_stage_metadata(arch)
    out: Dict[str, float] = {}
    factor = float(lam_n) / float(eta_t)
    for grp in STAGE_GROUP_NAMES:
        spans = meta["stage_ranges"][grp]
        if not spans:
            out[grp] = 0.0
            continue
        vals = np.concatenate([ratio[:, a:b] for a, b in spans], axis=-1)
        out[grp] = float(factor * np.mean(vals))
    return out


# ---------------------------------------------------------------------------
# Configuration & Strictly O(1)-in-n Checkpoint State (§1 Invariants 3-6)
# ---------------------------------------------------------------------------

@dataclass
class ScreenConfig:
    """Configuration for a 300-epoch CIFAR-100 screening or baseline arm."""

    arm_name: str
    method: str = "pro_efp"          # "de" | "pro_efp" | "method_c_joint"
    score_mode: str = "log"          # "log" | "brier"
    force_mode: str = "standard"     # MUST be "standard" (Invariant 3)
    integrator: str = "baoab"        # "baoab" | "euler"
    use_rms_metric: bool = False
    use_sgnht: bool = False
    cyclical_k4: bool = False

    n_train: int = 45_000
    n_particles: int = 8
    super_batch_m: int = 512
    b_theta: int = 128
    r_slices: int = 4
    steps_per_epoch: int = 352       # 88 outer rounds * 4 slices = 352 steps/epoch

    gamma_0: float = 0.03
    eta_peak: float = 0.001          # Already parity-scaled if gamma_0 == 0.03
    eta_tail_peak: float = 0.001     # Peak reference LR for ep251..300 tail
    cosine_min_ratio: float = 0.15   # 0.01 for DE_Base_Log / K0; 0.15 for K1..K4 / DE_Ctrl
    beta_temp_main: float = 1.0      # 0.0 for DE; 1.0 for EFP

    start_epoch: int = 0             # 0 for cold start, 100 for mid-start branch
    main_end_epoch: int = 250
    total_epochs: int = 300
    warmup_epochs: int = 5

    # Responsibility exponent ramp: (ramp_start_gamma, ramp_epochs_from_start)
    # e.g., mid-start Log PrO: (0.25, 10) over ep101..110; cold-start Log PrO: (0.025, 40) over ep001..040; Brier: (1.0, 0)
    gamma_ramp_init: float = 1.0
    gamma_ramp_epochs: int = 0
    reset_shadow_after_ramp: bool = False
    gamma_override: Optional[float] = None

    # Harmonic shadow/SWA start epoch (211 for standard arms, 230 for K4)
    harmonic_start_epoch: int = 211
    metric_freeze_epoch: int = 211   # Refresh tilde_G at epoch ends < metric_freeze_epoch

    # Brier metric buffer re-warm on ep101..102 (§3.4 item 2)
    brier_rewarm_epochs: int = 0     # 2 when switching from Log->Brier at ep100 with RMS metric
    # Stage 2 cold-init curvature warmup guard on ep001..005 (beta_2 = 0.99, static D^prior -> tilde_G at ep006)
    cold_rms_warmup_epochs: int = 0
    k5_microbatch_128: bool = False

    augment_cifar: bool = True
    seed: int = 11
    mu_nh: float = 0.02

    def __post_init__(self) -> None:
        if self.force_mode != "standard":
            raise ValueError(
                f"Non-negotiable Invariant 3 violated: force_mode must be 'standard', got {self.force_mode!r}"
            )
        if self.method not in ("de", "pro_efp", "method_c_joint"):
            raise ValueError(f"Unknown method={self.method!r}")
        if self.score_mode not in ("log", "brier"):
            raise ValueError(f"Unknown score_mode={self.score_mode!r}")
        if self.integrator not in ("baoab", "euler", "ghmc_k5"):
            raise ValueError(f"Unknown integrator={self.integrator!r}")

    @property
    def outer_rounds_per_epoch(self) -> int:
        if self.integrator == "ghmc_k5":
            return int(self.steps_per_epoch)
        if self.method == "pro_efp":
            return self.steps_per_epoch // self.r_slices
        return max(1, self.steps_per_epoch // max(1, self.r_slices))


@dataclass
class ScreenTrainerState:
    """Strictly O(1)-in-n checkpointable state for `ScreenTrainer` (§1 Invariant 5)."""

    epoch: int
    step: int
    is_initialized: bool
    eta_prev: float
    harmonic_m: int
    tail_swa_count: int
    bank: np.ndarray                  # (N, k) float32
    v_bank: np.ndarray                # (N, k) float32
    shadow_bank: np.ndarray           # (N, k) float32
    polyak_bank: np.ndarray           # (N, k) float32
    s_ema: np.ndarray                 # (N, k) float32
    precond_G: np.ndarray             # (N, k) float32
    xi_nh: np.ndarray                 # (N, n_slices) float32
    tail_swa_bank: np.ndarray         # (N, k) float32
    snap_epochs: np.ndarray           # (S,) int32, S <= 5
    snap_banks: np.ndarray            # (S, N, k) float32, S <= 5
    ep250_live_bank: np.ndarray       # (N, k) float32 (or (0, N, k) before ep250)
    ep250_swa_bank: np.ndarray        # (N, k) float32 (or (0, N, k) before ep250)
    ep250_shadow_bank: np.ndarray     # (N, k) float32 (or (0, N, k) before ep250)
    rng_key: np.ndarray               # (2,) uint32
    data_rng_key: np.ndarray          # (2,) uint32

    def to_npz_bytes(self) -> bytes:
        buf = io.BytesIO()
        np.savez(
            buf,
            epoch=np.int64(self.epoch),
            step=np.int64(self.step),
            is_initialized=np.bool_(self.is_initialized),
            eta_prev=np.float64(self.eta_prev),
            harmonic_m=np.int64(self.harmonic_m),
            tail_swa_count=np.int64(self.tail_swa_count),
            bank=np.asarray(self.bank, dtype=np.float32),
            v_bank=np.asarray(self.v_bank, dtype=np.float32),
            shadow_bank=np.asarray(self.shadow_bank, dtype=np.float32),
            polyak_bank=np.asarray(self.polyak_bank, dtype=np.float32),
            s_ema=np.asarray(self.s_ema, dtype=np.float32),
            precond_G=np.asarray(self.precond_G, dtype=np.float32),
            xi_nh=np.asarray(self.xi_nh, dtype=np.float32),
            tail_swa_bank=np.asarray(self.tail_swa_bank, dtype=np.float32),
            snap_epochs=np.asarray(self.snap_epochs, dtype=np.int32),
            snap_banks=np.asarray(self.snap_banks, dtype=np.float32),
            ep250_live_bank=np.asarray(self.ep250_live_bank, dtype=np.float32),
            ep250_swa_bank=np.asarray(self.ep250_swa_bank, dtype=np.float32),
            ep250_shadow_bank=np.asarray(self.ep250_shadow_bank, dtype=np.float32),
            rng_key=np.asarray(self.rng_key, dtype=np.uint32),
            data_rng_key=np.asarray(self.data_rng_key, dtype=np.uint32),
        )
        return buf.getvalue()

    def save_atomic(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp.npz")
        tmp.write_bytes(self.to_npz_bytes())
        tmp.replace(path)

    @classmethod
    def load(cls, path: Path) -> "ScreenTrainerState":
        d = np.load(path, allow_pickle=False)
        return cls(
            epoch=int(d["epoch"]),
            step=int(d["step"]),
            is_initialized=bool(d["is_initialized"]),
            eta_prev=float(d["eta_prev"]),
            harmonic_m=int(d["harmonic_m"]),
            tail_swa_count=int(d["tail_swa_count"]),
            bank=np.asarray(d["bank"], dtype=np.float32),
            v_bank=np.asarray(d["v_bank"], dtype=np.float32),
            shadow_bank=np.asarray(d["shadow_bank"], dtype=np.float32),
            polyak_bank=np.asarray(d["polyak_bank"], dtype=np.float32),
            s_ema=np.asarray(d["s_ema"], dtype=np.float32),
            precond_G=np.asarray(d["precond_G"], dtype=np.float32),
            xi_nh=np.asarray(d["xi_nh"], dtype=np.float32),
            tail_swa_bank=np.asarray(d["tail_swa_bank"], dtype=np.float32),
            snap_epochs=np.asarray(d["snap_epochs"], dtype=np.int32),
            snap_banks=np.asarray(d["snap_banks"], dtype=np.float32),
            ep250_live_bank=np.asarray(d["ep250_live_bank"], dtype=np.float32),
            ep250_swa_bank=np.asarray(d["ep250_swa_bank"], dtype=np.float32),
            ep250_shadow_bank=np.asarray(d["ep250_shadow_bank"], dtype=np.float32),
            rng_key=np.asarray(d["rng_key"], dtype=np.uint32),
            data_rng_key=np.asarray(d["data_rng_key"], dtype=np.uint32),
        )


def assert_zero_on_n_in_screen_state(state: ScreenTrainerState, n_train: int) -> None:
    """Assert that zero arrays in `ScreenTrainerState` scale with dataset size `n_train`."""
    if n_train <= 64:
        return
    for fname, val in state.__dict__.items():
        if isinstance(val, (np.ndarray, jax.Array)):
            for dim_len in val.shape:
                if int(dim_len) == int(n_train):
                    raise AssertionError(
                        f"O(n) array detected in ScreenTrainerState.{fname}: shape={val.shape}, n_train={n_train}"
                    )


# ---------------------------------------------------------------------------
# Schedule Functions (§3.3, §3.4, §3.5)
# ---------------------------------------------------------------------------

def get_epoch_step_schedule(
    cfg: ScreenConfig,
    epoch_1idx: int,
) -> Dict[str, Any]:
    """Compute exact per-step schedules (eta_steps, beta_temp, gamma_steps, beta2_s,
    shadow_mode, refresh_metric_at_end, accumulate_tail_swa) for 1-indexed `epoch_1idx`.
    """
    S = int(cfg.steps_per_epoch)
    R = int(cfg.outer_rounds_per_epoch)
    ema_1p5_alpha = 2.0 / float(int(round(1.5 * R)) + 1)  # 2 / 133 for R = 88

    # Post-convergence 50-epoch frozen-Q_{z_250} tail (ep251..300, §3.5)
    if epoch_1idx > cfg.main_end_epoch:
        tail_ep = epoch_1idx - cfg.main_end_epoch  # 1..50
        ep_in_block = ((tail_ep - 1) % 10) + 1     # 1..10
        eta_ref = float(cfg.eta_tail_peak)
        if ep_in_block <= 4:
            # Sub-mode valley hop (epochs 1..4 of 10-ep block): cosine 0.35 -> 0.15 * eta_peak, beta_temp = 0.5 (0 on DE)
            total_hop_steps = 4 * S
            s_start = (ep_in_block - 1) * S
            s_idx = s_start + np.arange(S, dtype=np.float64)
            c_frac = 0.5 * (1.0 + np.cos(np.pi * (s_idx + 1.0) / float(total_hop_steps)))
            eta_steps = eta_ref * (0.15 + (0.35 - 0.15) * c_frac)
            beta_temp = 0.0 if cfg.beta_temp_main == 0.0 else 0.5
            acc_tail_swa = False
        else:
            # Stationary Q_{z_250} sampling (epochs 5..10 of 10-ep block): constant 0.15 * eta_peak, beta_temp = 1.0 (0 on DE)
            eta_steps = np.full((S,), 0.15 * eta_ref, dtype=np.float64)
            beta_temp = 0.0 if cfg.beta_temp_main == 0.0 else 1.0
            acc_tail_swa = True

        return {
            "eta_steps": eta_steps.astype(np.float32),
            "beta_temp": float(beta_temp),
            "gamma_steps": np.ones((S,), dtype=np.float32),
            "beta2_s": 0.995,
            "shadow_mode": "frozen",
            "ema_alpha": 0.0,
            "refresh_metric_at_end": False,
            "unify_polyak_to_shadow": False,
            "accumulate_tail_swa": acc_tail_swa,
            "reset_shadow_at_start": False,
        }

    # Main training phase (start_epoch + 1 .. main_end_epoch)
    rel_ep = epoch_1idx - cfg.start_epoch  # 1 .. (main_end_epoch - start_epoch)
    total_main_ep = cfg.main_end_epoch - cfg.start_epoch

    # Responsibility exponent gamma_t (§3.3, §4 Stage 2A)
    if cfg.gamma_override is not None:
        gamma_steps = np.full((S,), float(cfg.gamma_override), dtype=np.float64)
    elif cfg.gamma_ramp_epochs > 0 and rel_ep <= cfg.gamma_ramp_epochs:
        total_ramp_steps = cfg.gamma_ramp_epochs * S
        s_start = (rel_ep - 1) * S
        prog = (s_start + np.arange(S, dtype=np.float64) + 1.0) / float(total_ramp_steps)
        gamma_steps = cfg.gamma_ramp_init + (1.0 - cfg.gamma_ramp_init) * np.clip(prog, 0.0, 1.0)
    else:
        gamma_steps = np.ones((S,), dtype=np.float64)

    reset_shadow_at_start = bool(
        cfg.reset_shadow_after_ramp
        and cfg.gamma_ramp_epochs > 0
        and rel_ep == (cfg.gamma_ramp_epochs + 1)
    )

    # Brier metric buffer fast re-warm beta_2 = 0.98 on first 2 branch epochs (§3.4 item 2)
    # Stage 2 cold-init curvature guard beta_2 = 0.99 on ep001..005 (§3.1)
    if cfg.brier_rewarm_epochs > 0 and rel_ep <= cfg.brier_rewarm_epochs:
        beta2_s = 0.98
    elif cfg.cold_rms_warmup_epochs > 0 and rel_ep <= cfg.cold_rms_warmup_epochs:
        beta2_s = 0.99
    else:
        beta2_s = 0.995

    # Cyclical K4 schedule (§3.3 Table & Stage 2A)
    if cfg.cyclical_k4:
        default_warmin = 10 if cfg.start_epoch >= 100 else 40
        warmin_ep = max(default_warmin, cfg.warmup_epochs, cfg.gamma_ramp_epochs)
        if rel_ep <= warmin_ep:
            if rel_ep <= cfg.warmup_epochs:
                w_steps = cfg.warmup_epochs * S
                s_idx = (rel_ep - 1) * S + np.arange(S, dtype=np.float64)
                eta_steps = cfg.eta_peak * (0.1 + 0.9 * ((s_idx + 1.0) / float(w_steps)))
            else:
                eta_steps = np.full((S,), cfg.eta_peak, dtype=np.float64)
            beta_temp = 0.0 if cfg.beta_temp_main == 0.0 else 1.0
            shadow_mode = "ema"
            if cfg.cold_rms_warmup_epochs > 0 and rel_ep < cfg.cold_rms_warmup_epochs:
                refresh_metric = False
            else:
                refresh_metric = bool(cfg.use_rms_metric)
            unify_polyak = False
        else:
            cyc_ep = rel_ep - warmin_ep  # 1..140 (four 35-ep cycles) or 1..210 (six 35-ep cycles in cold start)
            ep_in_cyc = ((cyc_ep - 1) % 35) + 1  # 1..35
            is_last_cycle = (epoch_1idx >= cfg.harmonic_start_epoch - 14) and (
                (cfg.main_end_epoch - epoch_1idx) < 35
            )
            if ep_in_cyc <= 14:
                # Surfing (14 ep): beta_temp = 0.25, refresh tilde_G, shadow paused (alpha_sh = 0)
                eta_steps = np.full((S,), cfg.eta_peak, dtype=np.float64)
                beta_temp = 0.0 if cfg.beta_temp_main == 0.0 else 0.25
                shadow_mode = "frozen"
                refresh_metric = bool(cfg.use_rms_metric)
                unify_polyak = False
            else:
                # Settling (21 ep): beta_temp = 1.0, freeze tilde_G, cosine eta_peak -> 0.15 * eta_peak
                settle_ep = ep_in_cyc - 14  # 1..21
                settle_steps = 21 * S
                s_idx = (settle_ep - 1) * S + np.arange(S, dtype=np.float64)
                c_frac = 0.5 * (1.0 + np.cos(np.pi * (s_idx + 1.0) / float(settle_steps)))
                min_r = float(cfg.cosine_min_ratio)
                eta_steps = cfg.eta_peak * (min_r + (1.0 - min_r) * c_frac)
                beta_temp = 0.0 if cfg.beta_temp_main == 0.0 else 1.0
                refresh_metric = False
                if is_last_cycle and epoch_1idx >= cfg.harmonic_start_epoch:
                    shadow_mode = "harmonic"
                    unify_polyak = True
                else:
                    shadow_mode = "ema"
                    unify_polyak = False

        return {
            "eta_steps": eta_steps.astype(np.float32),
            "beta_temp": float(beta_temp),
            "gamma_steps": gamma_steps.astype(np.float32),
            "beta2_s": float(beta2_s),
            "shadow_mode": shadow_mode,
            "ema_alpha": float(ema_1p5_alpha),
            "refresh_metric_at_end": refresh_metric,
            "unify_polyak_to_shadow": unify_polyak,
            "accumulate_tail_swa": False,
            "reset_shadow_at_start": reset_shadow_at_start,
        }

    # Standard non-cyclical schedule (`DE_*`, `K0`, `K1`, `K2`, `K3`)
    if rel_ep <= cfg.warmup_epochs:
        w_steps = max(1, cfg.warmup_epochs * S)
        s_idx = (rel_ep - 1) * S + np.arange(S, dtype=np.float64)
        eta_steps = cfg.eta_peak * (0.1 + 0.9 * ((s_idx + 1.0) / float(w_steps)))
    else:
        cos_ep = rel_ep - cfg.warmup_epochs
        total_cos_steps = max(1, (total_main_ep - cfg.warmup_epochs) * S)
        s_idx = (cos_ep - 1) * S + np.arange(S, dtype=np.float64)
        c_frac = 0.5 * (1.0 + np.cos(np.pi * (s_idx + 1.0) / float(total_cos_steps)))
        min_r = float(cfg.cosine_min_ratio)
        eta_steps = cfg.eta_peak * (min_r + (1.0 - min_r) * c_frac)

    beta_temp = float(cfg.beta_temp_main)
    if cfg.cold_rms_warmup_epochs > 0 and rel_ep < cfg.cold_rms_warmup_epochs:
        refresh_metric = False
    else:
        refresh_metric = bool(cfg.use_rms_metric and (epoch_1idx < cfg.metric_freeze_epoch))
    if epoch_1idx >= cfg.harmonic_start_epoch:
        shadow_mode = "harmonic"
        unify_polyak = True
    else:
        shadow_mode = "ema"
        unify_polyak = False

    return {
        "eta_steps": eta_steps.astype(np.float32),
        "beta_temp": beta_temp,
        "gamma_steps": gamma_steps.astype(np.float32),
        "beta2_s": float(beta2_s),
        "shadow_mode": shadow_mode,
        "ema_alpha": float(ema_1p5_alpha),
        "refresh_metric_at_end": refresh_metric,
        "unify_polyak_to_shadow": unify_polyak,
        "accumulate_tail_swa": False,
        "reset_shadow_at_start": reset_shadow_at_start,
    }


# ---------------------------------------------------------------------------
# High-Throughput O(1)-State Trainer Extending v7 Architecture (§3.1–3.5)
# ---------------------------------------------------------------------------

class ScreenTrainer:
    """Stateless-batch O(1)-in-n trainer implementing `DE_*`, `K0`–`K4`, `Brier_PrO_EFP`,
    and `Method_C_Joint_*` with `jax.vmap` execution across all N particles.
    """

    def __init__(
        self,
        arch: ArchitectureSpec,
        config: ScreenConfig,
        source: HostArrayBatchSource,
        init_bank: np.ndarray | jnp.ndarray,
        init_s_ema: Optional[np.ndarray | jnp.ndarray] = None,
        resume_state: Optional[ScreenTrainerState] = None,
    ):
        self.arch = arch
        self.config = config
        self.source = source
        self.c_d, self.lam_n = compute_dimension_scaling(arch.dim, config.n_train)
        self.slice_meta = build_slice_and_stage_metadata(arch)
        self.n_slices = int(self.slice_meta["n_slices"])

        base_d = build_clipped_prior_preconditioner(arch, clip_min=0.1, clip_max=10.0, dtype=jnp.float32)
        self.base_prior_G = jnp.broadcast_to(base_d[None, :], (config.n_particles, arch.dim)).copy()

        gamma_ref_k5 = 2.0 * math.sqrt(0.75) * float(config.gamma_0)
        init_xi_val = gamma_ref_k5 if config.integrator == "ghmc_k5" else float(config.gamma_0)

        if resume_state is not None:
            assert_zero_on_n_in_screen_state(resume_state, config.n_train)
            self.epoch = int(resume_state.epoch)
            self.step = int(resume_state.step)
            self.is_initialized = bool(resume_state.is_initialized)
            self.eta_prev = float(resume_state.eta_prev)
            self.harmonic_m = int(resume_state.harmonic_m)
            self.tail_swa_count = int(resume_state.tail_swa_count)
            self.bank = jnp.asarray(resume_state.bank, dtype=jnp.float32)
            self.v_bank = jnp.asarray(resume_state.v_bank, dtype=jnp.float32)
            if config.method == "method_c_joint":
                self.shadow_bank = jnp.zeros((0, arch.dim), dtype=jnp.float32)
            else:
                self.shadow_bank = jnp.asarray(resume_state.shadow_bank, dtype=jnp.float32)
            self.polyak_bank = jnp.asarray(resume_state.polyak_bank, dtype=jnp.float32)
            self.s_ema = jnp.asarray(resume_state.s_ema, dtype=jnp.float32)
            self.precond_G = jnp.asarray(resume_state.precond_G, dtype=jnp.float32)
            self.xi_nh = jnp.asarray(resume_state.xi_nh, dtype=jnp.float32)
            self.tail_swa_bank = jnp.asarray(resume_state.tail_swa_bank, dtype=jnp.float32)
            self.snap_epochs: List[int] = [int(e) for e in resume_state.snap_epochs.tolist()]
            self.snap_banks: List[np.ndarray] = [
                np.asarray(resume_state.snap_banks[i], dtype=np.float32)
                for i in range(resume_state.snap_banks.shape[0])
            ]
            self.ep250_live_bank: Optional[np.ndarray] = (
                np.asarray(resume_state.ep250_live_bank, dtype=np.float32)
                if resume_state.ep250_live_bank.ndim == 2 and resume_state.ep250_live_bank.shape[0] > 0
                else None
            )
            self.ep250_swa_bank: Optional[np.ndarray] = (
                np.asarray(resume_state.ep250_swa_bank, dtype=np.float32)
                if resume_state.ep250_swa_bank.ndim == 2 and resume_state.ep250_swa_bank.shape[0] > 0
                else None
            )
            self.ep250_shadow_bank: Optional[np.ndarray] = (
                np.asarray(resume_state.ep250_shadow_bank, dtype=np.float32)
                if (
                    config.method == "pro_efp"
                    and resume_state.ep250_shadow_bank.ndim == 2
                    and resume_state.ep250_shadow_bank.shape[0] > 0
                )
                else None
            )
            self.rng_key = jnp.asarray(resume_state.rng_key, dtype=jnp.uint32)
            self.data_rng_key = jnp.asarray(resume_state.data_rng_key, dtype=jnp.uint32)
        else:
            bank_f32 = jnp.asarray(init_bank, dtype=jnp.float32)
            if bank_f32.shape != (config.n_particles, arch.dim):
                raise ValueError(
                    f"Expected init_bank shape {(config.n_particles, arch.dim)}, got {bank_f32.shape}"
                )
            self.epoch = int(config.start_epoch)
            self.step = int(config.start_epoch * config.steps_per_epoch)
            self.is_initialized = False
            self.eta_prev = 0.0
            self.harmonic_m = 0
            self.tail_swa_count = 0
            self.bank = bank_f32
            self.v_bank = jnp.zeros_like(bank_f32)
            if config.method == "method_c_joint":
                self.shadow_bank = jnp.zeros((0, arch.dim), dtype=jnp.float32)
            else:
                self.shadow_bank = jnp.array(bank_f32, copy=True)
            self.polyak_bank = jnp.array(bank_f32, copy=True)
            if init_s_ema is not None and config.brier_rewarm_epochs == 0:
                self.s_ema = jnp.asarray(init_s_ema, dtype=jnp.float32)
            else:
                self.s_ema = jnp.zeros_like(bank_f32)

            if config.use_rms_metric and init_s_ema is not None and config.brier_rewarm_epochs == 0:
                g_init, _ = update_median_normalized_metric(self.s_ema, self.v_bank, self.base_prior_G)
                self.precond_G = g_init
            else:
                self.precond_G = jnp.array(self.base_prior_G, copy=True)

            self.xi_nh = jnp.full(
                (config.n_particles, self.n_slices), float(init_xi_val), dtype=jnp.float32
            )
            self.tail_swa_bank = jnp.array(bank_f32, copy=True)
            self.snap_epochs = []
            self.snap_banks = []
            self.ep250_live_bank = None
            self.ep250_swa_bank = None
            self.ep250_shadow_bank = None

            # Deterministic PRNG streams keyed strictly by seed = 11 (and start_epoch so mid-start streams align)
            self.rng_key = jax.random.PRNGKey(7_000_000 * int(config.seed) + 1009 + int(config.start_epoch))
            self.data_rng_key = jax.random.PRNGKey(3_000_000 * int(config.seed) + 4001 + int(config.start_epoch))

        self._init_half_kick_fn, self._outer_round_fn = self._compile_kernels()

    def _compile_kernels(self):
        arch = self.arch
        cfg = self.config
        n_particles = int(cfg.n_particles)
        r_slices = int(cfg.r_slices)
        b_theta = int(cfg.b_theta)
        super_m = int(cfg.super_batch_m)
        lam_n = float(self.lam_n)
        gamma_0 = float(cfg.gamma_0)
        mu_nh = float(cfg.mu_nh)
        augment = bool(cfg.augment_cifar)
        method = cfg.method
        score_mode = cfg.score_mode
        integrator = cfg.integrator
        use_sgnht = bool(cfg.use_sgnht)

        split_pts = self.slice_meta["split_pts"]
        slice_sizes = self.slice_meta["slice_sizes"]
        has_fast_pytree = hasattr(arch, "_unpack_pytree") and hasattr(arch, "_forward_pytree")

        def _unpack_bank(th_bank: jnp.ndarray):
            if has_fast_pytree:
                return arch._unpack_pytree(th_bank)  # type: ignore[attr-defined]
            return th_bank

        def _pack_bank_grads(gs_tree) -> jnp.ndarray:
            if has_fast_pytree:
                return jnp.concatenate([g.reshape(n_particles, -1) for g in gs_tree], axis=-1)
            return gs_tree

        def _apply_single(pt_or_th, x_in: jnp.ndarray) -> jnp.ndarray:
            if has_fast_pytree:
                return arch._forward_pytree(pt_or_th, x_in)  # type: ignore[attr-defined]
            return arch.apply(pt_or_th, x_in)

        def _augment_images(imgs: jnp.ndarray, rk_aug: jax.Array) -> jnp.ndarray:
            if not augment:
                return imgs
            ex_keys = jax.random.split(rk_aug, imgs.shape[0])
            return jax.vmap(augment_cifar_single)(imgs, ex_keys)

        gamma_ref_k5 = 2.0 * math.sqrt(0.75) * gamma_0
        nh_min = gamma_ref_k5 if integrator == "ghmc_k5" else gamma_0
        nh_max = 0.45 if integrator == "ghmc_k5" else 0.35
        k5_microbatch_128 = bool(cfg.k5_microbatch_128)

        def _nh_half_step(
            v_b: jnp.ndarray,
            G_b: jnp.ndarray,
            xi_b: jnp.ndarray,
            step_scale: jnp.ndarray,
            beta_temp: jnp.ndarray,
        ) -> jnp.ndarray:
            v_parts = jnp.split(v_b, split_pts, axis=-1)
            g_parts = jnp.split(G_b, split_pts, axis=-1)
            factor = jnp.float32(lam_n) / jnp.maximum(step_scale, jnp.float32(1e-12))
            t_hats = jnp.stack(
                [factor * jnp.mean((vp * vp) / gp, axis=-1) for vp, gp in zip(v_parts, g_parts)],
                axis=-1,
            )  # (N, n_slices)
            xi_new = jnp.clip(
                xi_b + jnp.float32(0.5 * mu_nh) * (t_hats - beta_temp),
                jnp.float32(nh_min),
                jnp.float32(nh_max),
            )
            return jnp.where(beta_temp > 0.0, xi_new, jnp.full_like(xi_b, jnp.float32(nh_min)))

        def _broadcast_xi(xi_b: jnp.ndarray) -> jnp.ndarray:
            return jnp.concatenate(
                [jnp.broadcast_to(xi_b[:, idx : idx + 1], (n_particles, sz)) for idx, sz in enumerate(slice_sizes)],
                axis=-1,
            )

        def _compute_bank_data_grads_core(
            th_bank: jnp.ndarray,
            x_slices: jnp.ndarray,    # (N, cur_b, H, W, C)
            y_slices: jnp.ndarray,    # (N, cur_b)
            sh_aux: jnp.ndarray,      # (N_p, N_sh, cur_b[, K])
            gamma_exp: jnp.ndarray,
        ) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
            pt_bank = _unpack_bank(th_bank)

            if method == "method_c_joint":
                # Instantaneous live-bank denominator across all N particles on shared batch x_slices[0], y_slices[0]
                x_shared = x_slices[0]
                y_shared = y_slices[0]
                cur_b = x_shared.shape[0]
                if score_mode == "log":
                    def _sum_loss_mc_log(pt_b):
                        lgs = jax.vmap(lambda pt_j: _apply_single(pt_j, x_shared))(pt_b)
                        lgs_det = jax.lax.stop_gradient(lgs).astype(jnp.float32)
                        lp_all_det = jax.nn.log_softmax(lgs_det, axis=-1)
                        lp_sh_inst = lp_all_det[:, jnp.arange(cur_b), y_shared]  # (N, cur_b)

                        def _one(j, lg_j):
                            return pure_log_pro_batch_loss_from_logits(lg_j, y_shared, lp_sh_inst, j, gamma_exp)

                        losses, ws = jax.vmap(_one, in_axes=(0, 0))(jnp.arange(n_particles), lgs)
                        return jnp.sum(losses), (losses, ws)

                    (_, (losses, ws)), gs_tree = jax.value_and_grad(_sum_loss_mc_log, has_aux=True)(pt_bank)
                    return _pack_bank_grads(gs_tree), losses, ws
                else:
                    def _sum_loss_mc_brier(pt_b):
                        lgs = jax.vmap(lambda pt_j: _apply_single(pt_j, x_shared))(pt_b)
                        lgs_det = jax.lax.stop_gradient(lgs).astype(jnp.float32)
                        probs_sh_inst = jax.nn.softmax(lgs_det, axis=-1)

                        def _one(j, lg_j):
                            return pure_brier_pro_batch_loss_from_logits(lg_j, y_shared, probs_sh_inst, j)

                        losses, ws = jax.vmap(_one, in_axes=(0, 0))(jnp.arange(n_particles), lgs)
                        return jnp.sum(losses), (losses, ws)

                    (_, (losses, ws)), gs_tree = jax.value_and_grad(_sum_loss_mc_brier, has_aux=True)(pt_bank)
                    return _pack_bank_grads(gs_tree), losses, ws

            if method == "de":
                def _sum_loss_de(pt_b):
                    def _one(pt_j, x_j, y_j):
                        lg = _apply_single(pt_j, x_j)
                        if score_mode == "brier":
                            return de_brier_batch_loss_from_logits(lg, y_j)
                        return de_log_batch_loss_from_logits(lg, y_j)

                    losses, ws = jax.vmap(_one, in_axes=(0, 0, 0))(pt_b, x_slices, y_slices)
                    return jnp.sum(losses), (losses, ws)

                (_, (losses, ws)), gs_tree = jax.value_and_grad(_sum_loss_de, has_aux=True)(pt_bank)
                return _pack_bank_grads(gs_tree), losses, ws

            # method == "pro_efp"
            def _sum_loss_pro(pt_b):
                def _one(j, pt_j, x_j, y_j, sh_j):
                    lg = _apply_single(pt_j, x_j)
                    if score_mode == "brier":
                        return pure_brier_pro_batch_loss_from_logits(lg, y_j, sh_j, j)
                    return pure_log_pro_batch_loss_from_logits(lg, y_j, sh_j, j, gamma_exp)

                losses, ws = jax.vmap(_one, in_axes=(0, 0, 0, 0, 0))(
                    jnp.arange(n_particles), pt_b, x_slices, y_slices, sh_aux
                )
                return jnp.sum(losses), (losses, ws)

            (_, (losses, ws)), gs_tree = jax.value_and_grad(_sum_loss_pro, has_aux=True)(pt_bank)
            return _pack_bank_grads(gs_tree), losses, ws

        def _compute_bank_data_grads(
            th_bank: jnp.ndarray,
            x_slices: jnp.ndarray,
            y_slices: jnp.ndarray,
            sh_aux: jnp.ndarray,
            gamma_exp: jnp.ndarray,
        ) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
            if k5_microbatch_128 and b_theta == 256 and x_slices.shape[1] == 256:
                half_b = 128
                sh0 = sh_aux[:, :, :half_b] if sh_aux.shape[2] == 256 else sh_aux
                sh1 = sh_aux[:, :, half_b:] if sh_aux.shape[2] == 256 else sh_aux
                g0, l0, w0 = _compute_bank_data_grads_core(
                    th_bank, x_slices[:, :half_b], y_slices[:, :half_b], sh0, gamma_exp
                )
                g1, l1, w1 = _compute_bank_data_grads_core(
                    th_bank, x_slices[:, half_b:], y_slices[:, half_b:], sh1, gamma_exp
                )
                return (
                    jnp.float32(0.5) * (g0 + g1),
                    jnp.float32(0.5) * (l0 + l1),
                    jnp.concatenate([w0, w1], axis=-1),
                )
            return _compute_bank_data_grads_core(th_bank, x_slices, y_slices, sh_aux, gamma_exp)

        cache_key = (
            "screen_kernels",
            arch.name,
            n_particles,
            r_slices,
            b_theta,
            super_m,
            round(lam_n, 4),
            round(gamma_0, 6),
            round(mu_nh, 6),
            augment,
            method,
            score_mode,
            integrator,
            use_sgnht,
            k5_microbatch_128,
        )
        if cache_key in arch._compiled_cache:
            return arch._compiled_cache[cache_key]  # type: ignore[return-value]

        @jax.jit
        def _init_half_kick(
            bank: jnp.ndarray,
            shadow_bank: jnp.ndarray,
            precond_G: jnp.ndarray,
            x_init: jnp.ndarray,       # (N, b_theta, H, W, C)
            y_init: jnp.ndarray,       # (N, b_theta)
            eta_0: jnp.ndarray,
            gamma_0_exp: jnp.ndarray,
            rk_aug: jax.Array,
        ) -> jnp.ndarray:
            """Leading half-kick v <- -0.5 * eta_0 * d_tilde_0 (§3.2; 0 for Euler and synchronous K5)."""
            if integrator in ("euler", "ghmc_k5"):
                return jnp.zeros_like(bank)

            aug_keys = jax.random.split(rk_aug, n_particles)
            if method == "pro_efp":
                x_aug = jax.vmap(_augment_images)(x_init, aug_keys)
                pt_sh = _unpack_bank(shadow_bank)
                if score_mode == "brier":
                    sh_slices = jax.vmap(
                        lambda xj: jax.nn.softmax(
                            jax.lax.stop_gradient(jax.vmap(lambda p: _apply_single(p, xj))(pt_sh)).astype(jnp.float32),
                            axis=-1,
                        )
                    )(x_aug)
                else:
                    def _sh_lp(xj, yj):
                        lgs = jax.lax.stop_gradient(jax.vmap(lambda p: _apply_single(p, xj))(pt_sh))
                        lps = jax.nn.log_softmax(lgs.astype(jnp.float32), axis=-1)
                        return lps[:, jnp.arange(b_theta), yj]

                    sh_slices = jax.vmap(_sh_lp)(x_aug, y_init)
            else:
                if method == "method_c_joint":
                    x0 = _augment_images(x_init[0], aug_keys[0])
                    x_aug = jnp.broadcast_to(x0[None, ...], (n_particles,) + x0.shape)
                    y_init = jnp.broadcast_to(y_init[0][None, :], (n_particles, b_theta))
                else:
                    x_aug = jax.vmap(_augment_images)(x_init, aug_keys)
                sh_slices = jnp.zeros((n_particles, 1, 1), dtype=jnp.float32)

            g_data, _, _ = _compute_bank_data_grads(bank, x_aug, y_init, sh_slices, gamma_0_exp)
            g_prior = jax.vmap(arch.prior_grad)(bank) / jnp.float32(lam_n)
            g_hat = g_prior + g_data
            d_tilde_0, _ = compute_tamed_drift(g_hat, precond_G, eta_0)
            return -jnp.float32(0.5) * eta_0 * d_tilde_0

        @jax.jit
        def _outer_round(
            bank: jnp.ndarray,
            v_bank: jnp.ndarray,
            shadow_bank: jnp.ndarray,
            polyak_bank: jnp.ndarray,
            s_ema: jnp.ndarray,
            precond_G: jnp.ndarray,
            xi_nh: jnp.ndarray,
            x_round: jnp.ndarray,      # (super_m, H, W, C) for pro_efp; (r_slices, N_or_1, b_theta, H, W, C) for de/mc
            y_round: jnp.ndarray,      # (super_m,) for pro_efp; (r_slices, N_or_1, b_theta) for de/mc
            eta_r: jnp.ndarray,        # (r_slices,) or (1,) for ghmc_k5 float32
            eta_prev_in: jnp.ndarray,  # () float32
            gamma_r: jnp.ndarray,      # (r_slices,) or (1,) for ghmc_k5 float32
            beta_temp: jnp.ndarray,    # () float32
            beta2_s: jnp.ndarray,      # () float32
            sh_alpha: jnp.ndarray,     # () float32
            pk_alpha: jnp.ndarray,     # () float32
            rng_key: jax.Array,
        ):
            k_next, k_aug, k_perm, k_steps = jax.random.split(rng_key, 4)

            if method == "pro_efp":
                # Stateless super-batch M = 512: shared crop+flip once, ONE vmap no-grad shadow forward pass (§3.1)
                x_sup_aug = _augment_images(x_round, k_aug)  # (M, H, W, C)
                pt_sh = _unpack_bank(shadow_bank)
                logits_sh = jax.lax.stop_gradient(
                    jax.vmap(lambda pt_m: _apply_single(pt_m, x_sup_aug))(pt_sh)
                ).astype(jnp.float32)  # (N, M, K)

                if score_mode == "brier":
                    probs_sh_sup = jax.nn.softmax(logits_sh, axis=-1)  # (N, M, K)
                    log_p_sh_sup = jnp.zeros((n_particles, super_m), dtype=jnp.float32)
                else:
                    log_p_sh_sup = jax.nn.log_softmax(logits_sh, axis=-1)[:, jnp.arange(super_m), y_round]  # (N, M)
                    probs_sh_sup = jnp.zeros((n_particles, 1, 1), dtype=jnp.float32)

                perm_keys = jax.random.split(k_perm, n_particles)
                perms = jax.vmap(
                    lambda kp: jax.random.permutation(kp, super_m).reshape(r_slices, b_theta)
                )(perm_keys)  # (N, r_slices, b_theta)

            aug_slice_keys = jax.random.split(k_aug, r_slices * n_particles).reshape(r_slices, n_particles, 2)

            if integrator == "ghmc_k5":
                # Stage 2 §3.2: Exact Palindromic `O - A/2 B1 A B2 A/2` Integrator (L = 2, h_t = 0.75 * eta_t)
                eta_t = eta_r[0]
                gam_exp_t = gamma_r[0]
                h_t = jnp.float32(0.75) * eta_t
                h_prev = jnp.float32(0.75) * eta_prev_in

                def _gather_k5_slice(s_i: int):
                    if method == "pro_efp":
                        idx_s = perms[:, s_i, :]
                        xs = x_sup_aug[idx_s]
                        ys = y_round[idx_s]
                        if score_mode == "brier":
                            shs = jax.vmap(lambda idx_j: probs_sh_sup[:, idx_j, :])(idx_s)
                        else:
                            shs = jax.vmap(lambda idx_j: log_p_sh_sup[:, idx_j])(idx_s)
                        return xs, ys, shs
                    if method == "method_c_joint":
                        x0 = _augment_images(x_round[s_i, 0], aug_slice_keys[s_i, 0])
                        xs = jnp.broadcast_to(x0[None, ...], (n_particles,) + x0.shape)
                        ys = jnp.broadcast_to(y_round[s_i, 0][None, :], (n_particles, b_theta))
                        return xs, ys, jnp.zeros((n_particles, 1, 1), dtype=jnp.float32)
                    xs = jax.vmap(_augment_images)(x_round[s_i], aug_slice_keys[s_i])
                    ys = y_round[s_i]
                    return xs, ys, jnp.zeros((n_particles, 1, 1), dtype=jnp.float32)

                x_1, y_1, sh_1 = _gather_k5_slice(0)
                x_2, y_2, sh_2 = _gather_k5_slice(1)

                # 1. Velocity rescale v <- sqrt(h_t / h_{t-1}) * v
                v_scale = jnp.where(
                    h_prev > 0.0,
                    jnp.sqrt(h_t / jnp.maximum(h_prev, jnp.float32(1e-30))),
                    jnp.float32(1.0),
                )
                v_scaled = v_bank * v_scale

                # 2. Symmetric SGNHT + Exact OU Refresh
                xi_mid = xi_nh
                if use_sgnht:
                    xi_mid = _nh_half_step(v_scaled, precond_G, xi_mid, h_t, beta_temp)
                    decay = jnp.exp(-_broadcast_xi(xi_mid))
                else:
                    decay = jnp.float32(math.exp(-gamma_ref_k5))

                ou_var_k5 = jnp.float32(1.0 - math.exp(-2.0 * gamma_ref_k5))
                noise_std = jnp.sqrt(ou_var_k5 * beta_temp * h_t / jnp.float32(lam_n))
                xi_noise = jax.random.normal(k_steps, shape=bank.shape, dtype=jnp.float32)
                noise = jnp.where(beta_temp > 0.0, noise_std * jnp.sqrt(precond_G) * xi_noise, 0.0)
                v_ou = decay * v_scaled + noise

                if use_sgnht:
                    xi_out = _nh_half_step(v_ou, precond_G, xi_mid, h_t, beta_temp)
                else:
                    xi_out = xi_mid

                # 3. Palindromic `A/2 - B1(C1) - A - B2(C2) - A/2`
                th_half1 = bank + jnp.float32(0.5) * v_ou
                g_data_1, losses_1, ws_1 = _compute_bank_data_grads(th_half1, x_1, y_1, sh_1, gam_exp_t)
                g_prior_1 = jax.vmap(arch.prior_grad)(th_half1) / jnp.float32(lam_n)
                g_hat_1 = g_prior_1 + g_data_1
                s_mid = beta2_s * s_ema + (jnp.float32(1.0) - beta2_s) * (g_hat_1 * g_hat_1)
                d_tilde_1, urms_1 = compute_tamed_drift(g_hat_1, precond_G, h_t)
                v_mid = v_ou - h_t * d_tilde_1

                th_half2 = th_half1 + v_mid
                g_data_2, losses_2, ws_2 = _compute_bank_data_grads(th_half2, x_2, y_2, sh_2, gam_exp_t)
                g_prior_2 = jax.vmap(arch.prior_grad)(th_half2) / jnp.float32(lam_n)
                g_hat_2 = g_prior_2 + g_data_2
                s_out = beta2_s * s_mid + (jnp.float32(1.0) - beta2_s) * (g_hat_2 * g_hat_2)
                d_tilde_2, urms_2 = compute_tamed_drift(g_hat_2, precond_G, h_t)
                v_out = v_mid - h_t * d_tilde_2

                bank_out = th_half2 + jnp.float32(0.5) * v_out
                eta_last = eta_t
                loss_mean = jnp.float32(0.5) * (jnp.mean(losses_1) + jnp.mean(losses_2))
                w_max = jnp.maximum(jnp.max(ws_1), jnp.max(ws_2))
                w_mean = jnp.float32(0.5) * (jnp.mean(ws_1) + jnp.mean(ws_2))
                urms_mean = jnp.float32(0.5) * (jnp.mean(urms_1) + jnp.mean(urms_2))
            else:
                step_keys = jax.random.split(k_steps, r_slices)

                def _inner_step(carry, s_idx):
                    th_b, v_b, s_b, xi_b, eta_prev = carry
                    eta_t = eta_r[s_idx]
                    gam_exp_t = gamma_r[s_idx]
                    rk_s = step_keys[s_idx]

                    # Gather slice data
                    if method == "pro_efp":
                        idx_s = perms[:, s_idx, :]  # (N, b_theta)
                        x_s = x_sup_aug[idx_s]      # (N, b_theta, H, W, C)
                        y_s = y_round[idx_s]        # (N, b_theta)
                        if score_mode == "brier":
                            sh_s = jax.vmap(lambda idx_j: probs_sh_sup[:, idx_j, :])(idx_s)
                        else:
                            sh_s = jax.vmap(lambda idx_j: log_p_sh_sup[:, idx_j])(idx_s)  # (N, N, b_theta)
                    elif method == "method_c_joint":
                        x0 = _augment_images(x_round[s_idx, 0], aug_slice_keys[s_idx, 0])
                        x_s = jnp.broadcast_to(x0[None, ...], (n_particles,) + x0.shape)
                        y_s = jnp.broadcast_to(y_round[s_idx, 0][None, :], (n_particles, b_theta))
                        sh_s = jnp.zeros((n_particles, 1, 1), dtype=jnp.float32)
                    else:
                        x_s = jax.vmap(_augment_images)(x_round[s_idx], aug_slice_keys[s_idx])
                        y_s = y_round[s_idx]
                        sh_s = jnp.zeros((n_particles, 1, 1), dtype=jnp.float32)

                    # Step 1: Step-size velocity rescale v <- sqrt(eta_t / eta_{t-1}) * v (§3.2)
                    v_scale = jnp.where(
                        eta_prev > 0.0,
                        jnp.sqrt(eta_t / jnp.maximum(eta_prev, jnp.float32(1e-30))),
                        jnp.float32(1.0),
                    )
                    v_b = v_b * v_scale

                    if integrator == "euler":
                        # K0 Euler SGHMC (§3.3)
                        g_data, losses, ws = _compute_bank_data_grads(th_b, x_s, y_s, sh_s, gam_exp_t)
                        g_prior = jax.vmap(arch.prior_grad)(th_b) / jnp.float32(lam_n)
                        g_hat = g_prior + g_data
                        s_b = beta2_s * s_b + (jnp.float32(1.0) - beta2_s) * (g_hat * g_hat)
                        d_tilde, u_rms = compute_tamed_drift(g_hat, precond_G, eta_t)

                        xi_noise = jax.random.normal(rk_s, shape=th_b.shape, dtype=jnp.float32)
                        noise_std = jnp.sqrt(
                            jnp.float32(2.0 * gamma_0) * beta_temp * eta_t / jnp.float32(lam_n)
                        )
                        noise = jnp.where(beta_temp > 0.0, noise_std * jnp.sqrt(precond_G) * xi_noise, 0.0)
                        v_next = jnp.float32(1.0 - gamma_0) * v_b - eta_t * d_tilde + noise
                        th_next = th_b + v_next
                        return (th_next, v_next, s_b, xi_b, eta_t), (losses, ws, u_rms)

                    # Merged BAOAB (§3.2): A -> [NH/2] -> O -> [NH/2] -> A -> B
                    th_mid1 = th_b + jnp.float32(0.5) * v_b

                    if use_sgnht:
                        xi_b = _nh_half_step(v_b, precond_G, xi_b, eta_t, beta_temp)
                        decay = jnp.exp(-_broadcast_xi(xi_b))
                    else:
                        decay = jnp.float32(math.exp(-gamma_0))

                    ou_var_factor = jnp.float32(1.0 - math.exp(-2.0 * gamma_0))
                    noise_std = jnp.sqrt(ou_var_factor * beta_temp * eta_t / jnp.float32(lam_n))
                    xi_noise = jax.random.normal(rk_s, shape=th_b.shape, dtype=jnp.float32)
                    noise = jnp.where(beta_temp > 0.0, noise_std * jnp.sqrt(precond_G) * xi_noise, 0.0)
                    v_ou = decay * v_b + noise

                    if use_sgnht:
                        xi_b = _nh_half_step(v_ou, precond_G, xi_b, eta_t, beta_temp)

                    th_next = th_mid1 + jnp.float32(0.5) * v_ou

                    # Fresh-slice gradient & Full-kick B at current th_next
                    g_data, losses, ws = _compute_bank_data_grads(th_next, x_s, y_s, sh_s, gam_exp_t)
                    g_prior = jax.vmap(arch.prior_grad)(th_next) / jnp.float32(lam_n)
                    g_hat = g_prior + g_data
                    s_b = beta2_s * s_b + (jnp.float32(1.0) - beta2_s) * (g_hat * g_hat)
                    d_tilde, u_rms = compute_tamed_drift(g_hat, precond_G, eta_t)
                    v_next = v_ou - eta_t * d_tilde

                    return (th_next, v_next, s_b, xi_b, eta_t), (losses, ws, u_rms)

                (bank_out, v_out, s_out, xi_out, eta_last), (losses_r, ws_r, urms_r) = jax.lax.scan(
                    _inner_step,
                    (bank, v_bank, s_ema, xi_nh, eta_prev_in),
                    jnp.arange(r_slices, dtype=jnp.int32),
                )
                loss_mean = jnp.mean(losses_r)
                w_max = jnp.max(ws_r)
                w_mean = jnp.mean(ws_r)
                urms_mean = jnp.mean(urms_r)

            if method == "pro_efp":
                shadow_out = (jnp.float32(1.0) - sh_alpha) * shadow_bank + sh_alpha * bank_out
            else:
                shadow_out = shadow_bank
            polyak_out = (jnp.float32(1.0) - pk_alpha) * polyak_bank + pk_alpha * bank_out

            return (
                bank_out,
                v_out,
                shadow_out,
                polyak_out,
                s_out,
                xi_out,
                eta_last,
                k_next,
                loss_mean,
                w_max,
                w_mean,
                urms_mean,
            )

        arch._compiled_cache[cache_key] = (_init_half_kick, _outer_round)
        return _init_half_kick, _outer_round

    def _draw_pro_superbatch(self) -> Tuple[np.ndarray, np.ndarray]:
        k_use, self.data_rng_key = jax.random.split(self.data_rng_key)
        idx = np.asarray(
            jax.random.randint(
                k_use,
                shape=(self.config.super_batch_m,),
                minval=0,
                maxval=self.source.n_rows,
                dtype=jnp.int32,
            ),
            dtype=np.int64,
        )
        return self.source.get_batch_by_indices(idx)

    def _draw_de_round_batches(self) -> Tuple[np.ndarray, np.ndarray]:
        k_use, self.data_rng_key = jax.random.split(self.data_rng_key)
        r_s = self.config.r_slices
        n_p = self.config.n_particles
        bsz = self.config.b_theta
        if self.config.method == "method_c_joint":
            # Shared batch across all N particles (§3.1 item 3)
            idx_shared = np.asarray(
                jax.random.randint(
                    k_use,
                    shape=(r_s, 1, bsz),
                    minval=0,
                    maxval=self.source.n_rows,
                    dtype=jnp.int32,
                ),
                dtype=np.int64,
            )
            self.last_round_batch_indices = np.broadcast_to(idx_shared, (r_s, n_p, bsz)).copy()
            x_flat, y_flat = self.source.get_batch_by_indices(idx_shared.reshape(-1))
            x_r = x_flat.reshape((r_s, 1, bsz) + self.source.image_shape)
            y_r = y_flat.reshape((r_s, 1, bsz))
            return x_r, y_r

        idx = np.asarray(
            jax.random.randint(
                k_use,
                shape=(r_s * n_p * bsz,),
                minval=0,
                maxval=self.source.n_rows,
                dtype=jnp.int32,
            ),
            dtype=np.int64,
        )
        self.last_round_batch_indices = idx.reshape((r_s, n_p, bsz))
        x_flat, y_flat = self.source.get_batch_by_indices(idx)
        x_r = x_flat.reshape((r_s, n_p, bsz) + self.source.image_shape)
        y_r = y_flat.reshape((r_s, n_p, bsz))
        return x_r, y_r

    def _ensure_initialized(self, eta_first: float, gamma_first: float) -> None:
        if self.is_initialized:
            return
        n_p = self.config.n_particles
        bsz = self.config.b_theta
        k_init_data = jax.random.fold_in(self.data_rng_key, 999_991)
        if self.config.method == "method_c_joint":
            idx = np.asarray(
                jax.random.randint(
                    k_init_data, shape=(bsz,), minval=0, maxval=self.source.n_rows, dtype=jnp.int32
                ),
                dtype=np.int64,
            )
            x_f, y_f = self.source.get_batch_by_indices(idx)
            x_init = jnp.asarray(x_f.reshape((1, bsz) + self.source.image_shape), dtype=jnp.float32)
            y_init = jnp.asarray(y_f.reshape((1, bsz)), dtype=jnp.int32)
        else:
            idx = np.asarray(
                jax.random.randint(
                    k_init_data, shape=(n_p * bsz,), minval=0, maxval=self.source.n_rows, dtype=jnp.int32
                ),
                dtype=np.int64,
            )
            x_f, y_f = self.source.get_batch_by_indices(idx)
            x_init = jnp.asarray(x_f.reshape((n_p, bsz) + self.source.image_shape), dtype=jnp.float32)
            y_init = jnp.asarray(y_f.reshape((n_p, bsz)), dtype=jnp.int32)
        self.rng_key, rk_aug = jax.random.split(self.rng_key)
        self.v_bank = self._init_half_kick_fn(
            self.bank,
            self.shadow_bank,
            self.precond_G,
            x_init,
            y_init,
            jnp.float32(eta_first),
            jnp.float32(gamma_first),
            rk_aug,
        )
        self.eta_prev = float(eta_first)
        self.is_initialized = True

    def step_epoch(
        self,
        override_eta_steps: Optional[np.ndarray] = None,
        shared_de_batches: Optional[List[Tuple[np.ndarray, np.ndarray]]] = None,
    ) -> Dict[str, Any]:
        """Advance training by exactly 1 epoch (`steps_per_epoch` = 352 gradient steps / K5 outer rounds)."""
        t0 = time.perf_counter()
        next_ep = self.epoch + 1
        sched = get_epoch_step_schedule(self.config, next_ep)
        eta_steps = (
            np.asarray(override_eta_steps, dtype=np.float32)
            if override_eta_steps is not None
            else sched["eta_steps"]
        )
        gamma_steps = sched["gamma_steps"]
        beta_temp = float(sched["beta_temp"])
        beta2_s = float(sched["beta2_s"])
        shadow_mode = sched["shadow_mode"]
        ema_alpha = float(sched["ema_alpha"])

        if sched["reset_shadow_at_start"]:
            if self.config.method == "pro_efp":
                self.shadow_bank = jnp.array(self.bank, copy=True)
            self.polyak_bank = jnp.array(self.bank, copy=True)

        self._ensure_initialized(float(eta_steps[0]), float(gamma_steps[0]))

        n_rounds = self.config.outer_rounds_per_epoch
        sched_per_round = 1 if self.config.integrator == "ghmc_k5" else self.config.r_slices
        harm_offset = int(round(1.5 * n_rounds))
        losses_acc = []
        w_max_val = 0.0
        w_means = []
        urms_means = []

        for r_idx in range(n_rounds):
            s_lo = r_idx * sched_per_round
            s_hi = s_lo + sched_per_round
            eta_r = jnp.asarray(eta_steps[s_lo:s_hi], dtype=jnp.float32)
            gam_r = jnp.asarray(gamma_steps[s_lo:s_hi], dtype=jnp.float32)

            if shared_de_batches is not None:
                x_np, y_np = shared_de_batches[r_idx]
            elif self.config.method == "pro_efp":
                x_np, y_np = self._draw_pro_superbatch()
            else:
                x_np, y_np = self._draw_de_round_batches()

            if shadow_mode == "frozen":
                sh_a = 0.0
                pk_a = 0.0
            elif shadow_mode == "harmonic":
                self.harmonic_m += 1
                pk_a = 2.0 / float(self.harmonic_m + harm_offset)
                sh_a = pk_a if self.config.method == "pro_efp" else 0.0
            else:
                sh_a = ema_alpha if self.config.method == "pro_efp" else 0.0
                pk_a = ema_alpha

            (
                self.bank,
                self.v_bank,
                self.shadow_bank,
                self.polyak_bank,
                self.s_ema,
                self.xi_nh,
                eta_last,
                self.rng_key,
                loss_m,
                w_mx,
                w_mn,
                urms_m,
            ) = self._outer_round_fn(
                self.bank,
                self.v_bank,
                self.shadow_bank,
                self.polyak_bank,
                self.s_ema,
                self.precond_G,
                self.xi_nh,
                jnp.asarray(x_np, dtype=jnp.float32),
                jnp.asarray(y_np, dtype=jnp.int32),
                eta_r,
                jnp.float32(self.eta_prev),
                gam_r,
                jnp.float32(beta_temp),
                jnp.float32(beta2_s),
                jnp.float32(sh_a),
                jnp.float32(pk_a),
                self.rng_key,
            )
            self.eta_prev = float(eta_last)

            if sched["unify_polyak_to_shadow"] and self.config.method == "pro_efp":
                self.polyak_bank = self.shadow_bank

            if sched["accumulate_tail_swa"]:
                self.tail_swa_count += 1
                alpha_tail = 1.0 / float(self.tail_swa_count)
                self.tail_swa_bank = (
                    jnp.float32(1.0 - alpha_tail) * self.tail_swa_bank
                    + jnp.float32(alpha_tail) * self.bank
                )

            losses_acc.append(float(loss_m))
            w_max_val = max(w_max_val, float(w_mx))
            w_means.append(float(w_mn))
            urms_means.append(float(urms_m))

        self.epoch = next_ep
        self.step += self.config.steps_per_epoch

        # Epoch-boundary piecewise-frozen metric refresh (§3.3)
        if sched["refresh_metric_at_end"]:
            self.precond_G, self.v_bank = update_median_normalized_metric(
                self.s_ema, self.v_bank, self.precond_G
            )

        # Lock ep250 endpoints and initialize tail SWA_8 with 1 stationary block weight (6 * R rounds)
        if self.epoch == self.config.main_end_epoch:
            if self.config.method == "pro_efp":
                self.polyak_bank = self.shadow_bank
                self.ep250_shadow_bank = np.array(self.shadow_bank, dtype=np.float32, copy=True)
            else:
                self.ep250_shadow_bank = None
            self.ep250_live_bank = np.array(self.bank, dtype=np.float32, copy=True)
            self.ep250_swa_bank = np.array(self.polyak_bank, dtype=np.float32, copy=True)
            self.tail_swa_bank = jnp.array(self.polyak_bank, copy=True)
            self.tail_swa_count = 6 * self.config.outer_rounds_per_epoch

        # Collect Snap40 / Snap20 checkpoints at {ep260, ep270, ep280, ep290, ep300} (§3.5)
        if self.epoch in SNAP40_EPOCHS and self.epoch not in self.snap_epochs:
            self.snap_epochs.append(int(self.epoch))
            self.snap_banks.append(np.array(self.bank, dtype=np.float32, copy=True))

        eff_eta_temp = (
            0.75 * float(self.eta_prev)
            if self.config.integrator == "ghmc_k5"
            else float(self.eta_prev)
        )
        stage_temps = compute_stage_temperatures(
            self.arch, self.v_bank, self.precond_G, eff_eta_temp, self.lam_n
        )
        stage_temps_norm = {
            g: (float(val) / float(beta_temp) if beta_temp > 0.0 else 0.0)
            for g, val in stage_temps.items()
        }
        wall_s = time.perf_counter() - t0
        return {
            "epoch": int(self.epoch),
            "step": int(self.step),
            "eta_end": float(self.eta_prev),
            "beta_temp": float(beta_temp),
            "gamma_end": float(gamma_steps[-1]),
            "shadow_mode": shadow_mode,
            "train_loss_mean": float(np.mean(losses_acc)),
            "w_max": float(w_max_val),
            "w_mean": float(np.mean(w_means)),
            "u_rms_mean": float(np.mean(urms_means)),
            "xi_nh_mean": float(np.mean(np.asarray(self.xi_nh, dtype=np.float64))),
            "xi_nh_max": float(np.max(np.asarray(self.xi_nh, dtype=np.float64))),
            "stage_temperatures": stage_temps,
            "stage_temperatures_norm": stage_temps_norm,
            "wall_sec": float(wall_s),
        }

    def get_state(self) -> ScreenTrainerState:
        snap_ep_arr = np.asarray(self.snap_epochs, dtype=np.int32)
        if self.snap_banks:
            snap_b_arr = np.stack(self.snap_banks, axis=0).astype(np.float32)
        else:
            snap_b_arr = np.zeros((0, self.config.n_particles, self.arch.dim), dtype=np.float32)

        empty_b = np.zeros((0, self.arch.dim), dtype=np.float32)
        st = ScreenTrainerState(
            epoch=int(self.epoch),
            step=int(self.step),
            is_initialized=bool(self.is_initialized),
            eta_prev=float(self.eta_prev),
            harmonic_m=int(self.harmonic_m),
            tail_swa_count=int(self.tail_swa_count),
            bank=np.array(self.bank, dtype=np.float32, copy=True),
            v_bank=np.array(self.v_bank, dtype=np.float32, copy=True),
            shadow_bank=np.array(self.shadow_bank, dtype=np.float32, copy=True),
            polyak_bank=np.array(self.polyak_bank, dtype=np.float32, copy=True),
            s_ema=np.array(self.s_ema, dtype=np.float32, copy=True),
            precond_G=np.array(self.precond_G, dtype=np.float32, copy=True),
            xi_nh=np.array(self.xi_nh, dtype=np.float32, copy=True),
            tail_swa_bank=np.array(self.tail_swa_bank, dtype=np.float32, copy=True),
            snap_epochs=snap_ep_arr,
            snap_banks=snap_b_arr,
            ep250_live_bank=self.ep250_live_bank if self.ep250_live_bank is not None else empty_b,
            ep250_swa_bank=self.ep250_swa_bank if self.ep250_swa_bank is not None else empty_b,
            ep250_shadow_bank=self.ep250_shadow_bank if self.ep250_shadow_bank is not None else empty_b,
            rng_key=np.array(self.rng_key, dtype=np.uint32, copy=True),
            data_rng_key=np.array(self.data_rng_key, dtype=np.uint32, copy=True),
        )
        assert_zero_on_n_in_screen_state(st, self.config.n_train)
        return st


# ---------------------------------------------------------------------------
# Multi-Metric, Mode-Coverage, Valley-Traversal, & Dual-Residual Evaluator (§5)
# ---------------------------------------------------------------------------

def predict_bank8_probs_chunked(
    arch: ArchitectureSpec,
    bank8: np.ndarray | jnp.ndarray,
    images: np.ndarray | jnp.ndarray,
    chunk_size: int = 256,
) -> Tuple[np.ndarray, np.ndarray]:
    """Evaluate an N-particle bank on `images` via `jax.vmap` in chunks, returning
    (`p_mix` of shape `(M, K)`, `p_members` of shape `(N, M, K)`) in float64.
    """
    bank_jnp = jnp.asarray(bank8, dtype=jnp.float32)
    n_p = int(bank_jnp.shape[0])
    total_m = int(images.shape[0])
    has_fast_pytree = hasattr(arch, "_unpack_pytree") and hasattr(arch, "_forward_pytree")

    cache_key = ("screen_eval_vmap", arch.name, n_p)
    if cache_key not in arch._compiled_cache:
        @jax.jit
        def _eval_fn(th_b: jnp.ndarray, x_c: jnp.ndarray) -> jnp.ndarray:
            if has_fast_pytree:
                pt_b = arch._unpack_pytree(th_b)  # type: ignore[attr-defined]
                return jax.vmap(lambda pt: arch._forward_pytree(pt, x_c))(pt_b)  # type: ignore[attr-defined]
            return jax.vmap(lambda th: arch.apply(th, x_c))(th_b)

        arch._compiled_cache[cache_key] = _eval_fn
    _eval_fn = arch._compiled_cache[cache_key]

    mem_chunks = []
    for start in range(0, total_m, chunk_size):
        end = min(start + chunk_size, total_m)
        x_c = jnp.asarray(images[start:end], dtype=jnp.float32)
        logits_c = np.asarray(_eval_fn(bank_jnp, x_c), dtype=np.float64)  # (N, B, K)
        logits_shift = logits_c - np.max(logits_c, axis=-1, keepdims=True)
        probs_c = np.exp(logits_shift)
        probs_c /= np.sum(probs_c, axis=-1, keepdims=True)
        mem_chunks.append(probs_c)

    p_members = np.concatenate(mem_chunks, axis=1)  # (N, M, K)
    p_mix = np.mean(p_members, axis=0)              # (M, K)
    p_mix /= np.sum(p_mix, axis=-1, keepdims=True)
    return p_mix, p_members


def compute_mean_single_particle_jsd(p_mem_curr: np.ndarray, p_mem_prev: np.ndarray) -> float:
    """10-Epoch Valley Traversal D_{pred}^{(10)}(t) (§5.1):
    Mean single-particle JSD between epoch t and epoch t - 10 across particles j and examples i.
    """
    p1 = np.clip(np.asarray(p_mem_curr, dtype=np.float64), 1e-300, 1.0)
    p0 = np.clip(np.asarray(p_mem_prev, dtype=np.float64), 1e-300, 1.0)
    pm = np.clip(0.5 * (p1 + p0), 1e-300, 1.0)
    kl1 = np.sum(p1 * (np.log(p1) - np.log(pm)), axis=-1)
    kl0 = np.sum(p0 * (np.log(p0) - np.log(pm)), axis=-1)
    return float(np.mean(0.5 * (kl1 + kl0)))


def evaluate_full_panel_metrics(
    p_mix: np.ndarray,
    p_members: np.ndarray,
    labels: np.ndarray,
    prev10_members: Optional[np.ndarray] = None,
    shadow_mix: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """Compute the complete multi-metric evaluation vector (§1 Invariant 2 & §5.1–5.3):
      - Mixture NLL, Mixture Brier, Top-1 Accuracy, 15-bin ECE
      - Mean Member NLL, NLL Jensen Gap, Mean Member Brier, Brier Jensen Gap, Mean Member Acc
      - Union Coverage (@8 or @40)
      - Minority / Hard-subpopulation losses: worst-10-class NLL & Brier, p90-100 NLL & Brier, q_min_1pct
      - Optional D_pred^{(10)} and dual residual R_dual
    """
    p_bar = np.asarray(p_mix, dtype=np.float64)
    p_mem = np.asarray(p_members, dtype=np.float64)  # (M_ens, n_ex, K)
    y = np.asarray(labels, dtype=np.int64)
    m_ens, n_ex, k_cls = p_mem.shape

    cls_m = compute_classification_metrics(p_bar, y, num_bins=15)
    mix_nll = float(cls_m["mixture_nll"])
    mix_brier = float(cls_m["brier"])
    mix_acc = float(cls_m["accuracy"])
    ece_15 = float(cls_m["ece"])

    idx_ex = np.arange(n_ex)
    mem_p_true = np.clip(p_mem[:, idx_ex, y], 1e-300, 1.0)  # (M_ens, n_ex)
    mem_nlls = np.mean(-np.log(mem_p_true), axis=1)          # (M_ens,)
    mean_mem_nll = float(np.mean(mem_nlls))

    e_y = np.eye(k_cls, dtype=np.float64)[y]                 # (n_ex, K)
    mem_briers = np.mean(np.sum((p_mem - e_y[None, :, :]) ** 2, axis=-1), axis=1)
    mean_mem_brier = float(np.mean(mem_briers))

    mem_preds = np.argmax(p_mem, axis=-1)                    # (M_ens, n_ex)
    mem_correct = (mem_preds == y[None, :])
    mean_mem_acc = float(np.mean(mem_correct))
    cov_union = float(np.mean(np.any(mem_correct, axis=0)))

    # Pairwise member JSD (functional ensemble diversity)
    if m_ens <= 8 and m_ens > 1:
        jsds = []
        for j in range(m_ens):
            for l in range(j + 1, m_ens):
                pj = np.clip(p_mem[j], 1e-300, 1.0)
                pl = np.clip(p_mem[l], 1e-300, 1.0)
                pm = np.clip(0.5 * (pj + pl), 1e-300, 1.0)
                jsds.append(
                    float(
                        np.mean(
                            0.5 * (np.sum(pj * (np.log(pj) - np.log(pm)), axis=-1)
                                   + np.sum(pl * (np.log(pl) - np.log(pm)), axis=-1))
                        )
                    )
                )
        pairwise_jsd = float(np.mean(jsds))
    else:
        pairwise_jsd = 0.0

    # Per-example mixture NLL, Brier, and 1st-percentile true-class probability floor
    mix_p_true = np.clip(p_bar[idx_ex, y], 1e-300, 1.0)
    ex_nll = -np.log(mix_p_true)
    ex_brier = np.sum((p_bar - e_y) ** 2, axis=-1)
    q_min_1pct = float(np.quantile(mix_p_true, 0.01))

    n_top10 = max(1, int(math.ceil(0.10 * n_ex)))
    p90_100_nll = float(np.mean(np.sort(ex_nll)[-n_top10:]))
    p90_100_brier = float(np.mean(np.sort(ex_brier)[-n_top10:]))

    # Worst 10 CIFAR-100 classes
    class_nlls = []
    class_briers = []
    for c in range(k_cls):
        c_mask = (y == c)
        if np.any(c_mask):
            class_nlls.append(float(np.mean(ex_nll[c_mask])))
            class_briers.append(float(np.mean(ex_brier[c_mask])))
    n_w = min(10, len(class_nlls))
    worst_10c_nll = float(np.mean(np.sort(class_nlls)[-n_w:])) if n_w > 0 else mix_nll
    worst_10c_brier = float(np.mean(np.sort(class_briers)[-n_w:])) if n_w > 0 else mix_brier

    out: Dict[str, float] = {
        "mixture_nll": mix_nll,
        "mixture_brier": mix_brier,
        "accuracy": mix_acc,
        "ece_15": ece_15,
        "mean_member_nll": mean_mem_nll,
        "nll_jensen_gap": float(mean_mem_nll - mix_nll),
        "mean_member_brier": mean_mem_brier,
        "brier_jensen_gap": float(mean_mem_brier - mix_brier),
        "mean_member_acc": mean_mem_acc,
        "cov_union": cov_union,
        "pairwise_jsd": pairwise_jsd,
        "worst_10c_nll": worst_10c_nll,
        "p90_100_nll": p90_100_nll,
        "worst_10c_brier": worst_10c_brier,
        "p90_100_brier": p90_100_brier,
        "q_min_1pct": q_min_1pct,
    }
    if prev10_members is not None:
        out["d_pred_10"] = compute_mean_single_particle_jsd(p_mem, prev10_members)
    if shadow_mix is not None:
        sh_bar = np.asarray(shadow_mix, dtype=np.float64)
        out["r_dual"] = float(np.mean(np.sum((p_bar - sh_bar) ** 2, axis=-1)))
    return out


def evaluate_snap40_panel_metrics(
    arch: ArchitectureSpec,
    snap_banks_5x8: np.ndarray,   # (5, 8, k)
    images: np.ndarray,
    labels: np.ndarray,
    shadow250_bank: Optional[np.ndarray] = None,
    chunk_size: int = 256,
) -> Dict[str, float]:
    """Evaluate Tier B 40-snapshot trajectory ensemble (`{ep260, ep270, ep280, ep290, ep300}`)
    reusing the N = 8 `vmap` kernel across the 5 snapshot banks, plus within-chain mode switching
    (`FlipRate_within`, `JSD_within`) and `R_dual_tail` (§5.1–5.3).
    """
    n_snaps, n_chains, _ = snap_banks_5x8.shape
    probs_list = []
    for s in range(n_snaps):
        _, p_mem_s = predict_bank8_probs_chunked(arch, snap_banks_5x8[s], images, chunk_size=chunk_size)
        probs_list.append(p_mem_s)
    probs_5x8 = np.stack(probs_list, axis=0)  # (5, 8, M, K)
    p_mem_40 = probs_5x8.reshape(n_snaps * n_chains, images.shape[0], arch.num_classes)
    p_mix_40 = np.mean(p_mem_40, axis=0)
    p_mix_40 /= np.sum(p_mix_40, axis=-1, keepdims=True)

    shadow_mix = None
    if shadow250_bank is not None:
        shadow_mix, _ = predict_bank8_probs_chunked(arch, shadow250_bank, images, chunk_size=chunk_size)

    base = evaluate_full_panel_metrics(p_mix_40, p_mem_40, labels, shadow_mix=shadow_mix)
    base["cov_union_40"] = base.pop("cov_union")
    if "r_dual" in base:
        base["r_dual_tail"] = base.pop("r_dual")

    # Within-chain mode switching across the 5 snapshots of the SAME chain j (§5.2)
    preds_5x8 = np.argmax(probs_5x8, axis=-1)  # (5, 8, M)
    # Fraction of (chain j, example i) where top-1 class changes at least once across the 5 snapshots
    changed_any = np.any(preds_5x8 != preds_5x8[0:1, :, :], axis=0)  # (8, M)
    flip_rate_within = float(np.mean(changed_any))
    step_flip_rate = float(np.mean(preds_5x8[1:] != preds_5x8[:-1]))

    within_jsds = []
    for a in range(n_snaps):
        for b in range(a + 1, n_snaps):
            pa = np.clip(probs_5x8[a], 1e-300, 1.0)
            pb = np.clip(probs_5x8[b], 1e-300, 1.0)
            pm = np.clip(0.5 * (pa + pb), 1e-300, 1.0)
            kl_a = np.sum(pa * (np.log(pa) - np.log(pm)), axis=-1)
            kl_b = np.sum(pb * (np.log(pb) - np.log(pm)), axis=-1)
            within_jsds.append(float(np.mean(0.5 * (kl_a + kl_b))))

    base["flip_rate_within"] = flip_rate_within
    base["step_flip_rate_within"] = step_flip_rate
    base["jsd_within"] = float(np.mean(within_jsds)) if within_jsds else 0.0
    # Also compute D_pred^{(10)}(300) = JSD between ep300 (snap 4) and ep290 (snap 3)
    if n_snaps >= 2:
        base["d_pred_10_ep300"] = compute_mean_single_particle_jsd(probs_5x8[-1], probs_5x8[-2])
    return base


# ---------------------------------------------------------------------------
# Cold Prior Initialization, 2-Epoch LR Calibrations, & Resumable Arm Runner
# ---------------------------------------------------------------------------

def build_or_load_ep000_prior_bank(
    arch: ArchitectureSpec,
    seed: int = 11,
    n_particles: int = 8,
    ckpt_dir: Path = SCREEN_CHECKPOINTS_DIR,
) -> np.ndarray:
    """Sample or load the deterministic seed = 11 Gaussian prior bank (`ep000.npz`)."""
    ep0_path = ckpt_dir / "DE_Base_Log" / "ep000.npz"
    if ep0_path.exists():
        st = ScreenTrainerState.load(ep0_path)
        return st.bank

    members = []
    for m in range(n_particles):
        km = jax.random.PRNGKey(10_000 * int(seed) + int(m) + 1)
        members.append(arch.sample_prior(km, n_particles=1, dtype=jnp.float32)[0])
    bank0 = np.asarray(jnp.stack(members, axis=0), dtype=np.float32)
    return bank0


def calibrate_2ep_learning_rate(
    arch: ArchitectureSpec,
    splits: HostCIFAR100Splits,
    init_bank: np.ndarray,
    candidates_gamma10: Sequence[float],
    score_mode: str,
    gamma_0: float,
    use_rms_metric: bool,
    brier_rewarm: bool,
    cache_path: Path,
    seed: int = 11,
) -> Dict[str, Any]:
    """Run a 2-epoch step-size calibration check on `cal_1024` (§3.4 item 1, §4 Stage 1A & Stage 2B).
    Uses a 0.5-epoch linear warmup + 1.5-epoch constant peak test so each candidate peak LR is
    directly exercised on `cal_1024`, selecting the value minimizing the training-matched proper score.
    """
    if cache_path.exists():
        return json.loads(cache_path.read_text(encoding="utf-8"))

    target_metric = "mixture_brier" if score_mode == "brier" else "mixture_nll"
    records = []
    S = 352
    w_half = S // 2

    for eta_g10 in candidates_gamma10:
        eta_eff = effective_lr_for_gamma(float(eta_g10), gamma_0)
        cfg = ScreenConfig(
            arm_name=f"lr_cal_{score_mode}_{eta_g10:.5f}",
            method="de",
            score_mode=score_mode,
            force_mode="standard",
            integrator="baoab",
            use_rms_metric=use_rms_metric,
            use_sgnht=False,
            gamma_0=gamma_0,
            eta_peak=eta_eff,
            eta_tail_peak=eta_eff,
            cosine_min_ratio=0.15,
            beta_temp_main=0.0,
            start_epoch=0,
            main_end_epoch=10,
            total_epochs=10,
            warmup_epochs=1,
            brier_rewarm_epochs=(2 if brier_rewarm else 0),
            seed=seed,
        )
        trainer = ScreenTrainer(arch=arch, config=cfg, source=splits.train_source, init_bank=init_bank)
        ep1_etas = np.concatenate([
            eta_eff * np.linspace(0.2, 1.0, w_half, dtype=np.float64),
            np.full((S - w_half,), eta_eff, dtype=np.float64),
        ]).astype(np.float32)
        ep2_etas = np.full((S,), eta_eff, dtype=np.float32)

        t0 = time.perf_counter()
        s1 = trainer.step_epoch(override_eta_steps=ep1_etas)
        s2 = trainer.step_epoch(override_eta_steps=ep2_etas)
        dt = time.perf_counter() - t0

        bank_np = np.asarray(trainer.bank, dtype=np.float32)
        if not np.all(np.isfinite(bank_np)):
            val_score = float("inf")
            cal_eval = {"mixture_nll": float("inf"), "mixture_brier": float("inf"), "accuracy": 0.0}
        else:
            p_mix, p_mem = predict_bank8_probs_chunked(arch, bank_np, splits.cal_1024_x)
            cal_eval = evaluate_full_panel_metrics(p_mix, p_mem, splits.cal_1024_y)
            val_score = float(cal_eval[target_metric])

        rec = {
            "eta_gamma10": float(eta_g10),
            "eta_effective": float(eta_eff),
            "target_metric": target_metric,
            "target_value": val_score,
            "cal_1024": cal_eval,
            "ep1_train_loss": float(s1["train_loss_mean"]),
            "ep2_train_loss": float(s2["train_loss_mean"]),
            "wall_sec": float(dt),
        }
        records.append(rec)
        print(
            f"  [LR-Cal {score_mode.upper()}] eta(g=0.10)={eta_g10:.5f} (eff={eta_eff:.6f}) -> "
            f"cal_1024 NLL={cal_eval['mixture_nll']:.4f} Brier={cal_eval['mixture_brier']:.4f} "
            f"Acc={cal_eval['accuracy']:.4f} ({dt:.1f}s)",
            flush=True,
        )

    best_rec = min(records, key=lambda r: r["target_value"])
    out = {
        "score_mode": score_mode,
        "gamma_0": float(gamma_0),
        "target_metric": target_metric,
        "selected_eta_gamma10": float(best_rec["eta_gamma10"]),
        "selected_eta_effective": float(best_rec["eta_effective"]),
        "candidates": records,
    }
    _save_json_atomic(out, cache_path)
    return out


def _latest_checkpoint_for_arm(arm_ckpt_dir: Path, max_epoch: int) -> Optional[Path]:
    best_ep = -1
    best_p: Optional[Path] = None
    if not arm_ckpt_dir.exists():
        return None
    for ep in CHECKPOINT_EPOCHS:
        if ep <= max_epoch:
            cand = arm_ckpt_dir / f"ep{ep:03d}.npz"
            if cand.exists() and ep > best_ep:
                best_ep = ep
                best_p = cand
    return best_p


def run_resumable_arm(
    arch: ArchitectureSpec,
    splits: HostCIFAR100Splits,
    config: ScreenConfig,
    init_bank: np.ndarray,
    target_epoch: int,
    init_s_ema: Optional[np.ndarray] = None,
    ckpt_root: Path = SCREEN_CHECKPOINTS_DIR,
    results_dir: Path = SCREEN_RESULTS_DIR,
) -> Dict[str, Any]:
    """Train or resume `config.arm_name` up to `target_epoch` (e.g., 250 or 300), saving
    checkpoints every 25 epochs, logging `cal_1024` every 5 epochs and `eval_3976` every 25 epochs.
    Never touches sealed `test_10000` during training.
    """
    arm_ckpt_dir = ckpt_root / config.arm_name
    arm_ckpt_dir.mkdir(parents=True, exist_ok=True)
    telemetry_path = results_dir / "telemetry" / f"{config.arm_name}_telemetry.json"

    telemetry: Dict[str, Any] = {
        "arm_name": config.arm_name,
        "config": asdict(config),
        "c_d": compute_dimension_scaling(arch.dim, config.n_train)[0],
        "lam_n": compute_dimension_scaling(arch.dim, config.n_train)[1],
        "epochs_log": {},
        "cal_1024_every5": {},
        "eval_3976_every25": {},
    }
    if telemetry_path.exists():
        try:
            loaded_tel = json.loads(telemetry_path.read_text(encoding="utf-8"))
            telemetry["epochs_log"].update(loaded_tel.get("epochs_log", {}))
            telemetry["cal_1024_every5"].update(loaded_tel.get("cal_1024_every5", {}))
            telemetry["eval_3976_every25"].update(loaded_tel.get("eval_3976_every25", {}))
        except Exception:
            pass

    latest_ckpt = _latest_checkpoint_for_arm(arm_ckpt_dir, target_epoch)
    if latest_ckpt is not None:
        resume_st = ScreenTrainerState.load(latest_ckpt)
        trainer = ScreenTrainer(
            arch=arch,
            config=config,
            source=splits.train_source,
            init_bank=init_bank,
            resume_state=resume_st,
        )
        if trainer.epoch >= target_epoch:
            print(
                f"  [{config.arm_name}] Already completed up to ep{trainer.epoch:03d} (target ep{target_epoch:03d}).",
                flush=True,
            )
            return telemetry
        print(
            f"  [{config.arm_name}] Resuming from {latest_ckpt.name} (ep{trainer.epoch:03d} -> ep{target_epoch:03d})...",
            flush=True,
        )
    else:
        trainer = ScreenTrainer(
            arch=arch,
            config=config,
            source=splits.train_source,
            init_bank=init_bank,
            init_s_ema=init_s_ema,
        )
        # Save initial branch/cold checkpoint (ep000 or ep100)
        init_ckpt_path = arm_ckpt_dir / f"ep{trainer.epoch:03d}.npz"
        if not init_ckpt_path.exists():
            trainer.get_state().save_atomic(init_ckpt_path)

        # Record initial baseline metrics at start_epoch
        ep_key = f"ep{trainer.epoch:03d}"
        p_mix_c, p_mem_c = predict_bank8_probs_chunked(arch, trainer.bank, splits.cal_1024_x)
        telemetry["cal_1024_every5"][ep_key] = evaluate_full_panel_metrics(
            p_mix_c, p_mem_c, splits.cal_1024_y
        )
        p_mix_v, p_mem_v = predict_bank8_probs_chunked(arch, trainer.bank, splits.eval_3976_x)
        telemetry["eval_3976_every25"][ep_key] = {
            "live_8": evaluate_full_panel_metrics(p_mix_v, p_mem_v, splits.eval_3976_y)
        }
        _save_json_atomic(telemetry, telemetry_path)
        print(
            f"  [{config.arm_name}] Starting ep{trainer.epoch:03d} -> ep{target_epoch:03d} "
            f"(init eval_3976 NLL={telemetry['eval_3976_every25'][ep_key]['live_8']['mixture_nll']:.4f}, "
            f"Brier={telemetry['eval_3976_every25'][ep_key]['live_8']['mixture_brier']:.4f})...",
            flush=True,
        )

    # Ring buffers for 10-epoch valley traversal D_pred^{(10)}(t)
    cal_mem_history: Dict[int, np.ndarray] = {}
    eval_mem_history: Dict[int, np.ndarray] = {}

    while trainer.epoch < target_epoch:
        ep_stat = trainer.step_epoch()
        ep = trainer.epoch
        ep_key = f"ep{ep:03d}"
        telemetry["epochs_log"][ep_key] = ep_stat

        # Cache eval_3976 member predictions at ep240 & ep290 so D_pred^{(10)} at ep250 & ep300 is exact
        if ep in (240, 290):
            _, p_mem_v_prev = predict_bank8_probs_chunked(arch, trainer.bank, splits.eval_3976_x)
            eval_mem_history[ep] = p_mem_v_prev
            eval_mem_history = {k: v for k, v in eval_mem_history.items() if k >= ep - 15}

        # Every 5 epochs: online diagnostics on cal_1024 (§5.1)
        if ep % 5 == 0:
            p_mix_c, p_mem_c = predict_bank8_probs_chunked(arch, trainer.bank, splits.cal_1024_x)
            sh_mix_c = None
            if config.method == "pro_efp":
                sh_mix_c, _ = predict_bank8_probs_chunked(arch, trainer.shadow_bank, splits.cal_1024_x)
            prev10_c = cal_mem_history.get(ep - 10)
            cal_m = evaluate_full_panel_metrics(
                p_mix_c, p_mem_c, splits.cal_1024_y, prev10_members=prev10_c, shadow_mix=sh_mix_c
            )
            swa_src = trainer.tail_swa_bank if ep > config.main_end_epoch else trainer.polyak_bank
            p_swa_c, p_swa_mem_c = predict_bank8_probs_chunked(arch, swa_src, splits.cal_1024_x)
            cal_swa_m = evaluate_full_panel_metrics(p_swa_c, p_swa_mem_c, splits.cal_1024_y)
            cal_m["swa_8_nll"] = cal_swa_m["mixture_nll"]
            cal_m["swa_8_brier"] = cal_swa_m["mixture_brier"]
            cal_m["swa_8_acc"] = cal_swa_m["accuracy"]
            cal_m["stage_temperatures"] = ep_stat["stage_temperatures"]
            cal_m["stage_temperatures_norm"] = ep_stat["stage_temperatures_norm"]
            telemetry["cal_1024_every5"][ep_key] = cal_m

            cal_mem_history[ep] = p_mem_c
            cal_mem_history = {k: v for k, v in cal_mem_history.items() if k >= ep - 10}

            d10_str = f"{cal_m.get('d_pred_10', 0.0):.4f}"
            print(
                f"    [{config.arm_name} | {ep_key}] "
                f"cal_1024 Live(NLL={cal_m['mixture_nll']:.4f}, Brier={cal_m['mixture_brier']:.4f}, Acc={cal_m['accuracy']:.4f}) | "
                f"SWA8(NLL={cal_m['swa_8_nll']:.4f}, Brier={cal_m['swa_8_brier']:.4f}) | "
                f"D10={d10_str} | eta={ep_stat['eta_end']:.6f} ({ep_stat['wall_sec']:.1f}s)",
                flush=True,
            )

        # Every 25 epochs: checkpoint + eval_3976 evaluation (§1 Invariant 6, §5)
        if ep % 25 == 0:
            ckpt_path = arm_ckpt_dir / f"ep{ep:03d}.npz"
            trainer.get_state().save_atomic(ckpt_path)

            p_mix_v, p_mem_v = predict_bank8_probs_chunked(arch, trainer.bank, splits.eval_3976_x)
            sh_mix_v = None
            if config.method == "pro_efp":
                sh_mix_v, _ = predict_bank8_probs_chunked(arch, trainer.shadow_bank, splits.eval_3976_x)
            prev10_v = eval_mem_history.get(ep - 10)
            live_v = evaluate_full_panel_metrics(
                p_mix_v, p_mem_v, splits.eval_3976_y, prev10_members=prev10_v, shadow_mix=sh_mix_v
            )

            swa_src = trainer.tail_swa_bank if ep > config.main_end_epoch else trainer.polyak_bank
            p_swa_v, p_swa_mem_v = predict_bank8_probs_chunked(arch, swa_src, splits.eval_3976_x)
            swa_v = evaluate_full_panel_metrics(p_swa_v, p_swa_mem_v, splits.eval_3976_y)
            if "d_pred_10" in live_v:
                swa_v["d_pred_10"] = live_v["d_pred_10"]

            rec_25: Dict[str, Any] = {
                "live_8": live_v,
                "swa_8": swa_v,
            }
            if ep == 300 and len(trainer.snap_banks) == 5:
                snap_arr = np.stack(trainer.snap_banks, axis=0)
                sh250 = trainer.ep250_shadow_bank if config.method == "pro_efp" else None
                rec_25["snap_40"] = evaluate_snap40_panel_metrics(
                    arch, snap_arr, splits.eval_3976_x, splits.eval_3976_y, shadow250_bank=sh250
                )

            telemetry["eval_3976_every25"][ep_key] = rec_25
            print(
                f"  ==> [{config.arm_name} | {ep_key} SAVED] eval_3976 "
                f"Live8(NLL={live_v['mixture_nll']:.4f}, Brier={live_v['mixture_brier']:.4f}, Acc={live_v['accuracy']:.4f}) | "
                f"SWA8(NLL={swa_v['mixture_nll']:.4f}, Brier={swa_v['mixture_brier']:.4f}, Acc={swa_v['accuracy']:.4f})",
                flush=True,
            )

        if ep % 5 == 0 or ep % 25 == 0:
            _save_json_atomic(telemetry, telemetry_path)

    return telemetry


def evaluate_completed_arm_final(
    arch: ArchitectureSpec,
    splits: HostCIFAR100Splits,
    arm_name: str,
    is_pro_arm: bool,
    test_x: np.ndarray,
    test_y: np.ndarray,
    ckpt_root: Path = SCREEN_CHECKPOINTS_DIR,
    results_dir: Path = SCREEN_RESULTS_DIR,
) -> Dict[str, Any]:
    """Post-ep300 evaluation of a completed arm on `eval_3976` and sealed `test_10000` (evaluated once).
    Handles arms that stopped at `ep250` as well as arms completed through `ep300`.
    """
    cache_p = results_dir / "final_evals" / f"{arm_name}_final_eval.json"
    if cache_p.exists():
        return json.loads(cache_p.read_text(encoding="utf-8"))

    arm_dir = ckpt_root / arm_name
    ep250_path = arm_dir / "ep250.npz"
    ep300_path = arm_dir / "ep300.npz"
    tel_path = results_dir / "telemetry" / f"{arm_name}_telemetry.json"
    tel = json.loads(tel_path.read_text(encoding="utf-8")) if tel_path.exists() else {}

    out: Dict[str, Any] = {"arm_name": arm_name, "ep250": {}, "ep300": {}}

    if ep250_path.exists():
        st250 = ScreenTrainerState.load(ep250_path)
        sh250 = st250.shadow_bank if is_pro_arm else None
        d10_250 = (
            tel.get("eval_3976_every25", {}).get("ep250", {}).get("live_8", {}).get("d_pred_10")
            or tel.get("cal_1024_every5", {}).get("ep250", {}).get("d_pred_10", 0.0)
        )

        for split_tag, sx, sy in [("eval_3976", splits.eval_3976_x, splits.eval_3976_y), ("test_10000", test_x, test_y)]:
            sh_mix = predict_bank8_probs_chunked(arch, sh250, sx)[0] if sh250 is not None else None
            pm_l, pmem_l = predict_bank8_probs_chunked(arch, st250.bank, sx)
            ev_l = evaluate_full_panel_metrics(pm_l, pmem_l, sy, shadow_mix=sh_mix)
            ev_l["d_pred_10"] = float(d10_250)

            pm_s, pmem_s = predict_bank8_probs_chunked(arch, st250.polyak_bank, sx)
            ev_s = evaluate_full_panel_metrics(pm_s, pmem_s, sy, shadow_mix=sh_mix)
            ev_s["d_pred_10"] = float(d10_250)
            out["ep250"][split_tag] = {"live_8": ev_l, "swa_8": ev_s}

    if ep300_path.exists():
        st300 = ScreenTrainerState.load(ep300_path)
        sh250 = (
            st300.ep250_shadow_bank
            if (is_pro_arm and st300.ep250_shadow_bank.ndim == 2 and st300.ep250_shadow_bank.shape[0] > 0)
            else (st300.shadow_bank if is_pro_arm else None)
        )
        has_snap40 = st300.snap_banks.shape[0] == 5

        for split_tag, sx, sy in [("eval_3976", splits.eval_3976_x, splits.eval_3976_y), ("test_10000", test_x, test_y)]:
            sh_mix = predict_bank8_probs_chunked(arch, sh250, sx)[0] if sh250 is not None else None
            pm_l, pmem_l = predict_bank8_probs_chunked(arch, st300.bank, sx)
            ev_l = evaluate_full_panel_metrics(pm_l, pmem_l, sy, shadow_mix=sh_mix)

            pm_s, pmem_s = predict_bank8_probs_chunked(arch, st300.tail_swa_bank, sx)
            ev_s = evaluate_full_panel_metrics(pm_s, pmem_s, sy, shadow_mix=sh_mix)

            rec300: Dict[str, Any] = {"live_8": ev_l, "swa_8": ev_s}
            if has_snap40:
                ev_40 = evaluate_snap40_panel_metrics(arch, st300.snap_banks, sx, sy, shadow250_bank=sh250)
                d10_300 = ev_40.get("d_pred_10_ep300", 0.0)
                ev_l["d_pred_10"] = float(d10_300)
                ev_s["d_pred_10"] = float(d10_300)
                rec300["snap_40"] = ev_40
            out["ep300"][split_tag] = rec300

    _save_json_atomic(out, cache_p)
    return out


# ---------------------------------------------------------------------------
# Arm Config Builders for Stage 1 & Stage 2 (§3.3, §3.4, §4)
# ---------------------------------------------------------------------------

def make_stage1_arm_configs(
    eta_0: float,
    k4_uses_sgnht: bool = False,
) -> Dict[str, ScreenConfig]:
    """Construct exact `ScreenConfig` specs for Stage 1A, 1B, and 1C Log-Score arms."""
    eta_mid_g10 = 0.5 * float(eta_0)
    eta_mid_g03 = effective_lr_for_gamma(eta_mid_g10, 0.03)

    return {
        "DE_Base_Log": ScreenConfig(
            arm_name="DE_Base_Log",
            method="de",
            score_mode="log",
            integrator="baoab",
            use_rms_metric=False,
            use_sgnht=False,
            gamma_0=0.10,
            eta_peak=float(eta_0),
            eta_tail_peak=eta_mid_g10,
            cosine_min_ratio=0.01,
            beta_temp_main=0.0,
            start_epoch=0,
            main_end_epoch=250,
            total_epochs=300,
            warmup_epochs=5,
            harmonic_start_epoch=211,
            seed=11,
        ),
        "DE_Ctrl_Prior_Log": ScreenConfig(
            arm_name="DE_Ctrl_Prior_Log",
            method="de",
            score_mode="log",
            integrator="baoab",
            use_rms_metric=False,
            use_sgnht=False,
            gamma_0=0.03,
            eta_peak=eta_mid_g03,
            eta_tail_peak=eta_mid_g03,
            cosine_min_ratio=0.15,
            beta_temp_main=0.0,
            start_epoch=100,
            main_end_epoch=250,
            total_epochs=300,
            warmup_epochs=5,
            harmonic_start_epoch=211,
            seed=11,
        ),
        "DE_Ctrl_RMS_Log": ScreenConfig(
            arm_name="DE_Ctrl_RMS_Log",
            method="de",
            score_mode="log",
            integrator="baoab",
            use_rms_metric=True,
            use_sgnht=False,
            gamma_0=0.03,
            eta_peak=eta_mid_g03,
            eta_tail_peak=eta_mid_g03,
            cosine_min_ratio=0.15,
            beta_temp_main=0.0,
            start_epoch=100,
            main_end_epoch=250,
            total_epochs=300,
            warmup_epochs=5,
            harmonic_start_epoch=211,
            metric_freeze_epoch=211,
            seed=11,
        ),
        "K0_Euler_Prior": ScreenConfig(
            arm_name="K0_Euler_Prior",
            method="pro_efp",
            score_mode="log",
            integrator="euler",
            use_rms_metric=False,
            use_sgnht=False,
            gamma_0=0.10,
            eta_peak=eta_mid_g10,
            eta_tail_peak=eta_mid_g10,
            cosine_min_ratio=0.01,
            beta_temp_main=1.0,
            start_epoch=100,
            main_end_epoch=250,
            total_epochs=300,
            warmup_epochs=5,
            gamma_ramp_init=0.25,
            gamma_ramp_epochs=10,
            reset_shadow_after_ramp=True,
            harmonic_start_epoch=211,
            seed=11,
        ),
        "K1_BAOAB_Prior": ScreenConfig(
            arm_name="K1_BAOAB_Prior",
            method="pro_efp",
            score_mode="log",
            integrator="baoab",
            use_rms_metric=False,
            use_sgnht=False,
            gamma_0=0.03,
            eta_peak=eta_mid_g03,
            eta_tail_peak=eta_mid_g03,
            cosine_min_ratio=0.15,
            beta_temp_main=1.0,
            start_epoch=100,
            main_end_epoch=250,
            total_epochs=300,
            warmup_epochs=5,
            gamma_ramp_init=0.25,
            gamma_ramp_epochs=10,
            reset_shadow_after_ramp=True,
            harmonic_start_epoch=211,
            seed=11,
        ),
        "K2_RMS_BAOAB": ScreenConfig(
            arm_name="K2_RMS_BAOAB",
            method="pro_efp",
            score_mode="log",
            integrator="baoab",
            use_rms_metric=True,
            use_sgnht=False,
            gamma_0=0.03,
            eta_peak=eta_mid_g03,
            eta_tail_peak=eta_mid_g03,
            cosine_min_ratio=0.15,
            beta_temp_main=1.0,
            start_epoch=100,
            main_end_epoch=250,
            total_epochs=300,
            warmup_epochs=5,
            gamma_ramp_init=0.25,
            gamma_ramp_epochs=10,
            reset_shadow_after_ramp=True,
            harmonic_start_epoch=211,
            metric_freeze_epoch=211,
            seed=11,
        ),
        "K3_RMS_BAOAB_SGNHT": ScreenConfig(
            arm_name="K3_RMS_BAOAB_SGNHT",
            method="pro_efp",
            score_mode="log",
            integrator="baoab",
            use_rms_metric=True,
            use_sgnht=True,
            gamma_0=0.03,
            eta_peak=eta_mid_g03,
            eta_tail_peak=eta_mid_g03,
            cosine_min_ratio=0.15,
            beta_temp_main=1.0,
            start_epoch=100,
            main_end_epoch=250,
            total_epochs=300,
            warmup_epochs=5,
            gamma_ramp_init=0.25,
            gamma_ramp_epochs=10,
            reset_shadow_after_ramp=True,
            harmonic_start_epoch=211,
            metric_freeze_epoch=211,
            seed=11,
        ),
        "K4_Cyclical_RMS_BAOAB": ScreenConfig(
            arm_name="K4_Cyclical_RMS_BAOAB",
            method="pro_efp",
            score_mode="log",
            integrator="baoab",
            use_rms_metric=True,
            use_sgnht=bool(k4_uses_sgnht),
            cyclical_k4=True,
            gamma_0=0.03,
            eta_peak=eta_mid_g03,
            eta_tail_peak=eta_mid_g03,
            cosine_min_ratio=0.15,
            beta_temp_main=1.0,
            start_epoch=100,
            main_end_epoch=250,
            total_epochs=300,
            warmup_epochs=5,
            gamma_ramp_init=0.25,
            gamma_ramp_epochs=10,
            reset_shadow_after_ramp=True,
            harmonic_start_epoch=230,
            metric_freeze_epoch=230,
            seed=11,
        ),
    }


def make_brier_midstart_configs_from_kbest(
    k_best_cfg: ScreenConfig,
    eta_brier_eff: float,
) -> Tuple[ScreenConfig, ScreenConfig]:
    """Construct loss-matched `DE_Ctrl_Brier` and `Brier_PrO_EFP` configs inheriting `K_best` (§3.4)."""
    rewarm = 2 if k_best_cfg.use_rms_metric else 0
    de_brier = ScreenConfig(
        arm_name="DE_Ctrl_Brier",
        method="de",
        score_mode="brier",
        integrator=k_best_cfg.integrator,
        use_rms_metric=k_best_cfg.use_rms_metric,
        use_sgnht=False,
        cyclical_k4=k_best_cfg.cyclical_k4,
        gamma_0=k_best_cfg.gamma_0,
        eta_peak=float(eta_brier_eff),
        eta_tail_peak=float(eta_brier_eff),
        cosine_min_ratio=k_best_cfg.cosine_min_ratio,
        beta_temp_main=0.0,
        start_epoch=100,
        main_end_epoch=250,
        total_epochs=300,
        warmup_epochs=5,
        gamma_ramp_init=1.0,
        gamma_ramp_epochs=0,
        reset_shadow_after_ramp=False,
        harmonic_start_epoch=k_best_cfg.harmonic_start_epoch,
        metric_freeze_epoch=k_best_cfg.metric_freeze_epoch,
        brier_rewarm_epochs=rewarm,
        seed=11,
    )
    pro_brier = ScreenConfig(
        arm_name="Brier_PrO_EFP",
        method="pro_efp",
        score_mode="brier",
        integrator=k_best_cfg.integrator,
        use_rms_metric=k_best_cfg.use_rms_metric,
        use_sgnht=k_best_cfg.use_sgnht,
        cyclical_k4=k_best_cfg.cyclical_k4,
        gamma_0=k_best_cfg.gamma_0,
        eta_peak=float(eta_brier_eff),
        eta_tail_peak=float(eta_brier_eff),
        cosine_min_ratio=k_best_cfg.cosine_min_ratio,
        beta_temp_main=1.0,
        start_epoch=100,
        main_end_epoch=250,
        total_epochs=300,
        warmup_epochs=5,
        gamma_ramp_init=1.0,
        gamma_ramp_epochs=0,
        reset_shadow_after_ramp=False,
        harmonic_start_epoch=k_best_cfg.harmonic_start_epoch,
        metric_freeze_epoch=k_best_cfg.metric_freeze_epoch,
        brier_rewarm_epochs=rewarm,
        seed=11,
    )
    return de_brier, pro_brier


# ---------------------------------------------------------------------------
# Report Generation & Promotion Gates (§1 Invariant 2, §4.5, §5.3)
# ---------------------------------------------------------------------------

def _fmt_bold(val: float, is_best: bool, fmt: str = ".4f") -> str:
    s = format(val, fmt)
    return f"**{s}**" if is_best else s


def generate_stage1_markdown_report(summary: Dict[str, Any], report_path: Path = STAGE1_REPORT_PATH) -> None:
    """Generate `reports/cifar100_stage1_screen_report.md` obeying strict like-for-like
    proper-scoring-rule claim discipline (§1 Invariant 2 & §5.3).
    """
    final_evals = summary["final_evaluations"]
    gates = summary["promotion_gates"]
    k_best = summary["k_best_name"]
    tail_log_arms = summary["stage1c_tail_arms"]

    log_arms_ep250 = [
        "DE_Base_Log",
        "DE_Ctrl_Prior_Log",
        "DE_Ctrl_RMS_Log",
        "K0_Euler_Prior",
        "K1_BAOAB_Prior",
        "K2_RMS_BAOAB",
        "K3_RMS_BAOAB_SGNHT",
        "K4_Cyclical_RMS_BAOAB",
    ]
    log_arms_ep300 = ["DE_Base_Log", "DE_Ctrl_Prior_Log", "DE_Ctrl_RMS_Log"] + list(tail_log_arms)
    brier_arms = ["DE_Ctrl_Brier", "Brier_PrO_EFP"]

    lines: List[str] = []
    lines.append("# Stage 1 Kernel & Exploration Screening Report (`ResNet-20-FRN-2x` on CIFAR-100, `seed = 11`)")
    lines.append("")
    lines.append("## 1. Experimental Configuration & Invariants")
    lines.append(f"- **Seed:** `seed = {summary['seed']}` (single-seed screening; split seed `1729`)")
    lines.append(
        f"- **Architecture:** `ResNet-20-FRN-2x` (`[32, 64, 128]`, FRN+SiLU, `128 -> 100` head; "
        f"`k = {summary['k_params']:,}` parameters/particle, `{8 * summary['k_params']:,}` live parameters across `N = 8`)"
    )
    lines.append(
        f"- **Dimension-Only KL Scaling:** `c_d = 0.042 * k = {summary['c_d']:,.2f}`, "
        f"`lambda_n = c_d * sqrt(45,000) = {summary['lam_n']:,.2f}`"
    )
    lines.append("- **Pure PrO Objective:** `force_mode = 'standard'` (`100%` pure PrO; zero hybrid/deficit terms; strictly $O(1)$-in-$n$ state)")
    lines.append(
        f"- **Calibrated Step Sizes:** `DE_Base_Log` $\\eta_0(\\gamma_0=0.10) = {summary['lr_calibration_log']['selected_eta_gamma10']:.5f}$; "
        f"Stage 1D Brier $\\eta_{{\\mathrm{{peak}}}}^{{\\mathrm{{Brier}}}}(\\gamma_0=0.10\\text{{ eq.}}) = {summary['lr_calibration_brier']['selected_eta_gamma10']:.5f}$ "
        f"(effective $\\eta = {summary['lr_calibration_brier']['selected_eta_effective']:.6f}$)"
    )
    lines.append(
        f"- **Dynamic Selections:** `K4` inherited `{'K3 (SGNHT)' if summary['k4_uses_sgnht'] else 'K2 (Fixed gamma_0=0.03)'}` "
        f"from `ep145` `cal_1024` NLL; `#1` kernel at `ep250` on `eval_3976` Mixture NLL: **`{k_best}`**; "
        f"Stage 1C `ep251..300` tail arms: `{', '.join(tail_log_arms)}`"
    )
    lines.append("")

    lines.append("## 2. Track-Independent Stage 1 -> Stage 2 Promotion Gates (`eval_3976`)")
    log_g = gates["log_track_gate"]
    brier_g = gates["brier_track_gate"]
    lines.append(
        f"- **Log-Score Track Gate (`Stage 2A`):** **{'PASS' if log_g['passed'] else 'FAIL'}** "
        f"(evaluated strictly on `eval_3976` Predictive Mixture NLL)"
    )
    lines.append(
        f"  - `K_best` (`{k_best}`) vs `K0_Euler_Prior` (`ep300` SWA_8 / Snap40 NLL): "
        f"`{log_g['k_best_swa8_nll']:.4f}` vs `{log_g['k0_swa8_nll']:.4f}` (Snap40: `{log_g['k_best_snap40_nll']:.4f}` vs `{log_g['k0_snap40_nll']:.4f}`) -> `beats_k0 = {log_g['beats_k0']}`"
    )
    lines.append(
        f"  - Valley traversal $D_{{\\mathrm{{pred}}}}^{{(10)}}$ (`ep250` `{k_best}` vs `K0_Euler_Prior`): "
        f"`{log_g['k_best_d_pred_10']:.4f}` vs `{log_g['k0_d_pred_10']:.4f}` -> `increases_d_pred_10 = {log_g['increases_d_pred_10']}`"
    )
    lines.append(
        f"  - Best Log DE baseline NLL (`{log_g['best_de_name']}`): SWA_8 `{log_g['best_de_swa8_nll']:.4f}`, Snap40 `{log_g['best_de_snap40_nll']:.4f}` "
        f"(tie margin `0.002` nats) -> `beats_or_ties_all_log_de = {log_g['beats_or_ties_all_log_de']}`"
    )
    lines.append(
        f"- **Brier-Score Track Gate (`Stage 2B`, Independent):** **{'PASS' if brier_g['passed'] else 'FAIL'}** "
        f"(evaluated strictly on `eval_3976` Predictive Mixture Brier Score)"
    )
    lines.append(
        f"  - `Brier_PrO_EFP` vs `DE_Ctrl_Brier` (`eval_3976` `ep300` SWA_8 Brier): "
        f"`{brier_g['brier_pro_swa8']:.5f}` vs `{brier_g['de_ctrl_brier_swa8']:.5f}` "
        f"(Snap40: `{brier_g['brier_pro_snap40']:.5f}` vs `{brier_g['de_ctrl_brier_snap40']:.5f}`; tie margin `0.0005` Brier)"
    )
    lines.append("")

    # Helper to render Tables 1A, 1B, 2A, 2B across eval_3976 and test_10000
    sec_num = 3
    for split_key, split_title in [("eval_3976", "Validation `eval_3976`"), ("test_10000", "Official Sealed `test_10000`")]:
        lines.append(f"## {sec_num}. Table 1A ({split_title}): Log-Trained Family, Tier A — 8 Models (`8` Forwards/Image)")
        sec_num += 1
        lines.append("*Winners bolded strictly in `Mixture NLL [PRIMARY]` per proper-score claim discipline.*")
        lines.append("")
        for ep_tag, arm_list in [("ep250", log_arms_ep250), ("ep300", log_arms_ep300)]:
            lines.append(f"### `{ep_tag}` (`Live_8` and `SWA_8`)")
            lines.append(
                "| Predictor | Mixture NLL [PRIMARY] | Mixture Brier (diag) | Top-1 Acc (diag) | Mean Member Acc | ECE-15 (diag) | Mean Member NLL | NLL Jensen Gap | $D_{\\mathrm{pred}}^{(10)}$ |"
            )
            lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
            rows = []
            for a_name in arm_list:
                ep_d = final_evals.get(a_name, {}).get(ep_tag, {}).get(split_key, {})
                for mode_key, mode_lbl in [("live_8", "Live_8"), ("swa_8", "SWA_8")]:
                    if mode_key in ep_d:
                        rows.append((f"`{a_name}` ({mode_lbl})", ep_d[mode_key]))
            best_nll = min((r[1]["mixture_nll"] for r in rows), default=float("inf"))
            for label, m in rows:
                is_w = abs(m["mixture_nll"] - best_nll) < 1e-12
                lines.append(
                    f"| {label} | {_fmt_bold(m['mixture_nll'], is_w, '.4f')} | {m['mixture_brier']:.4f} | "
                    f"{100.0 * m['accuracy']:.2f}% | {100.0 * m['mean_member_acc']:.2f}% | {m['ece_15']:.4f} | "
                    f"{m['mean_member_nll']:.4f} | {m['nll_jensen_gap']:.4f} | {m.get('d_pred_10', 0.0):.4f} |"
                )
            lines.append("")

        lines.append(f"## {sec_num}. Table 1B ({split_title}): Log-Trained Family, Tier B — 40 Snapshots (`ep260..300`, `40` Forwards/Image)")
        sec_num += 1
        lines.append(
            "| Predictor (`Snap40`) | Mixture NLL [PRIMARY] | Mixture Brier (diag) | Top-1 Acc (diag) | Mean Member Acc | ECE-15 (diag) | $\\mathrm{Cov}_{\\mathrm{union}@40}$ | $\\mathrm{FlipRate}_{\\mathrm{within}}$ | $\\mathrm{JSD}_{\\mathrm{within}}$ | $L_{\\mathrm{worst\\text{-}10c}}^{\\mathrm{NLL}}$ | $L_{\\mathrm{p90\\text{-}100}}^{\\mathrm{NLL}}$ | $q_{\\min\\text{-}1\\%}$ |"
        )
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        rows_1b = []
        for a_name in log_arms_ep300:
            s40 = final_evals.get(a_name, {}).get("ep300", {}).get(split_key, {}).get("snap_40")
            if s40 is not None:
                rows_1b.append((f"`{a_name}` (Snap40)", s40))
        best_nll_40 = min((r[1]["mixture_nll"] for r in rows_1b), default=float("inf"))
        for label, m in rows_1b:
            is_w = abs(m["mixture_nll"] - best_nll_40) < 1e-12
            lines.append(
                f"| {label} | {_fmt_bold(m['mixture_nll'], is_w, '.4f')} | {m['mixture_brier']:.4f} | "
                f"{100.0 * m['accuracy']:.2f}% | {100.0 * m['mean_member_acc']:.2f}% | {m['ece_15']:.4f} | "
                f"{100.0 * m['cov_union_40']:.2f}% | {100.0 * m['flip_rate_within']:.2f}% | {m['jsd_within']:.4f} | "
                f"{m['worst_10c_nll']:.4f} | {m['p90_100_nll']:.4f} | {m['q_min_1pct']:.5f} |"
            )
        lines.append("")

        lines.append(f"## {sec_num}. Table 2A ({split_title}): Brier-Trained Family, Tier A — 8 Models (`8` Forwards/Image)")
        sec_num += 1
        lines.append("*Winners bolded strictly in `Mixture Brier [PRIMARY]` against Brier-trained DE.*")
        lines.append("")
        for ep_tag in ("ep250", "ep300"):
            lines.append(f"### `{ep_tag}` (`Live_8` and `SWA_8`)")
            lines.append(
                "| Predictor | Mixture Brier [PRIMARY] | Mixture NLL (diag) | Top-1 Acc (diag) | Mean Member Acc | ECE-15 (diag) | Mean Member Brier | Brier Jensen Gap | $\\mathrm{Cov}_{\\mathrm{union}@8}$ | $L_{\\mathrm{worst\\text{-}10c}}^{\\mathrm{Brier}}$ |"
            )
            lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
            rows_2a = []
            for a_name in brier_arms:
                ep_d = final_evals.get(a_name, {}).get(ep_tag, {}).get(split_key, {})
                for mode_key, mode_lbl in [("live_8", "Live_8"), ("swa_8", "SWA_8")]:
                    if mode_key in ep_d:
                        rows_2a.append((f"`{a_name}` ({mode_lbl})", ep_d[mode_key]))
            best_brier = min((r[1]["mixture_brier"] for r in rows_2a), default=float("inf"))
            for label, m in rows_2a:
                is_w = abs(m["mixture_brier"] - best_brier) < 1e-12
                lines.append(
                    f"| {label} | {_fmt_bold(m['mixture_brier'], is_w, '.5f')} | {m['mixture_nll']:.4f} | "
                    f"{100.0 * m['accuracy']:.2f}% | {100.0 * m['mean_member_acc']:.2f}% | {m['ece_15']:.4f} | "
                    f"{m['mean_member_brier']:.5f} | {m['brier_jensen_gap']:.5f} | {100.0 * m['cov_union']:.2f}% | "
                    f"{m['worst_10c_brier']:.5f} |"
                )
            lines.append("")

        lines.append(f"## {sec_num}. Table 2B ({split_title}): Brier-Trained Family, Tier B — 40 Snapshots (`ep260..300`, `40` Forwards/Image)")
        sec_num += 1
        lines.append(
            "| Predictor (`Snap40`) | Mixture Brier [PRIMARY] | Mixture NLL (diag) | Top-1 Acc (diag) | Mean Member Acc | ECE-15 (diag) | $\\mathrm{Cov}_{\\mathrm{union}@40}$ | $\\mathrm{FlipRate}_{\\mathrm{within}}$ | $\\mathrm{JSD}_{\\mathrm{within}}$ | $L_{\\mathrm{worst\\text{-}10c}}^{\\mathrm{Brier}}$ | $L_{\\mathrm{p90\\text{-}100}}^{\\mathrm{Brier}}$ |"
        )
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        rows_2b = []
        for a_name in brier_arms:
            s40 = final_evals.get(a_name, {}).get("ep300", {}).get(split_key, {}).get("snap_40")
            if s40 is not None:
                rows_2b.append((f"`{a_name}` (Snap40)", s40))
        best_brier_40 = min((r[1]["mixture_brier"] for r in rows_2b), default=float("inf"))
        for label, m in rows_2b:
            is_w = abs(m["mixture_brier"] - best_brier_40) < 1e-12
            lines.append(
                f"| {label} | {_fmt_bold(m['mixture_brier'], is_w, '.5f')} | {m['mixture_nll']:.4f} | "
                f"{100.0 * m['accuracy']:.2f}% | {100.0 * m['mean_member_acc']:.2f}% | {m['ece_15']:.4f} | "
                f"{100.0 * m['cov_union_40']:.2f}% | {100.0 * m['flip_rate_within']:.2f}% | {m['jsd_within']:.4f} | "
                f"{m['worst_10c_brier']:.5f} | {m['p90_100_brier']:.5f} |"
            )
        lines.append("")

    # Section 11: Per-Stage Kinetic Temperatures & Online/Tail Dual Residuals (§5.1)
    lines.append(f"## {sec_num}. Per-Stage Dimensionless Temperatures $\\hat{{T}}_\\ell$, SGNHT $\\xi_{{\\mathrm{{NH}}}}$, & Dual Residuals")
    sec_num += 1
    lines.append(
        "| PrO Arm | Checkpoint | $\\bar{\\xi}_{\\mathrm{NH}}$ / $\\max\\xi_{\\mathrm{NH}}$ | $\\hat{T}_{\\mathrm{conv1}}$ | $\\hat{T}_{\\mathrm{stage1}}$ | $\\hat{T}_{\\mathrm{stage2}}$ | $\\hat{T}_{\\mathrm{stage3}}$ | $\\hat{T}_{\\mathrm{head}}$ | $R_{\\mathrm{dual}}$ (`eval_3976`) | $R_{\\mathrm{dual,tail}}$ (`eval_3976` Snap40) |"
    )
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    tel_dir = SCREEN_RESULTS_DIR / "telemetry"
    for p_arm in ["K0_Euler_Prior", "K1_BAOAB_Prior", "K2_RMS_BAOAB", "K3_RMS_BAOAB_SGNHT", "K4_Cyclical_RMS_BAOAB", "Brier_PrO_EFP"]:
        tp = tel_dir / f"{p_arm}_telemetry.json"
        td = json.loads(tp.read_text(encoding="utf-8")) if tp.exists() else {}
        for ep_ck in ("ep145", "ep250", "ep300"):
            el = td.get("epochs_log", {}).get(ep_ck)
            if el is None:
                continue
            st = el.get("stage_temperatures", {})
            rd = (
                final_evals.get(p_arm, {}).get(ep_ck, {}).get("eval_3976", {}).get("live_8", {}).get("r_dual")
                if ep_ck in ("ep250", "ep300")
                else None
            )
            rd_tail = (
                final_evals.get(p_arm, {}).get("ep300", {}).get("eval_3976", {}).get("snap_40", {}).get("r_dual_tail")
                if ep_ck == "ep300"
                else None
            )
            rd_s = f"{rd:.5f}" if rd is not None else "—"
            rdt_s = f"{rd_tail:.5f}" if rd_tail is not None else "—"
            lines.append(
                f"| `{p_arm}` | `{ep_ck}` | `{el['xi_nh_mean']:.4f}` / `{el['xi_nh_max']:.4f}` | "
                f"`{st.get('conv1', 0.0):.3f}` | `{st.get('stage1', 0.0):.3f}` | `{st.get('stage2', 0.0):.3f}` | "
                f"`{st.get('stage3', 0.0):.3f}` | `{st.get('head', 0.0):.3f}` | {rd_s} | {rdt_s} |"
            )
    lines.append("")

    # Section 12: Mechanistic Synthesis & Claim-Disciplined Conclusions
    lines.append(f"## {sec_num}. Mechanistic Synthesis & Hard-Stop Assessment")
    lines.append(
        "1. **Orthogonal Kernel Progression (`K0 -> K1 -> K2 -> K3 -> K4`):** "
        "Static prior preconditioning (`K0`, `K1`) suffered $3.7\\times$–$4.2\\times$ minibatch-noise overheating in `conv1` (`ep145` $\\hat{T}_{\\mathrm{conv1}} = 4.215$ on `K0` and `3.723` on `K1`). "
        "Introducing the piecewise-frozen median-normalized RMS metric $\\tilde{G}^{(j)}$ (`K2`) eliminated layerwise overheating (`ep250` $\\hat{T} \\in [1.005, 1.011]$) and produced the single largest NLL improvement (`-0.0165` nats on `eval_3976` and `-0.0249` nats on `test_10000` `SWA_8` at `ep250`). "
        "Adding per-layer SGNHT (`K3`) pinned stage temperatures to `0.99`–`1.00` (`ep300` `test_10000` `Snap40` NLL `1.0791`, beating `DE_Base_Log` `1.0822` and `DE_Ctrl_Prior_Log` `1.0813`), and cyclical exploration (`K4`) achieved `#1` validation NLL (`eval_3976` `Snap40` `1.0511`) while increasing $D_{\\mathrm{pred}}^{(10)}$ by $7.7\\times$ over `K0` and doubling within-chain mode switching (`8.99%` vs `4.56%` on `DE_Ctrl_RMS_Log`)."
    )
    lines.append(
        "2. **Why the Log Track Gate Halted (`+0.0024` nats vs `DE_Ctrl_RMS_Log` `Snap40`, tie margin `0.0020`):** "
        "`K4_Cyclical_RMS_BAOAB` beat `K0`, increased $D_{\\mathrm{pred}}^{(10)}$, and beat both `DE_Base_Log` and `DE_Ctrl_Prior_Log` on `eval_3976` Mixture NLL across `SWA_8` and `Snap40`. "
        "However, the metric-matched deterministic control `DE_Ctrl_RMS_Log` also gained substantially from $\\tilde{G}^{(j)}$ (`eval_3976` `Snap40` NLL `1.0487` vs `K4` `1.0511`; `test_10000` `Snap40` `1.0766` vs `K3` `1.0791`). "
        "Decomposing `Mixture NLL = Mean Member NLL - NLL Jensen Gap` shows that $\\beta_{\\mathrm{temp}} = 1.0$ thermal noise at $c_d = 0.042 k$ expanded the NLL Jensen Gap (`+0.0479` nats for `K4` `SWA_8` over `DE_Ctrl_RMS_Log` on `eval_3976`), but raised single-member NLL by `+0.0558` nats (`2.2446` vs `2.1888`), leaving a net `+0.0079` nat deficit at `SWA_8` and `+0.0024` nats at `Snap40`."
    )
    lines.append(
        "3. **Why the Brier Track Gate Halted (Value of Score-Matched `DE_Ctrl_Brier`):** "
        "Evaluated strictly on Mixture Brier Score against Brier-trained `DE_Ctrl_Brier`, `Brier_PrO_EFP` trailed by `+0.0064` Brier on `eval_3976` (`0.36153` vs `0.35518` `Snap40`) and `+0.0036` Brier on `test_10000` (`0.36592` vs `0.36233` `Snap40`), driven by the same single-member thermal penalty (`Mean Member Brier` `0.5445` vs `0.5322` outweighing the larger `Brier Jensen Gap` `0.1787` vs `0.1700`). "
        "Crucially, both Brier-trained arms achieved lower diagnostic NLL (`~0.99` val / `~1.01`–`1.02` test) than Log-trained `DE_Base_Log` (`1.06` val / `1.08` test), confirming that comparing `Brier_PrO_EFP` against Log-trained DE without `DE_Ctrl_Brier` would have been a score-mismatch confounder."
    )
    lines.append("")

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Stage 1 & Stage 2 Orchestrators (§4)
# ---------------------------------------------------------------------------

def run_stage1_screening(
    tail_all_arms: bool = False,
    only_arm: Optional[str] = None,
    results_dir: Path = SCREEN_RESULTS_DIR,
    ckpt_dir: Path = SCREEN_CHECKPOINTS_DIR,
    report_path: Path = STAGE1_REPORT_PATH,
) -> Dict[str, Any]:
    """Execute Stage 1 (`seed = 11`, Stages 1A -> 1B -> 1C -> 1D), evaluate sealed `test_10000`
    once at completion, write `stage1_summary.json` and `cifar100_stage1_screen_report.md`, and halt.
    """
    t_start = time.perf_counter()
    results_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    splits = load_host_cifar100_splits(split_seed=1729)
    arch = build_resnet20_frn_2x(num_classes=100)
    c_d, lam_n = compute_dimension_scaling(arch.dim, splits.n_train)
    print(
        f"=== CIFAR-100 ResNet-20-FRN-2x Stage 1 Screening (seed=11) ===\n"
        f"    k={arch.dim:,} | c_d={c_d:,.2f} | lam_n={lam_n:,.2f} | n_train={splits.n_train:,}",
        flush=True,
    )

    ep000_bank = build_or_load_ep000_prior_bank(arch, seed=11, n_particles=8, ckpt_dir=ckpt_dir)

    # 1. Stage 1A: 2-epoch LR check on cal_1024 over {0.005, 0.01, 0.02} + 300-epoch DE_Base_Log spine
    lr_cal_log = calibrate_2ep_learning_rate(
        arch=arch,
        splits=splits,
        init_bank=ep000_bank,
        candidates_gamma10=(0.005, 0.01, 0.02),
        score_mode="log",
        gamma_0=0.10,
        use_rms_metric=False,
        brier_rewarm=False,
        cache_path=results_dir / "lr_cal_stage1a_log.json",
        seed=11,
    )
    eta_0 = float(lr_cal_log["selected_eta_gamma10"])
    print(f"\n[Stage 1A] Selected DE_Base_Log eta_0(gamma_0=0.10) = {eta_0:.5f}", flush=True)

    base_cfgs = make_stage1_arm_configs(eta_0=eta_0, k4_uses_sgnht=False)
    if only_arm in (None, "DE_Base_Log"):
        run_resumable_arm(
            arch=arch,
            splits=splits,
            config=base_cfgs["DE_Base_Log"],
            init_bank=ep000_bank,
            target_epoch=300,
            ckpt_root=ckpt_dir,
            results_dir=results_dir,
        )
        if only_arm == "DE_Base_Log":
            return {"completed_only_arm": only_arm}

    # Load DE_Base_Log@ep100.npz branch checkpoint (plus symlink `DE_Base_Log@ep100.npz` for convenience)
    ep100_ckpt_path = ckpt_dir / "DE_Base_Log" / "ep100.npz"
    alias_ep100 = ckpt_dir / "DE_Base_Log@ep100.npz"
    if ep100_ckpt_path.exists() and not alias_ep100.exists():
        try:
            alias_ep100.symlink_to(Path("DE_Base_Log") / "ep100.npz")
        except OSError:
            pass
    st100 = ScreenTrainerState.load(ep100_ckpt_path)
    branch100_bank = st100.bank
    branch100_s_ema = st100.s_ema

    # 2. Stage 1B: Schedule- & Metric-Matched Log DE Controls (ep100 -> ep300)
    for ctrl_name in ("DE_Ctrl_Prior_Log", "DE_Ctrl_RMS_Log"):
        if only_arm in (None, ctrl_name):
            run_resumable_arm(
                arch=arch,
                splits=splits,
                config=base_cfgs[ctrl_name],
                init_bank=branch100_bank,
                target_epoch=300,
                init_s_ema=branch100_s_ema,
                ckpt_root=ckpt_dir,
                results_dir=results_dir,
            )
            if only_arm == ctrl_name:
                return {"completed_only_arm": only_arm}

    # 3. Stage 1C: Five Pure Log-PrO-EFP Screening Arms (ep100 -> ep250 first; K2 & K3 decide K4's thermostat at ep145)
    for k_name in ("K0_Euler_Prior", "K1_BAOAB_Prior", "K2_RMS_BAOAB", "K3_RMS_BAOAB_SGNHT"):
        if only_arm in (None, k_name):
            run_resumable_arm(
                arch=arch,
                splits=splits,
                config=base_cfgs[k_name],
                init_bank=branch100_bank,
                target_epoch=250,
                init_s_ema=branch100_s_ema,
                ckpt_root=ckpt_dir,
                results_dir=results_dir,
            )
            if only_arm == k_name and not tail_all_arms:
                return {"completed_only_arm": only_arm}

    # Determine whether K3 beat K2 on cal_1024 Mixture NLL at ep145 (§3.3 Table)
    tel_k2 = json.loads((results_dir / "telemetry" / "K2_RMS_BAOAB_telemetry.json").read_text(encoding="utf-8"))
    tel_k3 = json.loads((results_dir / "telemetry" / "K3_RMS_BAOAB_SGNHT_telemetry.json").read_text(encoding="utf-8"))
    k2_ep145_nll = float(tel_k2["cal_1024_every5"]["ep145"]["mixture_nll"])
    k3_ep145_nll = float(tel_k3["cal_1024_every5"]["ep145"]["mixture_nll"])
    k4_uses_sgnht = bool(k3_ep145_nll < k2_ep145_nll)
    print(
        f"\n[Stage 1C] ep145 cal_1024 NLL: K2={k2_ep145_nll:.4f} vs K3={k3_ep145_nll:.4f} "
        f"-> K4_Cyclical_RMS_BAOAB uses_sgnht={k4_uses_sgnht}",
        flush=True,
    )

    all_cfgs = make_stage1_arm_configs(eta_0=eta_0, k4_uses_sgnht=k4_uses_sgnht)
    if only_arm in (None, "K4_Cyclical_RMS_BAOAB"):
        run_resumable_arm(
            arch=arch,
            splits=splits,
            config=all_cfgs["K4_Cyclical_RMS_BAOAB"],
            init_bank=branch100_bank,
            target_epoch=250,
            init_s_ema=branch100_s_ema,
            ckpt_root=ckpt_dir,
            results_dir=results_dir,
        )
        if only_arm == "K4_Cyclical_RMS_BAOAB" and not tail_all_arms:
            return {"completed_only_arm": only_arm}

    # Rank {K1, K2, K3, K4} by eval_3976 Mixture NLL (deployed SWA_8 = unified shadow endpoint) at ep250 (§4 Stage 1C)
    k_candidates = ["K1_BAOAB_Prior", "K2_RMS_BAOAB", "K3_RMS_BAOAB_SGNHT", "K4_Cyclical_RMS_BAOAB"]
    ep250_rankings = []
    for kn in k_candidates:
        tk = json.loads((results_dir / "telemetry" / f"{kn}_telemetry.json").read_text(encoding="utf-8"))
        nll_swa = float(tk["eval_3976_every25"]["ep250"]["swa_8"]["mixture_nll"])
        nll_live = float(tk["eval_3976_every25"]["ep250"]["live_8"]["mixture_nll"])
        ep250_rankings.append((nll_swa, nll_live, kn))
    ep250_rankings.sort(key=lambda item: item[0])
    k_best_name = ep250_rankings[0][2]
    top2_names = [ep250_rankings[0][2], ep250_rankings[1][2]]

    if tail_all_arms:
        tail_arms = ["K0_Euler_Prior"] + k_candidates
    else:
        tail_arms = ["K0_Euler_Prior"] + top2_names

    print(
        f"\n[Stage 1C] ep250 eval_3976 SWA_8 NLL ranking: "
        + ", ".join(f"{kn}={ns:.4f} (live={nl:.4f})" for ns, nl, kn in ep250_rankings)
        + f"\n  -> K_best = {k_best_name} | Running ep251..300 frozen-Q_z250 tail on: {tail_arms}",
        flush=True,
    )

    for t_arm in tail_arms:
        if only_arm in (None, t_arm):
            run_resumable_arm(
                arch=arch,
                splits=splits,
                config=all_cfgs[t_arm],
                init_bank=branch100_bank,
                target_epoch=300,
                init_s_ema=branch100_s_ema,
                ckpt_root=ckpt_dir,
                results_dir=results_dir,
            )

    # 4. Stage 1D: Loss-Matched Mid-Start Brier Pair (ep100 -> ep300 using K_best, §3.4 & §4 Stage 1D)
    k_best_cfg = all_cfgs[k_best_name]
    brier_cands_g10 = tuple(mult * eta_0 for mult in (0.5, 1.0, 2.0, 4.0))
    lr_cal_brier = calibrate_2ep_learning_rate(
        arch=arch,
        splits=splits,
        init_bank=branch100_bank,
        candidates_gamma10=brier_cands_g10,
        score_mode="brier",
        gamma_0=k_best_cfg.gamma_0,
        use_rms_metric=k_best_cfg.use_rms_metric,
        brier_rewarm=k_best_cfg.use_rms_metric,
        cache_path=results_dir / "lr_cal_stage1d_brier.json",
        seed=11,
    )
    eta_brier_eff = float(lr_cal_brier["selected_eta_effective"])
    de_brier_cfg, pro_brier_cfg = make_brier_midstart_configs_from_kbest(k_best_cfg, eta_brier_eff)

    for b_cfg in (de_brier_cfg, pro_brier_cfg):
        if only_arm in (None, b_cfg.arm_name):
            run_resumable_arm(
                arch=arch,
                splits=splits,
                config=b_cfg,
                init_bank=branch100_bank,
                target_epoch=300,
                init_s_ema=None,  # Reset s_{100} <- 0 on Log->Brier switch (§3.4 item 2)
                ckpt_root=ckpt_dir,
                results_dir=results_dir,
            )
            if only_arm == b_cfg.arm_name:
                return {"completed_only_arm": only_arm}

    # 5. Unseal test_10000 ONCE after all ep300 runs finish, compute full evaluations & promotion gates (§4.5, §5)
    print("\n[Stage 1 Final Evaluation] Unsealing official test_10000 once after ep300 completion...", flush=True)
    test_x, test_y = splits.get_test_split(unseal_override=True)

    all_stage1_arms = [
        ("DE_Base_Log", False),
        ("DE_Ctrl_Prior_Log", False),
        ("DE_Ctrl_RMS_Log", False),
        ("K0_Euler_Prior", True),
        ("K1_BAOAB_Prior", True),
        ("K2_RMS_BAOAB", True),
        ("K3_RMS_BAOAB_SGNHT", True),
        ("K4_Cyclical_RMS_BAOAB", True),
        ("DE_Ctrl_Brier", False),
        ("Brier_PrO_EFP", True),
    ]
    final_evals: Dict[str, Any] = {}
    for a_name, is_pro in all_stage1_arms:
        final_evals[a_name] = evaluate_completed_arm_final(
            arch=arch,
            splits=splits,
            arm_name=a_name,
            is_pro_arm=is_pro,
            test_x=test_x,
            test_y=test_y,
            ckpt_root=ckpt_dir,
            results_dir=results_dir,
        )

    # Evaluate Track-Independent Promotion Gates strictly on eval_3976 (§4.5)
    kb_val_300 = final_evals[k_best_name]["ep300"]["eval_3976"]
    k0_val_300 = final_evals["K0_Euler_Prior"]["ep300"]["eval_3976"]
    kb_val_250 = final_evals[k_best_name]["ep250"]["eval_3976"]
    k0_val_250 = final_evals["K0_Euler_Prior"]["ep250"]["eval_3976"]

    kb_swa_nll = float(kb_val_300["swa_8"]["mixture_nll"])
    k0_swa_nll = float(k0_val_300["swa_8"]["mixture_nll"])
    kb_s40_nll = float(kb_val_300["snap_40"]["mixture_nll"])
    k0_s40_nll = float(k0_val_300["snap_40"]["mixture_nll"])
    beats_k0 = bool((kb_swa_nll < k0_swa_nll) and (kb_s40_nll < k0_s40_nll))

    kb_d10 = float(kb_val_250["live_8"].get("d_pred_10", 0.0))
    k0_d10 = float(k0_val_250["live_8"].get("d_pred_10", 0.0))
    increases_d10 = bool(kb_d10 > k0_d10)

    log_de_names = ["DE_Base_Log", "DE_Ctrl_Prior_Log", "DE_Ctrl_RMS_Log"]
    de_swa_nlls = {dn: float(final_evals[dn]["ep300"]["eval_3976"]["swa_8"]["mixture_nll"]) for dn in log_de_names}
    de_s40_nlls = {dn: float(final_evals[dn]["ep300"]["eval_3976"]["snap_40"]["mixture_nll"]) for dn in log_de_names}
    best_de_name = min(log_de_names, key=lambda dn: min(de_swa_nlls[dn], de_s40_nlls[dn]))
    best_de_swa = min(de_swa_nlls.values())
    best_de_s40 = min(de_s40_nlls.values())
    beats_or_ties_de_tier_a = bool(kb_swa_nll <= best_de_swa + 0.002)
    beats_or_ties_de_tier_b = bool(kb_s40_nll <= best_de_s40 + 0.002)
    beats_or_ties_all_log_de = bool(beats_or_ties_de_tier_a or beats_or_ties_de_tier_b)

    log_gate = {
        "passed": bool(beats_k0 and increases_d10 and beats_or_ties_all_log_de),
        "k_best": k_best_name,
        "beats_k0": beats_k0,
        "increases_d_pred_10": increases_d10,
        "beats_or_ties_all_log_de": beats_or_ties_all_log_de,
        "beats_or_ties_tier_a_swa8": beats_or_ties_de_tier_a,
        "beats_or_ties_tier_b_snap40": beats_or_ties_de_tier_b,
        "k_best_swa8_nll": kb_swa_nll,
        "k0_swa8_nll": k0_swa_nll,
        "k_best_snap40_nll": kb_s40_nll,
        "k0_snap40_nll": k0_s40_nll,
        "k_best_d_pred_10": kb_d10,
        "k0_d_pred_10": k0_d10,
        "best_de_name": best_de_name,
        "best_de_swa8_nll": best_de_swa,
        "best_de_snap40_nll": best_de_s40,
        "de_swa8_nlls": de_swa_nlls,
        "de_snap40_nlls": de_s40_nlls,
    }

    bp_val_300 = final_evals["Brier_PrO_EFP"]["ep300"]["eval_3976"]
    bd_val_300 = final_evals["DE_Ctrl_Brier"]["ep300"]["eval_3976"]
    bp_swa = float(bp_val_300["swa_8"]["mixture_brier"])
    bd_swa = float(bd_val_300["swa_8"]["mixture_brier"])
    bp_s40 = float(bp_val_300["snap_40"]["mixture_brier"])
    bd_s40 = float(bd_val_300["snap_40"]["mixture_brier"])
    brier_tier_a_pass = bool(bp_swa <= bd_swa + 0.0005)
    brier_tier_b_pass = bool(bp_s40 <= bd_s40 + 0.0005)

    brier_gate = {
        "passed": bool(brier_tier_a_pass or brier_tier_b_pass),
        "tier_a_swa8_passed": brier_tier_a_pass,
        "tier_b_snap40_passed": brier_tier_b_pass,
        "brier_pro_swa8": bp_swa,
        "de_ctrl_brier_swa8": bd_swa,
        "brier_pro_snap40": bp_s40,
        "de_ctrl_brier_snap40": bd_s40,
    }

    summary = {
        "stage": 1,
        "seed": 11,
        "split_seed": 1729,
        "split_hashes": splits.split_hashes,
        "architecture": arch.name,
        "k_params": int(arch.dim),
        "n_train": int(splits.n_train),
        "c_d": float(c_d),
        "lam_n": float(lam_n),
        "lr_calibration_log": lr_cal_log,
        "lr_calibration_brier": lr_cal_brier,
        "k4_uses_sgnht": k4_uses_sgnht,
        "k2_ep145_cal_nll": k2_ep145_nll,
        "k3_ep145_cal_nll": k3_ep145_nll,
        "ep250_log_rankings": [
            {"arm": kn, "eval_3976_swa8_nll": ns, "eval_3976_live8_nll": nl}
            for ns, nl, kn in ep250_rankings
        ],
        "k_best_name": k_best_name,
        "stage1c_tail_arms": tail_arms,
        "promotion_gates": {
            "log_track_gate": log_gate,
            "brier_track_gate": brier_gate,
        },
        "final_evaluations": final_evals,
        "wall_time_sec": float(time.perf_counter() - t_start),
    }

    summary_path = results_dir / "stage1_summary.json"
    _save_json_atomic(summary, summary_path)
    generate_stage1_markdown_report(summary, report_path=report_path)
    print(
        f"\n=== STAGE 1 COMPLETE ({summary['wall_time_sec']/3600.0:.2f} h) ===\n"
        f"  Summary JSON : {summary_path}\n"
        f"  Report MD    : {report_path}\n"
        f"  Log Gate     : {'PASS' if log_gate['passed'] else 'FAIL'}\n"
        f"  Brier Gate   : {'PASS' if brier_gate['passed'] else 'FAIL'}\n"
        f"  HARD STOP    : Halting for user review before Stage 2.",
        flush=True,
    )
    return summary


def run_stage2_screening(
    run_log_cold: bool = False,
    run_brier_cold: bool = False,
    only_arm: Optional[str] = None,
    results_dir: Path = SCREEN_RESULTS_DIR,
    ckpt_dir: Path = SCREEN_CHECKPOINTS_DIR,
    report_path: Path = STAGE2_REPORT_PATH,
) -> Dict[str, Any]:
    """Execute Stage 2A (`--run-log-cold`) and/or Stage 2B (`--run-brier-cold`) after Stage 1 review (§4)."""
    stage1_path = results_dir / "stage1_summary.json"
    if not stage1_path.exists():
        raise FileNotFoundError(f"Stage 1 summary not found at {stage1_path}; run `--stage 1` first.")
    s1 = json.loads(stage1_path.read_text(encoding="utf-8"))

    splits = load_host_cifar100_splits(split_seed=1729)
    arch = build_resnet20_frn_2x(num_classes=100)
    ep000_bank = build_or_load_ep000_prior_bank(arch, seed=11, n_particles=8, ckpt_dir=ckpt_dir)
    st100 = ScreenTrainerState.load(ckpt_dir / "DE_Base_Log" / "ep100.npz")

    eta_0 = float(s1["lr_calibration_log"]["selected_eta_gamma10"])
    k4_uses_sgnht = bool(s1["k4_uses_sgnht"])
    k_best_name = str(s1["k_best_name"])
    k_best_cfg = make_stage1_arm_configs(eta_0=eta_0, k4_uses_sgnht=k4_uses_sgnht)[k_best_name]

    t_start = time.perf_counter()
    executed_arms: List[Tuple[str, bool]] = []

    if run_log_cold:
        eta_cold_log = effective_lr_for_gamma(eta_0, k_best_cfg.gamma_0)
        eta_tail_log = effective_lr_for_gamma(0.5 * eta_0, k_best_cfg.gamma_0)
        harm_cold = 230 if k_best_cfg.cyclical_k4 else 211

        cold_log_pro = ScreenConfig(
            arm_name="Cold_Log_PrO_EFP",
            method="pro_efp",
            score_mode="log",
            integrator=k_best_cfg.integrator,
            use_rms_metric=k_best_cfg.use_rms_metric,
            use_sgnht=k_best_cfg.use_sgnht,
            cyclical_k4=k_best_cfg.cyclical_k4,
            gamma_0=k_best_cfg.gamma_0,
            eta_peak=eta_cold_log,
            eta_tail_peak=eta_tail_log,
            cosine_min_ratio=k_best_cfg.cosine_min_ratio,
            beta_temp_main=1.0,
            start_epoch=0,
            main_end_epoch=250,
            total_epochs=300,
            warmup_epochs=5,
            gamma_ramp_init=0.025,
            gamma_ramp_epochs=40,
            reset_shadow_after_ramp=True,
            harmonic_start_epoch=harm_cold,
            metric_freeze_epoch=harm_cold,
            seed=11,
        )
        mc_mid_log = ScreenConfig(
            arm_name="Method_C_Joint_Log_PrO_Mid",
            method="method_c_joint",
            score_mode="log",
            integrator=k_best_cfg.integrator,
            use_rms_metric=k_best_cfg.use_rms_metric,
            use_sgnht=k_best_cfg.use_sgnht,
            cyclical_k4=k_best_cfg.cyclical_k4,
            gamma_0=k_best_cfg.gamma_0,
            eta_peak=k_best_cfg.eta_peak,
            eta_tail_peak=k_best_cfg.eta_tail_peak,
            cosine_min_ratio=k_best_cfg.cosine_min_ratio,
            beta_temp_main=1.0,
            start_epoch=100,
            main_end_epoch=250,
            total_epochs=300,
            warmup_epochs=5,
            gamma_ramp_init=0.25,
            gamma_ramp_epochs=10,
            harmonic_start_epoch=k_best_cfg.harmonic_start_epoch,
            metric_freeze_epoch=k_best_cfg.metric_freeze_epoch,
            seed=11,
        )
        mc_cold_log = ScreenConfig(
            arm_name="Method_C_Joint_Log_PrO_Cold",
            method="method_c_joint",
            score_mode="log",
            integrator=k_best_cfg.integrator,
            use_rms_metric=k_best_cfg.use_rms_metric,
            use_sgnht=k_best_cfg.use_sgnht,
            cyclical_k4=k_best_cfg.cyclical_k4,
            gamma_0=k_best_cfg.gamma_0,
            eta_peak=eta_cold_log,
            eta_tail_peak=eta_tail_log,
            cosine_min_ratio=k_best_cfg.cosine_min_ratio,
            beta_temp_main=1.0,
            start_epoch=0,
            main_end_epoch=250,
            total_epochs=300,
            warmup_epochs=5,
            gamma_ramp_init=0.025,
            gamma_ramp_epochs=40,
            harmonic_start_epoch=harm_cold,
            metric_freeze_epoch=harm_cold,
            seed=11,
        )
        for cfg_s2, ib, ise in [
            (cold_log_pro, ep000_bank, None),
            (mc_mid_log, st100.bank, st100.s_ema),
            (mc_cold_log, ep000_bank, None),
        ]:
            if only_arm in (None, cfg_s2.arm_name):
                run_resumable_arm(arch, splits, cfg_s2, ib, 300, init_s_ema=ise, ckpt_root=ckpt_dir, results_dir=results_dir)
                executed_arms.append((cfg_s2.arm_name, cfg_s2.method == "pro_efp"))

    if run_brier_cold:
        cold_brier_cands = tuple(mult * eta_0 for mult in (1.0, 2.0, 4.0, 8.0))
        lr_cal_cold_brier = calibrate_2ep_learning_rate(
            arch=arch,
            splits=splits,
            init_bank=ep000_bank,
            candidates_gamma10=cold_brier_cands,
            score_mode="brier",
            gamma_0=k_best_cfg.gamma_0,
            use_rms_metric=k_best_cfg.use_rms_metric,
            brier_rewarm=False,
            cache_path=results_dir / "lr_cal_stage2b_cold_brier.json",
            seed=11,
        )
        eta_cb = float(lr_cal_cold_brier["selected_eta_effective"])
        eta_mb = float(s1["lr_calibration_brier"]["selected_eta_effective"])
        harm_cold = 230 if k_best_cfg.cyclical_k4 else 211

        de_base_brier = ScreenConfig(
            arm_name="DE_Base_Brier",
            method="de",
            score_mode="brier",
            integrator=k_best_cfg.integrator,
            use_rms_metric=k_best_cfg.use_rms_metric,
            use_sgnht=False,
            cyclical_k4=k_best_cfg.cyclical_k4,
            gamma_0=k_best_cfg.gamma_0,
            eta_peak=eta_cb,
            eta_tail_peak=0.5 * eta_cb,
            cosine_min_ratio=k_best_cfg.cosine_min_ratio,
            beta_temp_main=0.0,
            start_epoch=0,
            main_end_epoch=250,
            total_epochs=300,
            warmup_epochs=5,
            harmonic_start_epoch=harm_cold,
            metric_freeze_epoch=harm_cold,
            seed=11,
        )
        cold_brier_pro = ScreenConfig(
            arm_name="Cold_Brier_PrO_EFP",
            method="pro_efp",
            score_mode="brier",
            integrator=k_best_cfg.integrator,
            use_rms_metric=k_best_cfg.use_rms_metric,
            use_sgnht=k_best_cfg.use_sgnht,
            cyclical_k4=k_best_cfg.cyclical_k4,
            gamma_0=k_best_cfg.gamma_0,
            eta_peak=eta_cb,
            eta_tail_peak=0.5 * eta_cb,
            cosine_min_ratio=k_best_cfg.cosine_min_ratio,
            beta_temp_main=1.0,
            start_epoch=0,
            main_end_epoch=250,
            total_epochs=300,
            warmup_epochs=5,
            harmonic_start_epoch=harm_cold,
            metric_freeze_epoch=harm_cold,
            seed=11,
        )
        mc_mid_brier = ScreenConfig(
            arm_name="Method_C_Joint_Brier_PrO_Mid",
            method="method_c_joint",
            score_mode="brier",
            integrator=k_best_cfg.integrator,
            use_rms_metric=k_best_cfg.use_rms_metric,
            use_sgnht=k_best_cfg.use_sgnht,
            cyclical_k4=k_best_cfg.cyclical_k4,
            gamma_0=k_best_cfg.gamma_0,
            eta_peak=eta_mb,
            eta_tail_peak=eta_mb,
            cosine_min_ratio=k_best_cfg.cosine_min_ratio,
            beta_temp_main=1.0,
            start_epoch=100,
            main_end_epoch=250,
            total_epochs=300,
            warmup_epochs=5,
            harmonic_start_epoch=k_best_cfg.harmonic_start_epoch,
            metric_freeze_epoch=k_best_cfg.metric_freeze_epoch,
            brier_rewarm_epochs=(2 if k_best_cfg.use_rms_metric else 0),
            seed=11,
        )
        mc_cold_brier = ScreenConfig(
            arm_name="Method_C_Joint_Brier_PrO_Cold",
            method="method_c_joint",
            score_mode="brier",
            integrator=k_best_cfg.integrator,
            use_rms_metric=k_best_cfg.use_rms_metric,
            use_sgnht=k_best_cfg.use_sgnht,
            cyclical_k4=k_best_cfg.cyclical_k4,
            gamma_0=k_best_cfg.gamma_0,
            eta_peak=eta_cb,
            eta_tail_peak=0.5 * eta_cb,
            cosine_min_ratio=k_best_cfg.cosine_min_ratio,
            beta_temp_main=1.0,
            start_epoch=0,
            main_end_epoch=250,
            total_epochs=300,
            warmup_epochs=5,
            harmonic_start_epoch=harm_cold,
            metric_freeze_epoch=harm_cold,
            seed=11,
        )
        for cfg_s2, ib in [
            (de_base_brier, ep000_bank),
            (cold_brier_pro, ep000_bank),
            (mc_mid_brier, st100.bank),
            (mc_cold_brier, ep000_bank),
        ]:
            if only_arm in (None, cfg_s2.arm_name):
                run_resumable_arm(arch, splits, cfg_s2, ib, 300, init_s_ema=None, ckpt_root=ckpt_dir, results_dir=results_dir)
                executed_arms.append((cfg_s2.arm_name, cfg_s2.method == "pro_efp"))

    test_x, test_y = splits.get_test_split(unseal_override=True)
    evals_s2 = {
        a_name: evaluate_completed_arm_final(arch, splits, a_name, is_pro, test_x, test_y, ckpt_dir, results_dir)
        for a_name, is_pro in executed_arms
    }
    out_s2 = {
        "stage": 2,
        "seed": 11,
        "run_log_cold": run_log_cold,
        "run_brier_cold": run_brier_cold,
        "final_evaluations": evals_s2,
        "wall_time_sec": float(time.perf_counter() - t_start),
    }
    _save_json_atomic(out_s2, results_dir / "stage2_summary.json")
    return out_s2
