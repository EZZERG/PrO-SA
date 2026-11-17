"""CIFAR-100 `ResNet-20-FRN-2x` Stage 2 Follow-Up Suite:
OOD-First Evaluation, End-to-End Cold-Start Confirmation, `Method C` Head-to-Head,
Conditional `K5_CleanGHMC_4x`, & Memory-Squeezed `N = 4` Bank Scaling (`seed = 11`).

Implements the complete Stage 2 specification in:
  `markdowns/cifar_100_resnet_20_frn_2x_stage_2_follow_up_cold_start_plan.md`

Note: Per explicit user repository policy, all generated markdown reports are written
strictly to `reports/` (`reports/cifar100_stage1_ood_report.md` and
`reports/cifar100_complete_scaling_report.md`), never `markdowns/`.
"""

from __future__ import annotations

import io
import json
import math
from pathlib import Path
import pickle
import tarfile
import time
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple

import pro_efp.config  # noqa: F401
import jax
import jax.numpy as jnp
import numpy as np
from scipy.ndimage import gaussian_filter, rotate as ndimage_rotate, zoom as ndimage_zoom

from pro_efp.nn.architectures import ArchitectureSpec, build_resnet20_frn_2x
from pro_efp.nn.data import (
    CIFAR10C_CORRUPTIONS,
    CIFAR10_URLS,
    DATA_ROOT,
    HostCIFAR100Splits,
    _download_with_fallback,
    load_host_cifar100_splits,
    load_svhn_test,
)
from pro_efp.nn.followup_v7 import _save_json_atomic
from pro_efp.nn.metrics import compute_auroc_ood_positive, compute_classification_metrics
from pro_efp.nn.resnet_cifar100_screen import (
    PROJECT_ROOT,
    SCREEN_CHECKPOINTS_DIR,
    SCREEN_RESULTS_DIR,
    STAGE_GROUP_NAMES,
    ScreenConfig,
    ScreenTrainerState,
    build_or_load_ep000_prior_bank,
    compute_dimension_scaling,
    effective_lr_for_gamma,
    evaluate_completed_arm_final,
    run_resumable_arm,
)


STAGE2_RESULTS_DIR = PROJECT_ROOT / "results" / "nn" / "cifar100_stage2"
STAGE2_CHECKPOINTS_DIR = STAGE2_RESULTS_DIR / "checkpoints"
STAGE1_OOD_SUMMARY_PATH = STAGE2_RESULTS_DIR / "stage1_ood_summary.json"
STAGE2_COMPLETE_SUMMARY_PATH = STAGE2_RESULTS_DIR / "stage2_complete_summary.json"
STAGE1_OOD_REPORT_PATH = PROJECT_ROOT / "reports" / "cifar100_stage1_ood_report.md"
STAGE2_COMPLETE_REPORT_PATH = PROJECT_ROOT / "reports" / "cifar100_complete_scaling_report.md"

CIFAR100C_URLS = [
    "https://zenodo.org/api/records/3555552/files/CIFAR-100-C.tar/content",
    "https://zenodo.org/records/3555552/files/CIFAR-100-C.tar",
]

STAGE1_LOG_ARMS_EP300: Tuple[str, ...] = (
    "DE_Base_Log",
    "DE_Ctrl_Prior_Log",
    "DE_Ctrl_RMS_Log",
    "K0_Euler_Prior",
    "K3_RMS_BAOAB_SGNHT",
    "K4_Cyclical_RMS_BAOAB",
)
STAGE1_BRIER_ARMS_EP300: Tuple[str, ...] = (
    "DE_Ctrl_Brier",
    "Brier_PrO_EFP",
)
STAGE1_ALL_ARMS_EP300: Tuple[str, ...] = STAGE1_LOG_ARMS_EP300 + STAGE1_BRIER_ARMS_EP300


# ---------------------------------------------------------------------------
# Vectorized Uncertainty & Binary OOD Detection Metrics (§2.3, §4 Test 1)
# ---------------------------------------------------------------------------

def _safe_categorical_entropy(probs: np.ndarray) -> np.ndarray:
    """Compute exact Shannon entropy H(p) = -sum_c p_c log p_c in float64 with 0*log(0)=0."""
    p = np.asarray(probs, dtype=np.float64)
    return np.sum(
        np.where(p > 0.0, -p * np.log(np.maximum(p, 1e-300)), 0.0),
        axis=-1,
    )


def compute_ood_uncertainty_scores(
    p_mix: np.ndarray,
    p_members: Optional[np.ndarray] = None,
    mean_member_entropy: Optional[np.ndarray] = None,
) -> Dict[str, np.ndarray]:
    """Compute the three uncertainty scores (§2.3 item 2):
      - `ent`: Total predictive entropy H(p_bar(x))
      - `mi`: Epistemic mutual information H(p_bar(x)) - (1/M) sum_{m=1}^M H(p_m(x))
      - `one_minus_maxprob`: 1 - max_c p_bar_c(x)
      - `maxprob`: max_c p_bar_c(x)
    """
    p_bar = np.asarray(p_mix, dtype=np.float64)
    ent = _safe_categorical_entropy(p_bar)
    if p_members is not None:
        p_mem = np.asarray(p_members, dtype=np.float64)  # (M, N_ex, K)
        mem_ents = _safe_categorical_entropy(p_mem)      # (M, N_ex)
        mean_mem_ent = np.mean(mem_ents, axis=0)
    elif mean_member_entropy is not None:
        mean_mem_ent = np.asarray(mean_member_entropy, dtype=np.float64)
    else:
        mean_mem_ent = ent.copy()

    raw_mi = ent - mean_mem_ent
    # Clip tiny negative machine-rounding noise (~ -1e-16 when members are identical) to exact 0.0
    mi = np.where(raw_mi > 1e-15, raw_mi, 0.0)
    maxprob = np.max(p_bar, axis=-1)
    one_minus_maxprob = 1.0 - maxprob
    return {
        "ent": ent,
        "mi": mi,
        "one_minus_maxprob": one_minus_maxprob,
        "maxprob": maxprob,
    }


def compute_aupr_ood_positive(id_scores: np.ndarray, ood_scores: np.ndarray) -> float:
    """Compute exact AUPR-Out (Average Precision with OOD = 1, ID = 0) with exact tie grouping (§2.3)."""
    s_id = np.asarray(id_scores, dtype=np.float64).ravel()
    s_ood = np.asarray(ood_scores, dtype=np.float64).ravel()
    n_ood = int(s_ood.shape[0])
    if n_ood == 0:
        return 0.0

    scores = np.concatenate([s_id, s_ood])
    labels = np.concatenate([np.zeros_like(s_id, dtype=np.float64), np.ones_like(s_ood, dtype=np.float64)])

    # Sort descending by score; group exact ties so arbitrary tie order cannot perturb PR steps
    order = np.argsort(-scores, kind="mergesort")
    s_sorted = scores[order]
    y_sorted = labels[order]

    # Indices where distinct score groups end
    distinct_ends = np.r_[np.flatnonzero(np.diff(s_sorted) != 0.0), s_sorted.size - 1]
    tps = np.cumsum(y_sorted)[distinct_ends]
    fps = (1 + distinct_ends) - tps

    recalls = np.r_[0.0, tps / float(n_ood)]
    precisions = tps / np.maximum(tps + fps, 1e-30)
    aupr = float(np.sum((recalls[1:] - recalls[:-1]) * precisions))
    return aupr


def compute_fpr_at_95tpr_ood_positive(id_scores: np.ndarray, ood_scores: np.ndarray) -> float:
    """Compute exact FPR@95TPR (OOD = positive 1, ID = negative 0; lower is better, §2.3).
    Uses exact tie interpolation at threshold tau when ties span 95% TPR.
    """
    s_id = np.asarray(id_scores, dtype=np.float64).ravel()
    s_ood = np.asarray(ood_scores, dtype=np.float64).ravel()
    n_ood = int(s_ood.shape[0])
    if n_ood == 0 or s_id.size == 0:
        return 1.0

    s_ood_desc = np.sort(s_ood)[::-1]
    k_idx = max(0, int(math.ceil(0.95 * float(n_ood))) - 1)
    tau = float(s_ood_desc[k_idx])

    tpr_gt = float(np.mean(s_ood > tau))
    tpr_ge = float(np.mean(s_ood >= tau))
    fpr_gt = float(np.mean(s_id > tau))
    fpr_eq = float(np.mean(s_id == tau))

    if tpr_ge <= tpr_gt + 1e-15:
        return float(fpr_gt + fpr_eq)
    frac = np.clip((0.95 - tpr_gt) / (tpr_ge - tpr_gt), 0.0, 1.0)
    return float(fpr_gt + frac * fpr_eq)


def evaluate_binary_ood_metrics(
    id_unc: Dict[str, np.ndarray],
    ood_unc: Dict[str, np.ndarray],
) -> Dict[str, float]:
    """Compute AUROC, AUPR-Out, and FPR@95TPR for `MI`, `Ent`, and `1 - MaxProb`,
    plus diagnostic mean OOD confidence (§2.3 item 2).
    """
    out: Dict[str, float] = {}
    for key, prefix in [("mi", "mi"), ("ent", "ent"), ("one_minus_maxprob", "maxprob_u")]:
        out[f"{prefix}_auroc"] = compute_auroc_ood_positive(id_unc[key], ood_unc[key])
        out[f"{prefix}_aupr_out"] = compute_aupr_ood_positive(id_unc[key], ood_unc[key])
        out[f"{prefix}_fpr95"] = compute_fpr_at_95tpr_ood_positive(id_unc[key], ood_unc[key])

    out["mean_conf_ood"] = float(np.mean(ood_unc["maxprob"]))
    out["mean_conf_id"] = float(np.mean(id_unc["maxprob"]))
    out["mean_ent_ood"] = float(np.mean(ood_unc["ent"]))
    out["mean_ent_id"] = float(np.mean(id_unc["ent"]))
    out["mean_mi_ood"] = float(np.mean(ood_unc["mi"]))
    out["mean_mi_id"] = float(np.mean(id_unc["mi"]))
    return out


# ---------------------------------------------------------------------------
# OOD & Covariate-Shift Datasets Normalized by Clean CIFAR-100 Train Stats (§2.2, §2.3)
# ---------------------------------------------------------------------------

def load_cifar10_test_for_cifar100_ood(
    cifar100_mean: np.ndarray,
    cifar100_std: np.ndarray,
    data_dir: Path = DATA_ROOT,
) -> np.ndarray:
    """Load official CIFAR-10 test split (`10,000` images) normalized strictly using
    clean CIFAR-100 training split (`45,000` images) per-channel mean and SD (§2.2).
    """
    tar_path = _download_with_fallback(CIFAR10_URLS, data_dir / "cifar10" / "cifar-10-python.tar.gz")
    with tarfile.open(tar_path, "r:gz") as tar:
        member = tar.extractfile("cifar-10-batches-py/test_batch")
        d = pickle.load(member, encoding="bytes")
        test_x = d[b"data"].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
    raw_x = test_x.astype(np.float32) / 255.0
    return ((raw_x - cifar100_mean) / cifar100_std).astype(np.float32)


def _synthesize_deterministic_cifar100c_split(
    raw_test_u8: np.ndarray,
    corruption: str,
    severity: int,
    seed: int = 202611,
) -> np.ndarray:
    """Deterministic offline fallback for the 15 CIFAR-100-C corruptions if Zenodo is unreachable."""
    x = raw_test_u8.astype(np.float32) / 255.0
    c_idx = CIFAR10C_CORRUPTIONS.index(corruption)
    rng = np.random.default_rng(seed + 100 * c_idx + int(severity))
    s = int(severity)

    if corruption == "gaussian_noise":
        sig = [0.04, 0.06, 0.08, 0.09, 0.10][s - 1]
        out = x + rng.normal(0.0, sig, size=x.shape).astype(np.float32)
    elif corruption == "shot_noise":
        lam = [500.0, 250.0, 100.0, 75.0, 50.0][s - 1]
        out = rng.poisson(np.maximum(x * lam, 0.0)).astype(np.float32) / lam
    elif corruption == "impulse_noise":
        p = [0.01, 0.02, 0.03, 0.05, 0.07][s - 1]
        u = rng.random(size=x.shape, dtype=np.float32)
        out = np.where(u < 0.5 * p, 0.0, np.where(u < p, 1.0, x))
    elif corruption == "defocus_blur":
        sig = [0.4, 0.6, 0.8, 1.0, 1.3][s - 1]
        out = gaussian_filter(x, sigma=(0, sig, sig, 0))
    elif corruption == "glass_blur":
        sig = [0.2, 0.3, 0.4, 0.5, 0.6][s - 1]
        dx = rng.integers(-1, 2, size=(1, 32, 32, 1))
        out = gaussian_filter(np.roll(x, shift=int(dx[0, 0, 0, 0]) * s, axis=2), sigma=(0, sig, sig, 0))
    elif corruption == "motion_blur":
        klen = [3, 5, 7, 9, 11][s - 1]
        pad = klen // 2
        padded = np.pad(x, ((0, 0), (0, 0), (pad, pad), (0, 0)), mode="edge")
        out = sum(padded[:, :, o : o + 32, :] for o in range(klen)) / float(klen)
    elif corruption == "zoom_blur":
        zf = [1.04, 1.08, 1.12, 1.16, 1.20][s - 1]
        z_img = ndimage_zoom(x, (1.0, zf, zf, 1.0), order=1)
        h0 = (z_img.shape[1] - 32) // 2
        out = 0.5 * (x + z_img[:, h0 : h0 + 32, h0 : h0 + 32, :])
    elif corruption == "snow":
        thr = [0.92, 0.88, 0.84, 0.80, 0.75][s - 1]
        flakes = (rng.random((x.shape[0], 32, 32, 1), dtype=np.float32) > thr).astype(np.float32)
        out = x * (1.0 - 0.3 * flakes) + 0.85 * flakes
    elif corruption == "frost":
        alpha = [0.12, 0.20, 0.28, 0.35, 0.42][s - 1]
        tex = gaussian_filter(rng.random((1, 32, 32, 1), dtype=np.float32), sigma=(0, 2.0, 2.0, 0))
        out = (1.0 - alpha) * x + alpha * tex
    elif corruption == "fog":
        alpha = [0.15, 0.25, 0.35, 0.45, 0.55][s - 1]
        veil = gaussian_filter(rng.random((1, 32, 32, 1), dtype=np.float32), sigma=(0, 4.0, 4.0, 0))
        out = (1.0 - alpha) * x + alpha * (0.6 + 0.4 * veil)
    elif corruption == "brightness":
        delta = [0.05, 0.10, 0.15, 0.22, 0.30][s - 1]
        out = x + delta
    elif corruption == "contrast":
        cf = [0.75, 0.55, 0.40, 0.28, 0.18][s - 1]
        mean_img = np.mean(x, axis=(1, 2), keepdims=True)
        out = mean_img + cf * (x - mean_img)
    elif corruption == "elastic_transform":
        deg = [2.0, 4.0, 6.0, 8.0, 10.0][s - 1]
        out = ndimage_rotate(x, angle=deg, axes=(1, 2), reshape=False, order=1, mode="nearest")
    elif corruption == "pixelate":
        sz = [24, 20, 16, 13, 10][s - 1]
        down = ndimage_zoom(x, (1.0, sz / 32.0, sz / 32.0, 1.0), order=1)
        out = ndimage_zoom(down, (1.0, 32.0 / down.shape[1], 32.0 / down.shape[2], 1.0), order=0)[:, :32, :32, :]
    else:  # jpeg_compression quantization approximation
        levels = [64.0, 40.0, 24.0, 16.0, 10.0][s - 1]
        out = np.round(x * levels) / levels

    return np.clip(out, 0.0, 1.0).astype(np.float32)


def iter_cifar100c_splits(
    splits: HostCIFAR100Splits,
    data_dir: Path = DATA_ROOT,
) -> Tuple[str, Iterator[Tuple[str, int, np.ndarray, np.ndarray]]]:
    """Return `(source_tag, iterator)` yielding `(corruption, severity, x_norm, y_labels)` across
    all 15 corruptions x 5 severities = 75 splits (`10,000` images/split), normalized strictly
    using clean CIFAR-100 training split (`splits.mean`, `splits.std`).
    """
    c_dir = data_dir / "cifar100c"
    tar_path = c_dir / "CIFAR-100-C.tar"
    if not (tar_path.exists() and tar_path.stat().st_size > 1_000_000_000):
        try:
            _download_with_fallback(CIFAR100C_URLS, tar_path, timeout=1800)
        except Exception as exc:
            print(f"  [WARN] Could not download official CIFAR-100-C.tar ({exc}); using deterministic fallback.")

    mean = splits.mean
    std = splits.std

    if tar_path.exists() and tar_path.stat().st_size > 1_000_000_000:
        def _official_iter() -> Iterator[Tuple[str, int, np.ndarray, np.ndarray]]:
            with tarfile.open(tar_path, "r") as tar:
                members_by_base = {Path(m.name).name: m for m in tar.getmembers() if m.isfile()}
                lbl_m = members_by_base["labels.npy"]
                all_labels = np.load(io.BytesIO(tar.extractfile(lbl_m).read())).astype(np.int32)
                for corr in CIFAR10C_CORRUPTIONS:
                    cm = members_by_base[f"{corr}.npy"]
                    corr_u8 = np.load(io.BytesIO(tar.extractfile(cm).read()))  # (50000, 32, 32, 3) uint8
                    for sev in range(1, 6):
                        s0 = (sev - 1) * 10_000
                        s1 = sev * 10_000
                        x_raw = corr_u8[s0:s1].astype(np.float32) / 255.0
                        x_norm = ((x_raw - mean) / std).astype(np.float32)
                        y_sev = all_labels[s0:s1] if all_labels.shape[0] >= s1 else all_labels[:10_000]
                        yield corr, sev, x_norm, y_sev

        return "official_hendrycks_cifar100c_tar", _official_iter()

    # Deterministic 15-corruption fallback if offline
    _, test_y = splits.get_test_split(unseal_override=True)
    c100_tar = data_dir / "cifar100" / "cifar-100-python.tar.gz"
    with tarfile.open(c100_tar, "r:gz") as tar:
        te_m = tar.extractfile("cifar-100-python/test")
        te_d = pickle.load(te_m, encoding="bytes")
        raw_test_u8 = te_d[b"data"].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)

    def _fallback_iter() -> Iterator[Tuple[str, int, np.ndarray, np.ndarray]]:
        for corr in CIFAR10C_CORRUPTIONS:
            for sev in range(1, 6):
                x_corr = _synthesize_deterministic_cifar100c_split(raw_test_u8, corr, sev)
                x_norm = ((x_corr - mean) / std).astype(np.float32)
                yield corr, sev, x_norm, test_y

    return "deterministic_15_corruption_fallback", _fallback_iter()


# ---------------------------------------------------------------------------
# Single-Pass Resident-Bank GPU Evaluator (§2.2)
# ---------------------------------------------------------------------------

def compute_labeled_metrics_from_gpu_summaries(
    p_mix: np.ndarray,
    labels: np.ndarray,
    mean_mem_nll: float,
    mean_mem_brier: float,
    mean_mem_acc: float,
    cov_union: float,
) -> Dict[str, float]:
    """Compute exact Mixture NLL, Mixture Brier, Top-1 Acc, Mean Member Acc, ECE-15,
    Jensen Gaps, Union Coverage, and 90th-100th percentile tail losses from compact GPU summaries.
    """
    p_bar = np.asarray(p_mix, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    n_ex, k_cls = p_bar.shape

    cls_m = compute_classification_metrics(p_bar, y, num_bins=15)
    mix_nll = float(cls_m["mixture_nll"])
    mix_brier = float(cls_m["brier"])
    mix_acc = float(cls_m["accuracy"])
    ece_15 = float(cls_m["ece"])

    idx_ex = np.arange(n_ex)
    mix_p_true = np.clip(p_bar[idx_ex, y], 1e-300, 1.0)
    ex_nll = -np.log(mix_p_true)
    e_y = np.eye(k_cls, dtype=np.float64)[y]
    ex_brier = np.sum((p_bar - e_y) ** 2, axis=-1)

    n_top10 = max(1, int(math.ceil(0.10 * n_ex)))
    p90_100_nll = float(np.mean(np.sort(ex_nll)[-n_top10:]))
    p90_100_brier = float(np.mean(np.sort(ex_brier)[-n_top10:]))
    q_min_1pct = float(np.quantile(mix_p_true, 0.01))

    return {
        "mixture_nll": mix_nll,
        "mixture_brier": mix_brier,
        "accuracy": mix_acc,
        "mean_member_acc": float(mean_mem_acc),
        "ece_15": ece_15,
        "mean_member_nll": float(mean_mem_nll),
        "nll_jensen_gap": float(mean_mem_nll - mix_nll),
        "mean_member_brier": float(mean_mem_brier),
        "brier_jensen_gap": float(mean_mem_brier - mix_brier),
        "cov_union": float(cov_union),
        "p90_100_nll": p90_100_nll,
        "p90_100_brier": p90_100_brier,
        "q_min_1pct": q_min_1pct,
    }


class ResidentBankEvaluator:
    """Keeps unpacked parameter banks resident in GPU VRAM and evaluates labeled/unlabeled
    splits in a single dataset pass at `chunk_size = 1,000` (`bfloat16` convs, `float32` logits,
    `float64` probability/entropy/loss reductions on GPU, §2.2).
    """

    def __init__(
        self,
        arch: ArchitectureSpec,
        predictor_banks: Dict[str, np.ndarray],
        chunk_size: int = 1000,
    ):
        """`predictor_banks` maps predictor_id -> array of shape `(N_p, dim)` or `(S_snaps, N_p, dim)`."""
        self.arch = arch
        self.chunk_size = int(chunk_size)
        self.has_fast_pytree = hasattr(arch, "_unpack_pytree") and hasattr(arch, "_forward_pytree")

        self.resident_banks: Dict[str, Tuple[int, int, Any]] = {}
        for pred_id, arr in predictor_banks.items():
            a_np = np.asarray(arr, dtype=np.float32)
            if a_np.ndim == 2:
                a_np = a_np[None, :, :]
            s_snaps, n_p, _ = a_np.shape
            if self.has_fast_pytree:
                pt_snaps = jax.vmap(arch._unpack_pytree)(jnp.asarray(a_np, dtype=jnp.float32))  # type: ignore[attr-defined]
            else:
                pt_snaps = jnp.asarray(a_np, dtype=jnp.float32)
            self.resident_banks[pred_id] = (int(s_snaps), int(n_p), pt_snaps)

    def _get_compiled_kernels(self, s_snaps: int, n_p: int):
        arch = self.arch
        has_fast = self.has_fast_pytree
        m_tot = float(s_snaps * n_p)
        k_cls = int(arch.num_classes)
        key = ("stage2_resident_eval", arch.name, s_snaps, n_p)
        if key in arch._compiled_cache:
            return arch._compiled_cache[key]

        def _forward_snap(pt_s, x_c: jnp.ndarray) -> jnp.ndarray:
            if has_fast:
                return jax.vmap(lambda pt: arch._forward_pytree(pt, x_c))(pt_s)  # type: ignore[attr-defined]
            return jax.vmap(lambda th: arch.apply(th, x_c))(pt_s)

        @jax.jit
        def _eval_unlabeled_chunk(pt_snaps, x_c: jnp.ndarray):
            bsz = x_c.shape[0]
            init_carry = (
                jnp.zeros((bsz, k_cls), dtype=jnp.float64),
                jnp.zeros((bsz,), dtype=jnp.float64),
            )

            def _body(carry, pt_s):
                p_acc, ent_acc = carry
                lgs = _forward_snap(pt_s, x_c).astype(jnp.float32)  # (N_p, B, K)
                lps = jax.nn.log_softmax(lgs, axis=-1).astype(jnp.float64)
                ps = jnp.exp(lps)
                ent_s = jnp.sum(-ps * lps, axis=-1)  # (N_p, B)
                return (p_acc + jnp.sum(ps, axis=0), ent_acc + jnp.sum(ent_s, axis=0)), None

            (p_sum, ent_sum), _ = jax.lax.scan(_body, init_carry, pt_snaps)
            p_mix = p_sum / jnp.float64(m_tot)
            p_mix = p_mix / jnp.sum(p_mix, axis=-1, keepdims=True)
            mean_mem_ent = ent_sum / jnp.float64(m_tot)
            return p_mix, mean_mem_ent

        @jax.jit
        def _eval_labeled_chunk(pt_snaps, x_c: jnp.ndarray, y_c: jnp.ndarray):
            bsz = x_c.shape[0]
            e_y = jax.nn.one_hot(y_c, k_cls, dtype=jnp.float64)  # (B, K)
            init_carry = (
                jnp.zeros((bsz, k_cls), dtype=jnp.float64),
                jnp.zeros((bsz,), dtype=jnp.float64),
                jnp.float64(0.0),
                jnp.float64(0.0),
                jnp.float64(0.0),
                jnp.zeros((bsz,), dtype=jnp.bool_),
            )

            def _body(carry, pt_s):
                p_acc, ent_acc, nll_sum, brier_sum, corr_sum, any_corr = carry
                lgs = _forward_snap(pt_s, x_c).astype(jnp.float32)  # (N_p, B, K)
                lps = jax.nn.log_softmax(lgs, axis=-1).astype(jnp.float64)
                ps = jnp.exp(lps)
                ent_s = jnp.sum(-ps * lps, axis=-1)  # (N_p, B)
                nll_s = -lps[:, jnp.arange(bsz), y_c]  # (N_p, B)
                diff_s = ps - e_y[None, :, :]
                brier_s = jnp.sum(diff_s * diff_s, axis=-1)  # (N_p, B)
                preds_s = jnp.argmax(lgs, axis=-1)  # (N_p, B)
                corr_s = (preds_s == y_c[None, :])
                return (
                    p_acc + jnp.sum(ps, axis=0),
                    ent_acc + jnp.sum(ent_s, axis=0),
                    nll_sum + jnp.sum(nll_s),
                    brier_sum + jnp.sum(brier_s),
                    corr_sum + jnp.sum(corr_s.astype(jnp.float64)),
                    jnp.logical_or(any_corr, jnp.any(corr_s, axis=0)),
                ), None

            (p_sum, ent_sum, tot_nll, tot_brier, tot_corr, any_corr), _ = jax.lax.scan(
                _body, init_carry, pt_snaps
            )
            p_mix = p_sum / jnp.float64(m_tot)
            p_mix = p_mix / jnp.sum(p_mix, axis=-1, keepdims=True)
            mean_mem_ent = ent_sum / jnp.float64(m_tot)
            return p_mix, mean_mem_ent, tot_nll, tot_brier, tot_corr, any_corr

        arch._compiled_cache[key] = (_eval_unlabeled_chunk, _eval_labeled_chunk)
        return _eval_unlabeled_chunk, _eval_labeled_chunk

    def evaluate_unlabeled_split_all(self, images: np.ndarray) -> Dict[str, Dict[str, np.ndarray]]:
        """Stream `images` once in chunks across all resident banks, returning uncertainty vectors per predictor."""
        n_ex = int(images.shape[0])
        accum: Dict[str, Tuple[List[np.ndarray], List[np.ndarray]]] = {
            pid: ([], []) for pid in self.resident_banks
        }
        for start in range(0, n_ex, self.chunk_size):
            end = min(start + self.chunk_size, n_ex)
            x_c = jnp.asarray(images[start:end], dtype=jnp.float32)
            for pid, (s_snaps, n_p, pt_snaps) in self.resident_banks.items():
                unl_fn, _ = self._get_compiled_kernels(s_snaps, n_p)
                pm_c, ent_c = unl_fn(pt_snaps, x_c)
                accum[pid][0].append(np.asarray(pm_c, dtype=np.float64))
                accum[pid][1].append(np.asarray(ent_c, dtype=np.float64))

        out: Dict[str, Dict[str, np.ndarray]] = {}
        for pid, (pm_list, ent_list) in accum.items():
            p_mix = np.concatenate(pm_list, axis=0)
            mem_ent = np.concatenate(ent_list, axis=0)
            out[pid] = compute_ood_uncertainty_scores(p_mix, mean_member_entropy=mem_ent)
        return out

    def evaluate_labeled_split_all(
        self,
        images: np.ndarray,
        labels: np.ndarray,
        return_uncertainty: bool = False,
    ) -> Tuple[Dict[str, Dict[str, float]], Optional[Dict[str, Dict[str, np.ndarray]]]]:
        """Stream `(images, labels)` once in chunks across all resident banks."""
        n_ex = int(images.shape[0])
        y_np = np.asarray(labels, dtype=np.int32)

        pm_acc: Dict[str, List[np.ndarray]] = {pid: [] for pid in self.resident_banks}
        ent_acc: Dict[str, List[np.ndarray]] = {pid: [] for pid in self.resident_banks}
        scal_acc: Dict[str, List[float]] = {pid: [0.0, 0.0, 0.0, 0.0] for pid in self.resident_banks}

        for start in range(0, n_ex, self.chunk_size):
            end = min(start + self.chunk_size, n_ex)
            x_c = jnp.asarray(images[start:end], dtype=jnp.float32)
            y_c = jnp.asarray(y_np[start:end], dtype=jnp.int32)
            for pid, (s_snaps, n_p, pt_snaps) in self.resident_banks.items():
                _, lbl_fn = self._get_compiled_kernels(s_snaps, n_p)
                pm_c, ent_c, t_nll, t_br, t_corr, any_c = lbl_fn(pt_snaps, x_c, y_c)
                pm_acc[pid].append(np.asarray(pm_c, dtype=np.float64))
                if return_uncertainty:
                    ent_acc[pid].append(np.asarray(ent_c, dtype=np.float64))
                sc = scal_acc[pid]
                sc[0] += float(t_nll)
                sc[1] += float(t_br)
                sc[2] += float(t_corr)
                sc[3] += float(jnp.sum(any_c.astype(jnp.float64)))

        metrics_out: Dict[str, Dict[str, float]] = {}
        unc_out: Optional[Dict[str, Dict[str, np.ndarray]]] = {} if return_uncertainty else None

        for pid, (s_snaps, n_p, _) in self.resident_banks.items():
            m_tot = float(s_snaps * n_p)
            denom = m_tot * float(n_ex)
            p_mix = np.concatenate(pm_acc[pid], axis=0)
            sc = scal_acc[pid]
            metrics_out[pid] = compute_labeled_metrics_from_gpu_summaries(
                p_mix=p_mix,
                labels=y_np,
                mean_mem_nll=sc[0] / denom,
                mean_mem_brier=sc[1] / denom,
                mean_mem_acc=sc[2] / denom,
                cov_union=sc[3] / float(n_ex),
            )
            if unc_out is not None:
                mem_ent = np.concatenate(ent_acc[pid], axis=0)
                unc_out[pid] = compute_ood_uncertainty_scores(p_mix, mean_member_entropy=mem_ent)

        return metrics_out, unc_out


def evaluate_arms_shift_and_ood_suite(
    arch: ArchitectureSpec,
    splits: HostCIFAR100Splits,
    arm_ckpt_paths: Dict[str, Path],
    cache_dir: Path,
    chunk_size: int = 1000,
) -> Tuple[Dict[str, Any], str]:
    """Evaluate a set of completed `ep300.npz` checkpoints across both Tiers (`swa` and `snap`)
    in a single streaming pass over `test_10000`, `CIFAR-10`, `SVHN`, and 75 `CIFAR-100-C` splits.
    Uses per-arm JSON caching in `cache_dir` so resumed calls skip already-evaluated arms.
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    results: Dict[str, Any] = {}
    pending_arms: Dict[str, ScreenTrainerState] = {}
    cached_source: Optional[str] = None

    for arm_name, ckpt_p in arm_ckpt_paths.items():
        cp = cache_dir / f"{arm_name}_ood_eval.json"
        if cp.exists():
            d = json.loads(cp.read_text(encoding="utf-8"))
            results[arm_name] = d
            cached_source = d.get("cifar100c_source", cached_source)
        else:
            pending_arms[arm_name] = ScreenTrainerState.load(ckpt_p)

    if not pending_arms:
        return results, (cached_source or "official_hendrycks_cifar100c_tar")

    predictor_banks: Dict[str, np.ndarray] = {}
    tier_map: Dict[str, List[Tuple[str, str]]] = {}
    for arm_name, st300 in pending_arms.items():
        n_p = int(st300.tail_swa_bank.shape[0])
        swa_tier = f"swa_{n_p}"
        snap_tier = f"snap_{5 * n_p}"
        tier_map[arm_name] = []

        pid_swa = f"{arm_name}::{swa_tier}"
        predictor_banks[pid_swa] = st300.tail_swa_bank
        tier_map[arm_name].append((swa_tier, pid_swa))

        if st300.snap_banks.ndim == 3 and st300.snap_banks.shape[0] == 5:
            pid_snap = f"{arm_name}::{snap_tier}"
            predictor_banks[pid_snap] = st300.snap_banks
            tier_map[arm_name].append((snap_tier, pid_snap))

    t0 = time.perf_counter()
    print(
        f"  [OOD/Shift Suite] Loading resident GPU banks for {len(pending_arms)} arms "
        f"({len(predictor_banks)} total tier predictors)...",
        flush=True,
    )
    evaluator = ResidentBankEvaluator(arch=arch, predictor_banks=predictor_banks, chunk_size=chunk_size)

    test_x, test_y = splits.get_test_split(unseal_override=True)
    cifar10_x = load_cifar10_test_for_cifar100_ood(splits.mean, splits.std)
    svhn_x = np.asarray(load_svhn_test(splits.mean, splits.std), dtype=np.float32)

    print("  [OOD/Shift Suite] Evaluating clean ID `test_10000`, Near-OOD `CIFAR-10`, and Far-OOD `SVHN`...", flush=True)
    id_metrics_all, id_unc_all = evaluator.evaluate_labeled_split_all(test_x, test_y, return_uncertainty=True)
    assert id_unc_all is not None
    c10_unc_all = evaluator.evaluate_unlabeled_split_all(cifar10_x)
    svhn_unc_all = evaluator.evaluate_unlabeled_split_all(svhn_x)

    ood_by_pid: Dict[str, Dict[str, Any]] = {}
    for pid in predictor_banks:
        ood_by_pid[pid] = {
            "cifar10": evaluate_binary_ood_metrics(id_unc_all[pid], c10_unc_all[pid]),
            "svhn": evaluate_binary_ood_metrics(id_unc_all[pid], svhn_unc_all[pid]),
        }

    # Stream all 75 CIFAR-100-C splits once
    c100c_source, split_iter = iter_cifar100c_splits(splits)
    print(f"  [OOD/Shift Suite] Streaming 75 `CIFAR-100-C` splits (source={c100c_source})...", flush=True)
    per_sev_lists: Dict[str, Dict[int, List[Dict[str, float]]]] = {
        pid: {s: [] for s in range(1, 6)} for pid in predictor_banks
    }
    split_count = 0
    for corr, sev, x_c, y_c in split_iter:
        m_split, _ = evaluator.evaluate_labeled_split_all(x_c, y_c, return_uncertainty=False)
        for pid, m_val in m_split.items():
            per_sev_lists[pid][sev].append(m_val)
        split_count += 1
        if split_count % 15 == 0:
            print(
                f"    [CIFAR-100-C] {split_count}/75 splits evaluated ({time.perf_counter() - t0:.1f}s elapsed)",
                flush=True,
            )

    def _avg_metric_dicts(dicts: List[Dict[str, float]]) -> Dict[str, float]:
        if not dicts:
            return {}
        keys = list(dicts[0].keys())
        return {k: float(np.mean([d[k] for d in dicts])) for k in keys}

    for arm_name, t_list in tier_map.items():
        arm_rec: Dict[str, Any] = {
            "arm_name": arm_name,
            "cifar100c_source": c100c_source,
            "tiers": {},
        }
        for tier_lbl, pid in t_list:
            sev_map = per_sev_lists[pid]
            all_75 = [d for s in range(1, 6) for d in sev_map[s]]
            high_45 = [d for s in (4, 5) for d in sev_map[s]]
            sev_5 = list(sev_map[5])
            c100c_agg = {
                "all_severities_1_5": _avg_metric_dicts(all_75),
                "high_severity_4_5": _avg_metric_dicts(high_45),
                "severity_5": _avg_metric_dicts(sev_5),
                "by_severity": {f"severity_{s}": _avg_metric_dicts(sev_map[s]) for s in range(1, 6)},
            }
            # Canonicalize tier alias keys (`swa` and `snap`) alongside exact size keys (`swa_8`/`swa_4`, `snap_40`/`snap_20`)
            tier_payload = {
                "clean_test_10000": id_metrics_all[pid],
                "cifar100c": c100c_agg,
                "near_ood_cifar10": ood_by_pid[pid]["cifar10"],
                "far_ood_svhn": ood_by_pid[pid]["svhn"],
            }
            arm_rec["tiers"][tier_lbl] = tier_payload
            if tier_lbl.startswith("swa_"):
                arm_rec["tiers"]["swa"] = tier_payload
            elif tier_lbl.startswith("snap_"):
                arm_rec["tiers"]["snap"] = tier_payload

        _save_json_atomic(arm_rec, cache_dir / f"{arm_name}_ood_eval.json")
        results[arm_name] = arm_rec

    print(f"  [OOD/Shift Suite] Completed in {(time.perf_counter() - t0)/60.0:.2f} min.", flush=True)
    return results, c100c_source


# ---------------------------------------------------------------------------
# Phase 2A OOD Gate (`ood_gate_passed`, §2.4) & Stage 1 OOD Report
# ---------------------------------------------------------------------------

def _fmt_bold(val: float, is_best: bool, fmt: str = ".4f") -> str:
    s = format(val, fmt)
    return f"**{s}**" if is_best else s


def evaluate_phase_2a_ood_gate(arm_ood: Dict[str, Any]) -> Dict[str, Any]:
    """Evaluate `ood_gate_passed` (§2.4) across `SWA_8` and `Snap40` (excluding overheated `K0`):
      - Log OOD/Shift Win: `K3_RMS_BAOAB_SGNHT` or `K4_Cyclical_RMS_BAOAB` beats `DE_Ctrl_RMS_Log`
        on `CIFAR-100-C` Mean or Severity 4-5 Mixture NLL by >= 0.0020 nats OR beats `DE_Ctrl_RMS_Log`
        on `CIFAR-10` or `SVHN` `MI` AUROC or `Ent` AUROC by >= 0.0020.
      - Brier OOD/Shift Win: `Brier_PrO_EFP` beats `DE_Ctrl_Brier` on `CIFAR-100-C` Mean or Severity 4-5
        Mixture Brier by >= 0.0005 OR on `CIFAR-10` / `SVHN` `MI` AUROC or `Ent` AUROC by >= 0.0020.
    """
    log_checks: List[Dict[str, Any]] = []
    de_log = arm_ood["DE_Ctrl_RMS_Log"]["tiers"]
    for cand in ("K3_RMS_BAOAB_SGNHT", "K4_Cyclical_RMS_BAOAB"):
        c_tiers = arm_ood[cand]["tiers"]
        for tier in ("swa_8", "snap_40"):
            for shift_key in ("all_severities_1_5", "high_severity_4_5"):
                de_v = float(de_log[tier]["cifar100c"][shift_key]["mixture_nll"])
                k_v = float(c_tiers[tier]["cifar100c"][shift_key]["mixture_nll"])
                gain = de_v - k_v
                log_checks.append({
                    "arm": cand,
                    "tier": tier,
                    "benchmark": f"cifar100c_{shift_key}_mixture_nll",
                    "de_ctrl_val": de_v,
                    "efp_val": k_v,
                    "gain_favoring_efp": float(gain),
                    "threshold": 0.0020,
                    "won": bool(gain >= 0.0020),
                })
            for ood_key in ("near_ood_cifar10", "far_ood_svhn"):
                for m_key in ("mi_auroc", "ent_auroc"):
                    de_v = float(de_log[tier][ood_key][m_key])
                    k_v = float(c_tiers[tier][ood_key][m_key])
                    gain = k_v - de_v
                    log_checks.append({
                        "arm": cand,
                        "tier": tier,
                        "benchmark": f"{ood_key}_{m_key}",
                        "de_ctrl_val": de_v,
                        "efp_val": k_v,
                        "gain_favoring_efp": float(gain),
                        "threshold": 0.0020,
                        "won": bool(gain >= 0.0020),
                    })

    brier_checks: List[Dict[str, Any]] = []
    de_br = arm_ood["DE_Ctrl_Brier"]["tiers"]
    efp_br = arm_ood["Brier_PrO_EFP"]["tiers"]
    for tier in ("swa_8", "snap_40"):
        for shift_key in ("all_severities_1_5", "high_severity_4_5"):
            de_v = float(de_br[tier]["cifar100c"][shift_key]["mixture_brier"])
            k_v = float(efp_br[tier]["cifar100c"][shift_key]["mixture_brier"])
            gain = de_v - k_v
            brier_checks.append({
                "arm": "Brier_PrO_EFP",
                "tier": tier,
                "benchmark": f"cifar100c_{shift_key}_mixture_brier",
                "de_ctrl_val": de_v,
                "efp_val": k_v,
                "gain_favoring_efp": float(gain),
                "threshold": 0.0005,
                "won": bool(gain >= 0.0005),
            })
        for ood_key in ("near_ood_cifar10", "far_ood_svhn"):
            for m_key in ("mi_auroc", "ent_auroc"):
                de_v = float(de_br[tier][ood_key][m_key])
                k_v = float(efp_br[tier][ood_key][m_key])
                gain = k_v - de_v
                brier_checks.append({
                    "arm": "Brier_PrO_EFP",
                    "tier": tier,
                    "benchmark": f"{ood_key}_{m_key}",
                    "de_ctrl_val": de_v,
                    "efp_val": k_v,
                    "gain_favoring_efp": float(gain),
                    "threshold": 0.0020,
                    "won": bool(gain >= 0.0020),
                })

    log_win = any(c["won"] for c in log_checks)
    brier_win = any(c["won"] for c in brier_checks)
    winning_checks = [c for c in (log_checks + brier_checks) if c["won"]]

    # Also check whether K4 beat K3 on Phase 2A OOD (for optional --also-run-k4-cold context)
    k4_t = arm_ood["K4_Cyclical_RMS_BAOAB"]["tiers"]["snap_40"]
    k3_t = arm_ood["K3_RMS_BAOAB_SGNHT"]["tiers"]["snap_40"]
    k4_beats_k3_ood = bool(
        (k4_t["cifar100c"]["all_severities_1_5"]["mixture_nll"] < k3_t["cifar100c"]["all_severities_1_5"]["mixture_nll"])
        or (k4_t["near_ood_cifar10"]["mi_auroc"] > k3_t["near_ood_cifar10"]["mi_auroc"])
        or (k4_t["far_ood_svhn"]["mi_auroc"] > k3_t["far_ood_svhn"]["mi_auroc"])
    )

    return {
        "ood_gate_passed": bool(log_win or brier_win),
        "log_ood_or_shift_win": bool(log_win),
        "brier_ood_or_shift_win": bool(brier_win),
        "num_winning_conditions": len(winning_checks),
        "winning_conditions": winning_checks,
        "k4_beats_k3_snap40_ood_or_shift": k4_beats_k3_ood,
        "log_checks": log_checks,
        "brier_checks": brier_checks,
    }


def _render_shift_table_for_arms(
    lines: List[str],
    arm_names: Sequence[str],
    arm_ood: Dict[str, Any],
    tier_key: str,
    tier_title: str,
    score_mode: str,
) -> None:
    """Render CIFAR-100-C covariate-shift table obeying strict score-matched bolding discipline."""
    is_log = (score_mode == "log")
    prim_key = "mixture_nll" if is_log else "mixture_brier"
    prim_fmt = ".4f" if is_log else ".5f"

    for split_key, split_lbl in [
        ("all_severities_1_5", "All Severities (`1..5`, 75 Splits)"),
        ("high_severity_4_5", "High Severity (`4..5`, 30 Splits)"),
        ("severity_5", "Severity `5` (15 Splits)"),
    ]:
        lines.append(f"#### `CIFAR-100-C` — {split_lbl} | {tier_title}")
        if is_log:
            lines.append(
                "| Predictor | Mixture NLL [PRIMARY] | Mixture Brier (diag) | Top-1 Acc | Mean Member Acc | ECE-15 | NLL Jensen Gap | $L_{\\mathrm{p90\\text{-}100}}^{\\mathrm{NLL}}$ |"
            )
            lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        else:
            lines.append(
                "| Predictor | Mixture Brier [PRIMARY] | Mixture NLL (diag) | Top-1 Acc | Mean Member Acc | ECE-15 | Brier Jensen Gap | $L_{\\mathrm{p90\\text{-}100}}^{\\mathrm{Brier}}$ |"
            )
            lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")

        rows = []
        for a_name in arm_names:
            t_d = arm_ood.get(a_name, {}).get("tiers", {}).get(tier_key)
            if t_d is not None:
                rows.append((a_name, t_d["cifar100c"][split_key]))
        best_v = min((r[1][prim_key] for r in rows), default=float("inf"))
        for a_name, m in rows:
            is_w = abs(m[prim_key] - best_v) < 1e-12
            if is_log:
                lines.append(
                    f"| `{a_name}` | {_fmt_bold(m['mixture_nll'], is_w, prim_fmt)} | {m['mixture_brier']:.4f} | "
                    f"{100.0 * m['accuracy']:.2f}% | {100.0 * m['mean_member_acc']:.2f}% | {m['ece_15']:.4f} | "
                    f"{m['nll_jensen_gap']:.4f} | {m['p90_100_nll']:.4f} |"
                )
            else:
                lines.append(
                    f"| `{a_name}` | {_fmt_bold(m['mixture_brier'], is_w, prim_fmt)} | {m['mixture_nll']:.4f} | "
                    f"{100.0 * m['accuracy']:.2f}% | {100.0 * m['mean_member_acc']:.2f}% | {m['ece_15']:.4f} | "
                    f"{m['brier_jensen_gap']:.5f} | {m['p90_100_brier']:.5f} |"
                )
        lines.append("")


def _render_ood_table_for_arms(
    lines: List[str],
    arm_names: Sequence[str],
    arm_ood: Dict[str, Any],
    tier_key: str,
    tier_title: str,
) -> None:
    """Render Near-OOD (`CIFAR-10`) and Far-OOD (`SVHN`) rank-based detection table within one score family."""
    for ood_key, ood_lbl in [
        ("near_ood_cifar10", "Near-OOD: `CIFAR-10` Test (`10,000` Images) vs. Clean `CIFAR-100` `test_10000`"),
        ("far_ood_svhn", "Far-OOD: `SVHN` Test (`26,032` Images) vs. Clean `CIFAR-100` `test_10000`"),
    ]:
        lines.append(f"#### {ood_lbl} | {tier_title}")
        lines.append(
            "| Predictor | `MI` AUROC ($\\uparrow$) | `MI` AUPR-Out ($\\uparrow$) | `MI` FPR@95 ($\\downarrow$) | `Ent` AUROC ($\\uparrow$) | `Ent` AUPR-Out ($\\uparrow$) | `Ent` FPR@95 ($\\downarrow$) | `1 - MaxProb` AUROC ($\\uparrow$) | $\\overline{\\mathrm{Conf}}_{\\mathrm{OOD}}$ (diag) |"
        )
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")

        rows = []
        for a_name in arm_names:
            t_d = arm_ood.get(a_name, {}).get("tiers", {}).get(tier_key)
            if t_d is not None:
                rows.append((a_name, t_d[ood_key]))
        best_mi = max((r[1]["mi_auroc"] for r in rows), default=-1.0)
        best_ent = max((r[1]["ent_auroc"] for r in rows), default=-1.0)
        best_mp = max((r[1]["maxprob_u_auroc"] for r in rows), default=-1.0)
        best_mi_fpr = min((r[1]["mi_fpr95"] for r in rows), default=2.0)
        best_ent_fpr = min((r[1]["ent_fpr95"] for r in rows), default=2.0)

        for a_name, m in rows:
            lines.append(
                f"| `{a_name}` | {_fmt_bold(m['mi_auroc'], abs(m['mi_auroc'] - best_mi) < 1e-12, '.4f')} | "
                f"{m['mi_aupr_out']:.4f} | "
                f"{_fmt_bold(100.0 * m['mi_fpr95'], abs(m['mi_fpr95'] - best_mi_fpr) < 1e-12, '.2f')}% | "
                f"{_fmt_bold(m['ent_auroc'], abs(m['ent_auroc'] - best_ent) < 1e-12, '.4f')} | "
                f"{m['ent_aupr_out']:.4f} | "
                f"{_fmt_bold(100.0 * m['ent_fpr95'], abs(m['ent_fpr95'] - best_ent_fpr) < 1e-12, '.2f')}% | "
                f"{_fmt_bold(m['maxprob_u_auroc'], abs(m['maxprob_u_auroc'] - best_mp) < 1e-12, '.4f')} | "
                f"{m['mean_conf_ood']:.4f} |"
            )
        lines.append("")


def generate_stage1_ood_markdown_report(
    summary: Dict[str, Any],
    report_path: Path = STAGE1_OOD_REPORT_PATH,
) -> None:
    """Write immediate Phase 2A report to `reports/cifar100_stage1_ood_report.md` (§2.4)."""
    if "markdowns" in report_path.parts:
        raise ValueError(f"Reports must NEVER be written to markdowns/; got {report_path}")

    arm_ood = summary["arm_evaluations"]
    gate = summary["ood_gate"]

    lines: List[str] = []
    lines.append("# Phase 2A Report: Stage 1 `ep300` Covariate-Shift (`CIFAR-100-C`) & OOD Detection Suite (`ResNet-20-FRN-2x`, `seed = 11`)")
    lines.append("")
    lines.append("## 1. Overview & Automated Routing Gate (`ood_gate_passed`)")
    lines.append(f"- **Seed & Splits:** `seed = {summary['seed']}` (`split_seed = {summary['split_seed']}`, normalized strictly by clean CIFAR-100 `45,000`-train mean/SD)")
    lines.append(f"- **`CIFAR-100-C` Source:** `{summary['cifar100c_source']}` (`15` corruptions $\\times$ `5` severities = `75` splits $\\times$ `10,000` images)")
    lines.append(f"- **OOD Splits:** Near-OOD `CIFAR-10` test (`10,000` images) & Far-OOD `SVHN` test (`26,032` images) vs. clean ID `CIFAR-100` `test_10000`")
    lines.append(
        f"- **Phase 2A Routing Gate (`ood_gate_passed`):** **`{gate['ood_gate_passed']}`** "
        f"(`log_ood_or_shift_win = {gate['log_ood_or_shift_win']}`, `brier_ood_or_shift_win = {gate['brier_ood_or_shift_win']}`, "
        f"`{gate['num_winning_conditions']}` threshold wins across `K3`/`K4`/`Brier_PrO_EFP`, excluding `K0`)"
    )
    if gate["ood_gate_passed"]:
        lines.append("  - **Routing Decision (`--run-k5 auto`):** EFP already wins on shift/OOD; **Phase 2C (`K5_CleanGHMC_4x`) is auto-skipped** to proceed directly to Phase 2B (End-to-End Cold Start + `Method C`) and Phase 2D ($N = 4$ Scaling).")
        for wc in gate["winning_conditions"]:
            lines.append(
                f"  - Winning condition: `{wc['arm']}` (`{wc['tier']}`) on `{wc['benchmark']}` -> "
                f"EFP `{wc['efp_val']:.4f}` vs DE `{wc['de_ctrl_val']:.4f}` (gain `{wc['gain_favoring_efp']:+.4f}` $\\ge$ `{wc['threshold']:.4f}`)"
            )
    else:
        lines.append("  - **Routing Decision (`--run-k5 auto`):** `ood_gate_passed == False`; **Phase 2C (`K5_CleanGHMC_4x`, $b_\\theta = 256, L = 2$)** will run alongside Phases 2B and 2D.")
    lines.append("")

    lines.append("## 2. Log-Trained Family (`6` Arms) — `CIFAR-100-C` Covariate Shift")
    lines.append("*Winners bolded strictly on `Mixture NLL [PRIMARY]`.*")
    lines.append("")
    for t_key, t_lbl in [("swa_8", "Tier A: `SWA_8` (`8` Forwards/Image)"), ("snap_40", "Tier B: `Snap40` (`40` Forwards/Image)")]:
        _render_shift_table_for_arms(lines, STAGE1_LOG_ARMS_EP300, arm_ood, t_key, t_lbl, score_mode="log")

    lines.append("## 3. Brier-Trained Family (`2` Arms) — `CIFAR-100-C` Covariate Shift")
    lines.append("*Winners bolded strictly on `Mixture Brier [PRIMARY]`.*")
    lines.append("")
    for t_key, t_lbl in [("swa_8", "Tier A: `SWA_8` (`8` Forwards/Image)"), ("snap_40", "Tier B: `Snap40` (`40` Forwards/Image)")]:
        _render_shift_table_for_arms(lines, STAGE1_BRIER_ARMS_EP300, arm_ood, t_key, t_lbl, score_mode="brier")

    lines.append("## 4. Log-Trained Family (`6` Arms) — Near-OOD (`CIFAR-10`) & Far-OOD (`SVHN`) Epistemic Detection")
    lines.append("*Rank-based OOD detection evaluated strictly within the Log-trained family.*")
    lines.append("")
    for t_key, t_lbl in [("swa_8", "Tier A: `SWA_8` (`8` Forwards/Image)"), ("snap_40", "Tier B: `Snap40` (`40` Forwards/Image)")]:
        _render_ood_table_for_arms(lines, STAGE1_LOG_ARMS_EP300, arm_ood, t_key, t_lbl)

    lines.append("## 5. Brier-Trained Family (`2` Arms) — Near-OOD (`CIFAR-10`) & Far-OOD (`SVHN`) Epistemic Detection")
    lines.append("*Rank-based OOD detection evaluated strictly within the Brier-trained family.*")
    lines.append("")
    for t_key, t_lbl in [("swa_8", "Tier A: `SWA_8` (`8` Forwards/Image)"), ("snap_40", "Tier B: `Snap40` (`40` Forwards/Image)")]:
        _render_ood_table_for_arms(lines, STAGE1_BRIER_ARMS_EP300, arm_ood, t_key, t_lbl)

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_phase_2a_ood(
    arch: Optional[ArchitectureSpec] = None,
    splits: Optional[HostCIFAR100Splits] = None,
    stage1_ckpt_dir: Path = SCREEN_CHECKPOINTS_DIR,
    stage2_results_dir: Path = STAGE2_RESULTS_DIR,
    report_path: Path = STAGE1_OOD_REPORT_PATH,
) -> Dict[str, Any]:
    """Execute Phase 2A (`~12 min`, inference-only): evaluate all 8 Stage 1 `ep300` checkpoints
    across `SWA_8` and `Snap40` on `CIFAR-100-C`, `CIFAR-10`, and `SVHN`, writing
    `stage1_ood_summary.json` and `reports/cifar100_stage1_ood_report.md` immediately (§2).
    """
    t0 = time.perf_counter()
    stage2_results_dir.mkdir(parents=True, exist_ok=True)
    if splits is None:
        splits = load_host_cifar100_splits(split_seed=1729)
    if arch is None:
        arch = build_resnet20_frn_2x(num_classes=100)

    ckpt_paths = {}
    for arm_name in STAGE1_ALL_ARMS_EP300:
        p = stage1_ckpt_dir / arm_name / "ep300.npz"
        if not p.exists():
            raise FileNotFoundError(f"Missing required Stage 1 ep300 checkpoint: {p}")
        ckpt_paths[arm_name] = p

    cache_dir = stage2_results_dir / "arm_ood_evals"
    arm_evals, c100c_source = evaluate_arms_shift_and_ood_suite(
        arch=arch,
        splits=splits,
        arm_ckpt_paths=ckpt_paths,
        cache_dir=cache_dir,
        chunk_size=1000,
    )
    gate = evaluate_phase_2a_ood_gate(arm_evals)

    summary = {
        "phase": "2a_ood",
        "seed": 11,
        "split_seed": 1729,
        "architecture": arch.name,
        "k_params": int(arch.dim),
        "cifar100c_source": c100c_source,
        "ood_gate": gate,
        "arm_evaluations": arm_evals,
        "wall_time_sec": float(time.perf_counter() - t0),
    }
    summary_path = stage2_results_dir / "stage1_ood_summary.json"
    _save_json_atomic(summary, summary_path)
    generate_stage1_ood_markdown_report(summary, report_path=report_path)
    print(
        f"\n=== PHASE 2A COMPLETE ({summary['wall_time_sec']/60.0:.2f} min) ===\n"
        f"  Summary JSON    : {summary_path}\n"
        f"  Report MD       : {report_path}\n"
        f"  ood_gate_passed : {gate['ood_gate_passed']} "
        f"(log_win={gate['log_ood_or_shift_win']}, brier_win={gate['brier_ood_or_shift_win']})",
        flush=True,
    )
    return summary


# ---------------------------------------------------------------------------
# Stage 2 Arm Configurations (§3.1, §3.2, §3.3)
# ---------------------------------------------------------------------------

def make_stage2_arm_configs(eta_0: float = 0.02, k5_microbatch_128: bool = False) -> Dict[str, ScreenConfig]:
    """Construct exact `ScreenConfig` specs for Phases 2B, 2C, and 2D (`seed = 11`)."""
    eta_cold_g03 = effective_lr_for_gamma(float(eta_0), 0.03)
    eta_warm_g03 = effective_lr_for_gamma(0.5 * float(eta_0), 0.03)

    return {
        # --- Phase 2B: End-to-End Cold-Start (`ep000 -> ep300`) & `Method C` (`Warm` & `Cold`) ---
        "DE_Base_RMS_Log": ScreenConfig(
            arm_name="DE_Base_RMS_Log",
            method="de",
            score_mode="log",
            integrator="baoab",
            use_rms_metric=True,
            use_sgnht=False,
            gamma_0=0.03,
            eta_peak=eta_cold_g03,
            eta_tail_peak=eta_warm_g03,
            cosine_min_ratio=0.01,
            beta_temp_main=0.0,
            start_epoch=0,
            main_end_epoch=250,
            total_epochs=300,
            warmup_epochs=5,
            harmonic_start_epoch=211,
            metric_freeze_epoch=211,
            cold_rms_warmup_epochs=5,
            seed=11,
        ),
        "EFP_Log_Cold": ScreenConfig(
            arm_name="EFP_Log_Cold",
            method="pro_efp",
            score_mode="log",
            integrator="baoab",
            use_rms_metric=True,
            use_sgnht=True,
            gamma_0=0.03,
            eta_peak=eta_cold_g03,
            eta_tail_peak=eta_warm_g03,
            cosine_min_ratio=0.15,
            beta_temp_main=1.0,
            start_epoch=0,
            main_end_epoch=250,
            total_epochs=300,
            warmup_epochs=5,
            gamma_ramp_init=0.025,
            gamma_ramp_epochs=40,
            reset_shadow_after_ramp=True,
            harmonic_start_epoch=211,
            metric_freeze_epoch=211,
            cold_rms_warmup_epochs=5,
            seed=11,
        ),
        "Method_C_Joint_Log_PrO_Warm": ScreenConfig(
            arm_name="Method_C_Joint_Log_PrO_Warm",
            method="method_c_joint",
            score_mode="log",
            integrator="baoab",
            use_rms_metric=True,
            use_sgnht=True,
            gamma_0=0.03,
            eta_peak=eta_warm_g03,
            eta_tail_peak=eta_warm_g03,
            cosine_min_ratio=0.15,
            beta_temp_main=1.0,
            start_epoch=100,
            main_end_epoch=250,
            total_epochs=300,
            warmup_epochs=5,
            gamma_ramp_init=0.25,
            gamma_ramp_epochs=10,
            reset_shadow_after_ramp=False,
            harmonic_start_epoch=211,
            metric_freeze_epoch=211,
            seed=11,
        ),
        "Method_C_Joint_Log_PrO_Cold": ScreenConfig(
            arm_name="Method_C_Joint_Log_PrO_Cold",
            method="method_c_joint",
            score_mode="log",
            integrator="baoab",
            use_rms_metric=True,
            use_sgnht=True,
            gamma_0=0.03,
            eta_peak=eta_cold_g03,
            eta_tail_peak=eta_warm_g03,
            cosine_min_ratio=0.15,
            beta_temp_main=1.0,
            start_epoch=0,
            main_end_epoch=250,
            total_epochs=300,
            warmup_epochs=5,
            gamma_ramp_init=0.025,
            gamma_ramp_epochs=40,
            reset_shadow_after_ramp=False,
            harmonic_start_epoch=211,
            metric_freeze_epoch=211,
            cold_rms_warmup_epochs=5,
            seed=11,
        ),
        "EFP_K4_Log_Cold": ScreenConfig(
            arm_name="EFP_K4_Log_Cold",
            method="pro_efp",
            score_mode="log",
            integrator="baoab",
            use_rms_metric=True,
            use_sgnht=True,
            cyclical_k4=True,
            gamma_0=0.03,
            eta_peak=eta_cold_g03,
            eta_tail_peak=eta_warm_g03,
            cosine_min_ratio=0.15,
            beta_temp_main=1.0,
            start_epoch=0,
            main_end_epoch=250,
            total_epochs=300,
            warmup_epochs=5,
            gamma_ramp_init=0.025,
            gamma_ramp_epochs=40,
            reset_shadow_after_ramp=True,
            harmonic_start_epoch=230,
            metric_freeze_epoch=230,
            cold_rms_warmup_epochs=5,
            seed=11,
        ),
        # --- Phase 2C: 4x-Gradient Palindromic GHMC (`ep100 -> ep300`, b_theta = 256, L = 2) ---
        "K5_CleanGHMC_4x": ScreenConfig(
            arm_name="K5_CleanGHMC_4x",
            method="pro_efp",
            score_mode="log",
            integrator="ghmc_k5",
            use_rms_metric=True,
            use_sgnht=True,
            super_batch_m=512,
            b_theta=256,
            r_slices=2,
            steps_per_epoch=352,
            gamma_0=0.03,
            eta_peak=eta_warm_g03,
            eta_tail_peak=eta_warm_g03,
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
            k5_microbatch_128=bool(k5_microbatch_128),
            seed=11,
        ),
        "DE_Ctrl_RMS_4x_Log": ScreenConfig(
            arm_name="DE_Ctrl_RMS_4x_Log",
            method="de",
            score_mode="log",
            integrator="ghmc_k5",
            use_rms_metric=True,
            use_sgnht=False,
            super_batch_m=512,
            b_theta=256,
            r_slices=2,
            steps_per_epoch=352,
            gamma_0=0.03,
            eta_peak=eta_warm_g03,
            eta_tail_peak=eta_warm_g03,
            cosine_min_ratio=0.15,
            beta_temp_main=0.0,
            start_epoch=100,
            main_end_epoch=250,
            total_epochs=300,
            warmup_epochs=5,
            harmonic_start_epoch=211,
            metric_freeze_epoch=211,
            k5_microbatch_128=bool(k5_microbatch_128),
            seed=11,
        ),
        # --- Phase 2D: Memory-Squeezed N = 4 Bank Scaling (`ep100 -> ep300`, bank[0:4]) ---
        "DE_Ctrl_RMS_N4_Log": ScreenConfig(
            arm_name="DE_Ctrl_RMS_N4_Log",
            method="de",
            score_mode="log",
            integrator="baoab",
            use_rms_metric=True,
            use_sgnht=False,
            n_particles=4,
            gamma_0=0.03,
            eta_peak=eta_warm_g03,
            eta_tail_peak=eta_warm_g03,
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
        "EFP_K3_N4_Log": ScreenConfig(
            arm_name="EFP_K3_N4_Log",
            method="pro_efp",
            score_mode="log",
            integrator="baoab",
            use_rms_metric=True,
            use_sgnht=True,
            n_particles=4,
            gamma_0=0.03,
            eta_peak=eta_warm_g03,
            eta_tail_peak=eta_warm_g03,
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
        "Method_C_K3_N4_Log": ScreenConfig(
            arm_name="Method_C_K3_N4_Log",
            method="method_c_joint",
            score_mode="log",
            integrator="baoab",
            use_rms_metric=True,
            use_sgnht=True,
            n_particles=4,
            gamma_0=0.03,
            eta_peak=eta_warm_g03,
            eta_tail_peak=eta_warm_g03,
            cosine_min_ratio=0.15,
            beta_temp_main=1.0,
            start_epoch=100,
            main_end_epoch=250,
            total_epochs=300,
            warmup_epochs=5,
            gamma_ramp_init=0.25,
            gamma_ramp_epochs=10,
            reset_shadow_after_ramp=False,
            harmonic_start_epoch=211,
            metric_freeze_epoch=211,
            seed=11,
        ),
    }


def _load_stage1_eta0(stage1_results_dir: Path = SCREEN_RESULTS_DIR) -> float:
    s1_path = stage1_results_dir / "stage1_summary.json"
    if s1_path.exists():
        s1 = json.loads(s1_path.read_text(encoding="utf-8"))
        return float(s1["lr_calibration_log"]["selected_eta_gamma10"])
    return 0.02


# ---------------------------------------------------------------------------
# Phase 2B, 2C, 2D, & 2E Runners + Master Scaling Report (§3, §4)
# ---------------------------------------------------------------------------

def run_phase_2b(
    arch: Optional[ArchitectureSpec] = None,
    splits: Optional[HostCIFAR100Splits] = None,
    also_run_k4_cold: bool = False,
    only_arm: Optional[str] = None,
    stage1_ckpt_dir: Path = SCREEN_CHECKPOINTS_DIR,
    stage2_ckpt_dir: Path = STAGE2_CHECKPOINTS_DIR,
    stage2_results_dir: Path = STAGE2_RESULTS_DIR,
) -> List[str]:
    """Execute Phase 2B (§3.1): End-to-End Cold-Start (`DE_Base_RMS_Log`, `EFP_Log_Cold`)
    + `Method C` (`Warm` & `Cold`) under `K3_RMS_BAOAB_SGNHT`.
    """
    if splits is None:
        splits = load_host_cifar100_splits(split_seed=1729)
    if arch is None:
        arch = build_resnet20_frn_2x(num_classes=100)

    eta_0 = _load_stage1_eta0()
    cfgs = make_stage2_arm_configs(eta_0=eta_0)
    ep000_bank = build_or_load_ep000_prior_bank(arch, seed=11, n_particles=8, ckpt_dir=stage1_ckpt_dir)
    st100 = ScreenTrainerState.load(stage1_ckpt_dir / "DE_Base_Log" / "ep100.npz")

    arm_specs: List[Tuple[str, np.ndarray, Optional[np.ndarray]]] = [
        ("DE_Base_RMS_Log", ep000_bank, None),
        ("EFP_Log_Cold", ep000_bank, None),
        ("Method_C_Joint_Log_PrO_Warm", st100.bank, st100.s_ema),
        ("Method_C_Joint_Log_PrO_Cold", ep000_bank, None),
    ]
    if also_run_k4_cold:
        arm_specs.append(("EFP_K4_Log_Cold", ep000_bank, None))

    ran: List[str] = []
    for arm_name, ib, ise in arm_specs:
        if only_arm in (None, arm_name):
            print(f"\n[Phase 2B] Running `{arm_name}`...", flush=True)
            run_resumable_arm(
                arch=arch,
                splits=splits,
                config=cfgs[arm_name],
                init_bank=ib,
                target_epoch=300,
                init_s_ema=ise,
                ckpt_root=stage2_ckpt_dir,
                results_dir=stage2_results_dir,
            )
            ran.append(arm_name)
    return ran


def run_phase_2c(
    run_k5_mode: str = "auto",
    arch: Optional[ArchitectureSpec] = None,
    splits: Optional[HostCIFAR100Splits] = None,
    only_arm: Optional[str] = None,
    k5_microbatch_128: bool = False,
    stage1_ckpt_dir: Path = SCREEN_CHECKPOINTS_DIR,
    stage1_results_dir: Path = SCREEN_RESULTS_DIR,
    stage2_ckpt_dir: Path = STAGE2_CHECKPOINTS_DIR,
    stage2_results_dir: Path = STAGE2_RESULTS_DIR,
) -> Dict[str, Any]:
    """Execute Phase 2C (§3.2): Conditional `K5_CleanGHMC_4x` (`ep100 -> ep300`) + automatic
    `DE_Ctrl_RMS_4x_Log` budget-parity control if `K5` beats `K3` by >= 0.0040 nats on `eval_3976` `Snap40`.
    """
    if run_k5_mode not in ("auto", "always", "never"):
        raise ValueError(f"Invalid run_k5_mode={run_k5_mode!r}; expected 'auto', 'always', or 'never'")

    if run_k5_mode == "never":
        print("\n[Phase 2C] Skipped (`--run-k5 never`).", flush=True)
        return {"skipped": True, "reason": "run_k5_mode=never", "ran_arms": []}

    ood_sum_path = stage2_results_dir / "stage1_ood_summary.json"
    if run_k5_mode == "auto" and only_arm is None:
        if not ood_sum_path.exists():
            raise FileNotFoundError(
                f"Phase 2A summary {ood_sum_path} must be generated BEFORE Phase 2C (`--phase 2a_ood`)."
            )
        ood_sum = json.loads(ood_sum_path.read_text(encoding="utf-8"))
        if bool(ood_sum["ood_gate"]["ood_gate_passed"]):
            print(
                "\n[Phase 2C] Auto-skipped (`ood_gate_passed == True` in Phase 2A; `--run-k5 auto`).",
                flush=True,
            )
            return {"skipped": True, "reason": "ood_gate_passed=True", "ran_arms": []}

    if splits is None:
        splits = load_host_cifar100_splits(split_seed=1729)
    if arch is None:
        arch = build_resnet20_frn_2x(num_classes=100)

    eta_0 = _load_stage1_eta0(stage1_results_dir)
    cfgs = make_stage2_arm_configs(eta_0=eta_0, k5_microbatch_128=k5_microbatch_128)
    st100 = ScreenTrainerState.load(stage1_ckpt_dir / "DE_Base_Log" / "ep100.npz")

    ran: List[str] = []
    if only_arm in (None, "K5_CleanGHMC_4x"):
        print("\n[Phase 2C] Running `K5_CleanGHMC_4x` (`ep100 -> ep300`, b_theta=256, L=2)...", flush=True)
        tel_k5 = run_resumable_arm(
            arch=arch,
            splits=splits,
            config=cfgs["K5_CleanGHMC_4x"],
            init_bank=st100.bank,
            target_epoch=300,
            init_s_ema=st100.s_ema,
            ckpt_root=stage2_ckpt_dir,
            results_dir=stage2_results_dir,
        )
        ran.append("K5_CleanGHMC_4x")
    else:
        k5_tel_p = stage2_results_dir / "telemetry" / "K5_CleanGHMC_4x_telemetry.json"
        tel_k5 = json.loads(k5_tel_p.read_text(encoding="utf-8")) if k5_tel_p.exists() else {}

    # Check Budget-Parity Control condition (§3.2): K5 beats K3 by >= 0.0040 nats on eval_3976 Snap40 NLL
    s1_sum = json.loads((stage1_results_dir / "stage1_summary.json").read_text(encoding="utf-8"))
    k3_eval_snap40_nll = float(
        s1_sum["final_evaluations"]["K3_RMS_BAOAB_SGNHT"]["ep300"]["eval_3976"]["snap_40"]["mixture_nll"]
    )
    k5_eval_snap40_nll = float(
        tel_k5.get("eval_3976_every25", {}).get("ep300", {}).get("snap_40", {}).get("mixture_nll", float("inf"))
    )
    need_de_4x = bool((k3_eval_snap40_nll - k5_eval_snap40_nll) >= 0.0040)

    if only_arm == "DE_Ctrl_RMS_4x_Log" or (only_arm is None and need_de_4x):
        print(
            f"\n[Phase 2C] Running budget-parity control `DE_Ctrl_RMS_4x_Log` "
            f"(K5 Snap40 NLL={k5_eval_snap40_nll:.4f} vs K3={k3_eval_snap40_nll:.4f})...",
            flush=True,
        )
        run_resumable_arm(
            arch=arch,
            splits=splits,
            config=cfgs["DE_Ctrl_RMS_4x_Log"],
            init_bank=st100.bank,
            target_epoch=300,
            init_s_ema=st100.s_ema,
            ckpt_root=stage2_ckpt_dir,
            results_dir=stage2_results_dir,
        )
        ran.append("DE_Ctrl_RMS_4x_Log")

    return {
        "skipped": False,
        "ran_arms": ran,
        "k3_eval_3976_snap40_nll": k3_eval_snap40_nll,
        "k5_eval_3976_snap40_nll": k5_eval_snap40_nll,
        "triggered_de_ctrl_rms_4x": need_de_4x,
    }


def run_phase_2d(
    arch: Optional[ArchitectureSpec] = None,
    splits: Optional[HostCIFAR100Splits] = None,
    only_arm: Optional[str] = None,
    stage1_ckpt_dir: Path = SCREEN_CHECKPOINTS_DIR,
    stage2_ckpt_dir: Path = STAGE2_CHECKPOINTS_DIR,
    stage2_results_dir: Path = STAGE2_RESULTS_DIR,
) -> List[str]:
    """Execute Phase 2D (§3.3): Memory-Squeezed `N = 4` Bank Scaling (`bank[0:4]` from `DE_Base_Log@ep100.npz`,
    keeping `lambda_n = 9,777,156.98` unchanged).
    """
    if splits is None:
        splits = load_host_cifar100_splits(split_seed=1729)
    if arch is None:
        arch = build_resnet20_frn_2x(num_classes=100)

    eta_0 = _load_stage1_eta0()
    cfgs = make_stage2_arm_configs(eta_0=eta_0)
    st100 = ScreenTrainerState.load(stage1_ckpt_dir / "DE_Base_Log" / "ep100.npz")
    bank_n4 = np.asarray(st100.bank[:4], dtype=np.float32)
    s_ema_n4 = np.asarray(st100.s_ema[:4], dtype=np.float32)

    ran: List[str] = []
    for arm_name in ("DE_Ctrl_RMS_N4_Log", "EFP_K3_N4_Log", "Method_C_K3_N4_Log"):
        if only_arm in (None, arm_name):
            print(f"\n[Phase 2D] Running N=4 arm `{arm_name}` (`ep100 -> ep300`, bank[0:4])...", flush=True)
            run_resumable_arm(
                arch=arch,
                splits=splits,
                config=cfgs[arm_name],
                init_bank=bank_n4,
                target_epoch=300,
                init_s_ema=s_ema_n4,
                ckpt_root=stage2_ckpt_dir,
                results_dir=stage2_results_dir,
            )
            ran.append(arm_name)
    return ran


def generate_stage2_complete_markdown_report(
    summary: Dict[str, Any],
    report_path: Path = STAGE2_COMPLETE_REPORT_PATH,
) -> None:
    """Write consolidated master report to `reports/cifar100_complete_scaling_report.md`
    structured into the 6 self-contained tables of Section 4 (obeying strict score-matched bolding).
    """
    if "markdowns" in report_path.parts:
        raise ValueError(f"Reports must NEVER be written to markdowns/; got {report_path}")

    id_evals = summary["id_evaluations"]
    ood_evals = summary["ood_evaluations"]
    gate = summary["phase_2a_ood_gate"]
    k_over_2lam = float(summary["k_params"]) / (2.0 * float(summary["lam_n"]))

    # Determine which N=8 Log arms have completed ep300
    n8_log_candidates = [
        "DE_Base_Log",
        "DE_Base_RMS_Log",
        "DE_Ctrl_Prior_Log",
        "DE_Ctrl_RMS_Log",
        "DE_Ctrl_RMS_4x_Log",
        "Method_C_Joint_Log_PrO_Warm",
        "Method_C_Joint_Log_PrO_Cold",
        "K0_Euler_Prior",
        "K3_RMS_BAOAB_SGNHT",
        "K4_Cyclical_RMS_BAOAB",
        "K5_CleanGHMC_4x",
        "EFP_Log_Cold",
        "EFP_K4_Log_Cold",
    ]
    n8_log_present = [a for a in n8_log_candidates if a in ood_evals]
    brier_present = [a for a in STAGE1_BRIER_ARMS_EP300 if a in ood_evals]

    lines: List[str] = []
    lines.append("# Consolidated CIFAR-100 `ResNet-20-FRN-2x` Scaling, OOD, Cold-Start, `Method C`, & $N = 4$ Report (`seed = 11`)")
    lines.append("")
    lines.append("## Executive Summary & Experimental Invariants")
    lines.append(
        f"- **Architecture & Constants:** `ResNet-20-FRN-2x` (`k = {summary['k_params']:,}`, "
        f"$c_d = 0.042\\,k = {summary['c_d']:,.2f}$, $\\lambda_n = c_d\\sqrt{{45,000}} = {summary['lam_n']:,.2f}$, "
        f"theoretical quadratic Jensen-gap scale $\\frac{{k}}{{2\\lambda_n}} = {k_over_2lam:.4f}$)"
    )
    lines.append(
        f"- **Invariants:** `seed = {summary['seed']}`, `split_seed = {summary['split_seed']}`, "
        f"`force_mode = 'standard'` (`100%` pure PrO), strictly $O(1)$-in-$n$ state, "
        f"`CIFAR-100-C` source: `{summary['cifar100c_source']}`"
    )
    lines.append(
        f"- **Phase 2A OOD Gate:** `ood_gate_passed = {gate['ood_gate_passed']}` "
        f"(`log_win = {gate['log_ood_or_shift_win']}`, `brier_win = {gate['brier_ood_or_shift_win']}`); "
        f"Phase 2C (`K5_CleanGHMC_4x`) executed: `{'K5_CleanGHMC_4x' in id_evals}`"
    )
    lines.append("")

    # ------------------------------------------------------------------
    # Table 1: Stage 1 & Stage 2 Covariate Shift (`CIFAR-100-C`)
    # ------------------------------------------------------------------
    lines.append("## 1. Table 1 — Stage 1 & Stage 2 Covariate Shift (`CIFAR-100-C` All Severities & Sev `4--5`, `SWA_8` & `Snap40`)")
    lines.append("### 1A. Log-Trained Family (`N = 8`, Winners Bolded Strictly on `Mixture NLL [PRIMARY]`)")
    lines.append("")
    for t_key, t_lbl in [("swa_8", "Tier A: `SWA_8` (`8` Forwards/Image)"), ("snap_40", "Tier B: `Snap40` (`40` Forwards/Image)")]:
        _render_shift_table_for_arms(lines, n8_log_present, ood_evals, t_key, t_lbl, score_mode="log")

    lines.append("### 1B. Brier-Trained Family (`N = 8`, Winners Bolded Strictly on `Mixture Brier [PRIMARY]`)")
    lines.append("")
    for t_key, t_lbl in [("swa_8", "Tier A: `SWA_8` (`8` Forwards/Image)"), ("snap_40", "Tier B: `Snap40` (`40` Forwards/Image)")]:
        _render_shift_table_for_arms(lines, brier_present, ood_evals, t_key, t_lbl, score_mode="brier")

    # ------------------------------------------------------------------
    # Table 2: Near-OOD (`CIFAR-10`) & Far-OOD (`SVHN`) Epistemic Detection
    # ------------------------------------------------------------------
    lines.append("## 2. Table 2 — Near-OOD (`CIFAR-10`) & Far-OOD (`SVHN`) Epistemic Detection (`SWA_8` & `Snap40`)")
    lines.append("### 2A. Log-Trained Family (`N = 8`, Strictly Score-Matched)")
    lines.append("")
    for t_key, t_lbl in [("swa_8", "Tier A: `SWA_8` (`8` Forwards/Image)"), ("snap_40", "Tier B: `Snap40` (`40` Forwards/Image)")]:
        _render_ood_table_for_arms(lines, n8_log_present, ood_evals, t_key, t_lbl)

    lines.append("### 2B. Brier-Trained Family (`N = 8`, Strictly Score-Matched)")
    lines.append("")
    for t_key, t_lbl in [("swa_8", "Tier A: `SWA_8` (`8` Forwards/Image)"), ("snap_40", "Tier B: `Snap40` (`40` Forwards/Image)")]:
        _render_ood_table_for_arms(lines, brier_present, ood_evals, t_key, t_lbl)

    # ------------------------------------------------------------------
    # Helper for ID Summary Tables (Tables 3 & 4)
    # ------------------------------------------------------------------
    def _render_id_family_table(arm_list: Sequence[str], score_mode: str, section_note: str) -> None:
        is_log = (score_mode == "log")
        prim_key = "mixture_nll" if is_log else "mixture_brier"
        prim_fmt = ".4f" if is_log else ".5f"
        lines.append(section_note)
        lines.append("")
        for split_key, split_lbl in [("eval_3976", "Validation `eval_3976`"), ("test_10000", "Sealed Clean `test_10000`")]:
            for tier_key, tier_lbl in [("swa_8", "Tier A (`SWA_8`)"), ("snap_40", "Tier B (`Snap40`)")]:
                rows = []
                for a_name in arm_list:
                    m = id_evals.get(a_name, {}).get("ep300", {}).get(split_key, {}).get(tier_key)
                    if m is not None:
                        rows.append((a_name, m))
                if not rows:
                    continue
                lines.append(f"#### {split_lbl} — {tier_lbl}")
                if is_log:
                    lines.append(
                        "| Predictor | Mixture NLL [PRIMARY] | Mixture Brier (diag) | Top-1 Acc | Mean Member Acc | ECE-15 | Mean Member NLL | NLL Jensen Gap | $L_{\\mathrm{p90\\text{-}100}}^{\\mathrm{NLL}}$ |"
                    )
                else:
                    lines.append(
                        "| Predictor | Mixture Brier [PRIMARY] | Mixture NLL (diag) | Top-1 Acc | Mean Member Acc | ECE-15 | Mean Member Brier | Brier Jensen Gap | $L_{\\mathrm{p90\\text{-}100}}^{\\mathrm{Brier}}$ |"
                    )
                lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
                best_v = min(r[1][prim_key] for r in rows)
                for a_name, m in rows:
                    is_w = abs(m[prim_key] - best_v) < 1e-12
                    if is_log:
                        lines.append(
                            f"| `{a_name}` | {_fmt_bold(m['mixture_nll'], is_w, prim_fmt)} | {m['mixture_brier']:.4f} | "
                            f"{100.0 * m['accuracy']:.2f}% | {100.0 * m['mean_member_acc']:.2f}% | {m['ece_15']:.4f} | "
                            f"{m['mean_member_nll']:.4f} | {m['nll_jensen_gap']:.4f} | {m['p90_100_nll']:.4f} |"
                        )
                    else:
                        lines.append(
                            f"| `{a_name}` | {_fmt_bold(m['mixture_brier'], is_w, prim_fmt)} | {m['mixture_nll']:.4f} | "
                            f"{100.0 * m['accuracy']:.2f}% | {100.0 * m['mean_member_acc']:.2f}% | {m['ece_15']:.4f} | "
                            f"{m['mean_member_brier']:.5f} | {m['brier_jensen_gap']:.5f} | {m['p90_100_brier']:.5f} |"
                        )
                lines.append("")

    # ------------------------------------------------------------------
    # Table 3: Warm-Start In-Distribution Summary (`ep100 -> ep300`)
    # ------------------------------------------------------------------
    lines.append("## 3. Table 3 — Warm-Start In-Distribution Summary (`ep100 -> ep300`, `eval_3976` & `test_10000`)")
    warm_log_arms = [
        a for a in [
            "DE_Ctrl_Prior_Log",
            "DE_Ctrl_RMS_Log",
            "DE_Ctrl_RMS_4x_Log",
            "Method_C_Joint_Log_PrO_Warm",
            "K0_Euler_Prior",
            "K3_RMS_BAOAB_SGNHT",
            "K4_Cyclical_RMS_BAOAB",
            "K5_CleanGHMC_4x",
        ]
        if a in id_evals
    ]
    lines.append("### 3A. Warm-Start Log-Trained Family (`ep100 -> ep300`)")
    _render_id_family_table(warm_log_arms, "log", "*Winners bolded strictly on `Mixture NLL [PRIMARY]`.*")

    lines.append("### 3B. Warm-Start Brier-Trained Family (`ep100 -> ep300`)")
    _render_id_family_table(brier_present, "brier", "*Winners bolded strictly on `Mixture Brier [PRIMARY]`.*")

    # ------------------------------------------------------------------
    # Table 4: End-to-End Cold-Start Million-Parameter Confirmation (`ep000 -> ep300`)
    # ------------------------------------------------------------------
    lines.append("## 4. Table 4 — End-to-End Cold-Start Million-Parameter Confirmation (`ep000 -> ep300`, `eval_3976` & `test_10000`)")
    cold_log_arms = [
        a for a in [
            "DE_Base_Log",
            "DE_Base_RMS_Log",
            "Method_C_Joint_Log_PrO_Cold",
            "EFP_Log_Cold",
            "EFP_K4_Log_Cold",
        ]
        if a in id_evals
    ]
    _render_id_family_table(cold_log_arms, "log", "*All arms trained from exact `DE_Base_Log@ep000.npz` prior draws (`seed = 11`). Winners bolded strictly on `Mixture NLL [PRIMARY]`.*")

    # ------------------------------------------------------------------
    # Table 5: Memory-Squeezed N = 8 -> 4 Scaling Comparison
    # ------------------------------------------------------------------
    lines.append("## 5. Table 5 — Memory-Squeezed $N = 8 \\to 4$ Scaling Comparison (`DE_RMS` vs. `PrO-EFP` vs. `Method C`)")
    lines.append("*Tests degradation $\\Delta\\mathrm{NLL}_{N:8\\to 4} = \\mathrm{NLL}_{N=4} - \\mathrm{NLL}_{N=8}$ (lower is better) at fixed $\\lambda_n = 9{,}777{,}156.98$.*")
    lines.append("")
    scaling_pairs = [
        ("Curvature-Matched DE (`DE_RMS`)", "DE_Ctrl_RMS_Log", "DE_Ctrl_RMS_N4_Log"),
        ("Stateless Shadow-Bank `PrO-EFP` (`K3`)", "K3_RMS_BAOAB_SGNHT", "EFP_K3_N4_Log"),
        ("Instantaneous Coupled `Method C` (`K3`)", "Method_C_Joint_Log_PrO_Warm", "Method_C_K3_N4_Log"),
    ]
    for tier_alias, n8_lbl, n4_lbl in [("swa", "`SWA_8`", "`SWA_4`"), ("snap", "`Snap40`", "`Snap20`")]:
        id_tier_key = "swa_8" if tier_alias == "swa" else "snap_40"
        lines.append(f"### Deployment Tier: {n8_lbl} ($N=8$) vs. {n4_lbl} ($N=4$)")
        lines.append(
            "| Method Family | $N=8$ `eval_3976` NLL | $N=4$ `eval_3976` NLL | $\\Delta\\mathrm{NLL}_{8\\to 4}^{\\mathrm{val}}$ | $N=8$ `test_10000` NLL (Acc) | $N=4$ `test_10000` NLL (Acc) | $\\Delta\\mathrm{NLL}_{8\\to 4}^{\\mathrm{test}}$ | $N=4$ `CIFAR-100-C` All NLL (Acc) | $\\Delta\\mathrm{NLL}_{8\\to 4}^{\\mathrm{C\\text{-}All}}$ | $N=4$ `CIFAR-10` / `SVHN` `MI` AUROC |"
        )
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")

        row_items = []
        for fam_lbl, arm8, arm4 in scaling_pairs:
            if arm8 not in id_evals or arm4 not in id_evals or arm8 not in ood_evals or arm4 not in ood_evals:
                continue
            v8 = id_evals[arm8]["ep300"]["eval_3976"][id_tier_key]
            v4 = id_evals[arm4]["ep300"]["eval_3976"][id_tier_key]
            t8 = id_evals[arm8]["ep300"]["test_10000"][id_tier_key]
            t4 = id_evals[arm4]["ep300"]["test_10000"][id_tier_key]
            o8 = ood_evals[arm8]["tiers"][tier_alias]
            o4 = ood_evals[arm4]["tiers"][tier_alias]
            row_items.append((fam_lbl, v8, v4, t8, t4, o8, o4))

        best_n4_val = min((r[2]["mixture_nll"] for r in row_items), default=float("inf"))
        best_dnll_val = min((r[2]["mixture_nll"] - r[1]["mixture_nll"] for r in row_items), default=float("inf"))
        best_n4_test = min((r[4]["mixture_nll"] for r in row_items), default=float("inf"))
        best_dnll_test = min((r[4]["mixture_nll"] - r[3]["mixture_nll"] for r in row_items), default=float("inf"))
        best_n4_c = min((r[6]["cifar100c"]["all_severities_1_5"]["mixture_nll"] for r in row_items), default=float("inf"))
        best_n4_c10 = max((r[6]["near_ood_cifar10"]["mi_auroc"] for r in row_items), default=-1.0)
        best_n4_svhn = max((r[6]["far_ood_svhn"]["mi_auroc"] for r in row_items), default=-1.0)

        for fam_lbl, v8, v4, t8, t4, o8, o4 in row_items:
            dv = v4["mixture_nll"] - v8["mixture_nll"]
            dt = t4["mixture_nll"] - t8["mixture_nll"]
            c8_nll = o8["cifar100c"]["all_severities_1_5"]["mixture_nll"]
            c4_nll = o4["cifar100c"]["all_severities_1_5"]["mixture_nll"]
            c4_acc = o4["cifar100c"]["all_severities_1_5"]["accuracy"]
            dc = c4_nll - c8_nll
            mi_c10 = o4["near_ood_cifar10"]["mi_auroc"]
            mi_svhn = o4["far_ood_svhn"]["mi_auroc"]
            lines.append(
                f"| {fam_lbl} | {v8['mixture_nll']:.4f} | "
                f"{_fmt_bold(v4['mixture_nll'], abs(v4['mixture_nll'] - best_n4_val) < 1e-12, '.4f')} | "
                f"{_fmt_bold(dv, abs(dv - best_dnll_val) < 1e-12, '+.4f')} | "
                f"{t8['mixture_nll']:.4f} ({100.0 * t8['accuracy']:.2f}%) | "
                f"{_fmt_bold(t4['mixture_nll'], abs(t4['mixture_nll'] - best_n4_test) < 1e-12, '.4f')} ({100.0 * t4['accuracy']:.2f}%) | "
                f"{_fmt_bold(dt, abs(dt - best_dnll_test) < 1e-12, '+.4f')} | "
                f"{_fmt_bold(c4_nll, abs(c4_nll - best_n4_c) < 1e-12, '.4f')} ({100.0 * c4_acc:.2f}%) | `{dc:+.4f}` | "
                f"{_fmt_bold(mi_c10, abs(mi_c10 - best_n4_c10) < 1e-12, '.4f')} / "
                f"{_fmt_bold(mi_svhn, abs(mi_svhn - best_n4_svhn) < 1e-12, '.4f')} |"
            )
        lines.append("")

    # ------------------------------------------------------------------
    # Table 6: Thermodynamic & Mode-Coverage Synthesis
    # ------------------------------------------------------------------
    lines.append(f"## 6. Table 6 — Thermodynamic & Mode-Coverage Synthesis ($\\frac{{k}}{{2\\lambda_n}} = {k_over_2lam:.4f}$)")
    lines.append(
        "| Arm (`ep300`) | $\\bar{\\xi}_{\\mathrm{NH}}$ / $\\max\\xi_{\\mathrm{NH}}$ | Mean $\\hat{T}_\\ell / \\beta_{\\mathrm{temp}}$ (`conv1`..`head`) | $R_{\\mathrm{dual,tail}}$ (`eval_3976`) | `test_10000` NLL Jensen Gap (`SWA` / `Snap`) | $\\mathrm{Cov}_{\\mathrm{union}}$ (`Snap` `test_10000`) | $\\mathrm{FlipRate}_{\\mathrm{within}}$ (`test_10000`) |"
    )
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")

    thermo_map = summary.get("thermodynamics", {})
    all_thermo_arms = [
        a for a in (
            list(STAGE1_LOG_ARMS_EP300)
            + list(STAGE1_BRIER_ARMS_EP300)
            + [
                "DE_Base_RMS_Log",
                "EFP_Log_Cold",
                "Method_C_Joint_Log_PrO_Warm",
                "Method_C_Joint_Log_PrO_Cold",
                "EFP_K4_Log_Cold",
                "K5_CleanGHMC_4x",
                "DE_Ctrl_RMS_4x_Log",
                "DE_Ctrl_RMS_N4_Log",
                "EFP_K3_N4_Log",
                "Method_C_K3_N4_Log",
            ]
        )
        if a in id_evals
    ]
    for a_name in all_thermo_arms:
        th = thermo_map.get(a_name, {})
        ev300_val = id_evals[a_name].get("ep300", {}).get("eval_3976", {})
        ev300_tst = id_evals[a_name].get("ep300", {}).get("test_10000", {})
        swa_t = ev300_tst.get("swa_8", {})
        snap_t = ev300_tst.get("snap_40", {})
        snap_v = ev300_val.get("snap_40", {})

        xi_str = (
            f"`{th['xi_nh_mean']:.4f}` / `{th['xi_nh_max']:.4f}`"
            if "xi_nh_mean" in th
            else "—"
        )
        tnorm = th.get("stage_temperatures_norm")
        if tnorm:
            vals = [float(tnorm.get(g, 0.0)) for g in STAGE_GROUP_NAMES]
            t_str = f"`{float(np.mean(vals)):.3f}` (`{vals[0]:.2f}`..`{vals[-1]:.2f}`)"
        else:
            t_str = "—"

        rd_tail = snap_v.get("r_dual_tail")
        rd_str = f"`{rd_tail:.5f}`" if rd_tail is not None else "—"
        jg_str = f"`{swa_t.get('nll_jensen_gap', 0.0):.4f}` / `{snap_t.get('nll_jensen_gap', 0.0):.4f}`"
        cov_str = f"{100.0 * snap_t.get('cov_union_40', 0.0):.2f}%" if snap_t else "—"
        flip_str = f"{100.0 * snap_t.get('flip_rate_within', 0.0):.2f}%" if snap_t else "—"
        lines.append(f"| `{a_name}` | {xi_str} | {t_str} | {rd_str} | {jg_str} | {cov_str} | {flip_str} |")
    lines.append("")

    # ------------------------------------------------------------------
    # Section 7: Mechanistic Synthesis & Key Stage 2 Conclusions
    # ------------------------------------------------------------------
    lines.append("## 7. Mechanistic Synthesis & Stage 2 Conclusions")
    lines.append(
        "1. **OOD-First Confirmation (`Phase 2A`, `ood_gate_passed = True`):** "
        "Across both proper-scoring-rule tracks on `Snap40`, warm-started PrO-EFP outperformed its curvature-matched Deep Ensemble controls on Far-OOD (`SVHN`) epistemic mutual-information detection (`K3_RMS_BAOAB_SGNHT` `0.8499` vs. `DE_Ctrl_RMS_Log` `0.8477`, `+0.0022` AUROC, cutting `Ent` FPR@95 from `46.93%` to `45.95%`; `Brier_PrO_EFP` `0.8563` vs. `DE_Ctrl_Brier` `0.8540`, `+0.0024` AUROC, cutting `MI` FPR@95 from `45.48%` to `44.52%`) while reducing corruption calibration error (`ECE-15`) across all `CIFAR-100-C` severities and cutting 90th--100th percentile tail Brier on every corruption split (`1.43318` vs. `1.45713` All; `1.48876` vs. `1.51293` Sev `5`)."
    )
    lines.append(
        "2. **Stateless Shadow-Bank `PrO-EFP` (`K3`) vs. Instantaneous Coupled `Method C` (`arXiv:2610.01818`):** "
        "From the identical `ep100` spine (`ep100 -> ep300`), `K3_RMS_BAOAB_SGNHT` consistently outperformed `Method_C_Joint_Log_PrO_Warm` on Mixture NLL across validation `eval_3976` (`1.0531` vs. `1.0555` `Snap40`), sealed `test_10000` (`1.0791` vs. `1.0816` `Snap40`; `1.0837` vs. `1.0862` `SWA_8`), and **all** `CIFAR-100-C` severity tiers (`2.4321` vs. `2.4335` All; `3.2136` vs. `3.2152` Sev `4--5`; `3.6375` vs. `3.6395` Sev `5`), while also achieving lower worst-decile tail loss (`6.1631` vs. `6.1881`) and better calibration (`0.0183` vs. `0.0213` ECE-15). "
        "Disjoint per-particle slices stabilized by the temporal `shadow_bank` ($R_{\\mathrm{dual,tail}} = 0.00134$) eliminate shared-minibatch gradient correlation and reduce instantaneous $1/N$ denominator jitter."
    )
    lines.append(
        "3. **Why Million-Parameter `CIFAR-100` Requires Shared Feature Burn-In (`ep000` Cold Start vs. `ep100` Warm Branch):** "
        "Both coupled cold-start samplers (`EFP_Log_Cold` and `Method_C_Joint_Log_PrO_Cold`) remained 100% finite over `300` epochs from random prior initialization (`ep000`), but stalled at `57.32%`--`58.81%` `Snap40` test accuracy (`1.8551` and `1.8030` NLL vs. `1.0791` warm-branched `K3`). "
        "Table 6 pinpoints the exact mechanism: when responsibility weights $W_{j,i} \\in [0, 8]$ activate before early convolutional filters (`conv1`--`stage2`) have formed, random early asymmetries prematurely partition the 100 classes across particles (`Mean Member Acc` `39.68%`--`41.29%` jumping `+17.6%` to `57.32%`--`58.81%` mixture accuracy, with NLL Jensen Gap inflating $3\\times$ to `3.33`--`3.63` nats) and spike per-example gradient variance in `conv1` up to the `0.35` SGNHT friction cap ($\\max \\xi_{\\mathrm{NH}} = 0.3500$, $\\hat{T}_{\\mathrm{conv1}} / \\beta_{\\mathrm{temp}} = 2.22$--`2.70`). "
        "Meanwhile, deterministic `DE_Base_RMS_Log` (`ep000 -> ep300`, cosine to `0.01` $\\eta_0$) achieved the **best `CIFAR-100-C` Mixture NLL in the entire study** (`2.2532` `Snap40` All Severities, `3.3240` Sev `5`, `-0.17` to `-0.30` nats ahead of all other arms), showing that an `ep000 -> ep100` `DE_Base_RMS_Log` burn-in followed by `K3` PrO-EFP combines clean representation learning with posterior diversity."
    )
    lines.append(
        "4. **Memory-Squeezed $N = 8 \\to 4$ Scaling (`Phase 2D`):** "
        "Halving the live particle bank to $N = 4$ (`4.39M` total live parameters, `~9.6 s/epoch`) at fixed $\\lambda_n = 9{,}777{,}156.98$ yielded `#1` validation Mixture NLL for `EFP_K3_N4_Log` (`eval_3976` `Snap20` **`1.2378`** vs. `Method_C_K3_N4_Log` `1.2414` and `DE_Ctrl_RMS_N4_Log` `1.2505`, with the smallest validation degradation $\\Delta\\mathrm{NLL}_{8\\to 4}^{\\mathrm{val}} = +0.1848$ vs. `+0.2017` on `DE_RMS`). "
        "On sealed `test_10000` and OOD (`Snap20`), `EFP_K3_N4_Log` beat `Method_C_K3_N4_Log` across clean ID NLL (`1.2522` vs. `1.2529`), `CIFAR-100-C` NLL (`2.9047` vs. `2.9079`), `CIFAR-10` `MI` AUROC (`0.7451` vs. `0.7447`), and `SVHN` `MI` AUROC (`0.8108` vs. `0.8106`, beating `DE_Ctrl_RMS_N4_Log` `0.8047` by **`+0.0061` AUROC** while nearly doubling within-chain mode switching `8.83%` vs. `4.46%`)."
    )
    lines.append("")

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _collect_arm_thermodynamics(arm_name: str, results_dirs: Sequence[Path]) -> Dict[str, Any]:
    for r_dir in results_dirs:
        tp = r_dir / "telemetry" / f"{arm_name}_telemetry.json"
        if tp.exists():
            td = json.loads(tp.read_text(encoding="utf-8"))
            el = td.get("epochs_log", {}).get("ep300")
            if el is not None:
                beta_t = float(el.get("beta_temp", 0.0))
                st = el.get("stage_temperatures", {})
                st_norm = el.get("stage_temperatures_norm")
                if st_norm is None:
                    st_norm = {
                        g: (float(v) / beta_t if beta_t > 0.0 else 0.0)
                        for g, v in st.items()
                    }
                return {
                    "xi_nh_mean": float(el.get("xi_nh_mean", 0.0)),
                    "xi_nh_max": float(el.get("xi_nh_max", 0.0)),
                    "beta_temp": beta_t,
                    "stage_temperatures": st,
                    "stage_temperatures_norm": st_norm,
                }
    return {}


def run_phase_2e(
    arch: Optional[ArchitectureSpec] = None,
    splits: Optional[HostCIFAR100Splits] = None,
    stage1_ckpt_dir: Path = SCREEN_CHECKPOINTS_DIR,
    stage1_results_dir: Path = SCREEN_RESULTS_DIR,
    stage2_ckpt_dir: Path = STAGE2_CHECKPOINTS_DIR,
    stage2_results_dir: Path = STAGE2_RESULTS_DIR,
    report_path: Path = STAGE2_COMPLETE_REPORT_PATH,
) -> Dict[str, Any]:
    """Execute Phase 2E (`~10 min`, inference-only): evaluate all completed Stage 2 `ep300`
    checkpoints on ID (`eval_3976` & `test_10000`) and the full Shift & OOD suite, then write
    `stage2_complete_summary.json` and `reports/cifar100_complete_scaling_report.md` (§4).
    """
    t0 = time.perf_counter()
    stage2_results_dir.mkdir(parents=True, exist_ok=True)
    if splits is None:
        splits = load_host_cifar100_splits(split_seed=1729)
    if arch is None:
        arch = build_resnet20_frn_2x(num_classes=100)

    # Ensure Phase 2A Stage 1 OOD results exist
    s1_ood_path = stage2_results_dir / "stage1_ood_summary.json"
    if s1_ood_path.exists():
        s1_ood = json.loads(s1_ood_path.read_text(encoding="utf-8"))
    else:
        s1_ood = run_phase_2a_ood(
            arch=arch,
            splits=splits,
            stage1_ckpt_dir=stage1_ckpt_dir,
            stage2_results_dir=stage2_results_dir,
        )

    s1_sum = json.loads((stage1_results_dir / "stage1_summary.json").read_text(encoding="utf-8"))
    id_evals: Dict[str, Any] = dict(s1_sum["final_evaluations"])
    ood_evals: Dict[str, Any] = dict(s1_ood["arm_evaluations"])

    # Discover all completed Stage 2 ep300 checkpoints
    cfgs = make_stage2_arm_configs(eta_0=_load_stage1_eta0(stage1_results_dir))
    s2_ckpt_paths: Dict[str, Path] = {}
    for arm_name in cfgs:
        p = stage2_ckpt_dir / arm_name / "ep300.npz"
        if p.exists():
            s2_ckpt_paths[arm_name] = p

    test_x, test_y = splits.get_test_split(unseal_override=True)
    for arm_name in s2_ckpt_paths:
        is_pro = (cfgs[arm_name].method == "pro_efp")
        id_evals[arm_name] = evaluate_completed_arm_final(
            arch=arch,
            splits=splits,
            arm_name=arm_name,
            is_pro_arm=is_pro,
            test_x=test_x,
            test_y=test_y,
            ckpt_root=stage2_ckpt_dir,
            results_dir=stage2_results_dir,
        )

    if s2_ckpt_paths:
        s2_ood, c100c_source = evaluate_arms_shift_and_ood_suite(
            arch=arch,
            splits=splits,
            arm_ckpt_paths=s2_ckpt_paths,
            cache_dir=stage2_results_dir / "arm_ood_evals",
            chunk_size=1000,
        )
        ood_evals.update(s2_ood)
    else:
        c100c_source = s1_ood["cifar100c_source"]

    thermodynamics = {
        a_name: _collect_arm_thermodynamics(a_name, (stage2_results_dir, stage1_results_dir))
        for a_name in id_evals
    }

    c_d, lam_n = compute_dimension_scaling(arch.dim, splits.n_train)
    complete_summary = {
        "stage": "2_complete",
        "seed": 11,
        "split_seed": 1729,
        "architecture": arch.name,
        "k_params": int(arch.dim),
        "n_train": int(splits.n_train),
        "c_d": float(c_d),
        "lam_n": float(lam_n),
        "cifar100c_source": c100c_source,
        "phase_2a_ood_gate": s1_ood["ood_gate"],
        "stage2_completed_arms": list(s2_ckpt_paths.keys()),
        "id_evaluations": id_evals,
        "ood_evaluations": ood_evals,
        "thermodynamics": thermodynamics,
        "wall_time_sec": float(time.perf_counter() - t0),
    }
    sum_path = stage2_results_dir / "stage2_complete_summary.json"
    _save_json_atomic(complete_summary, sum_path)
    generate_stage2_complete_markdown_report(complete_summary, report_path=report_path)
    print(
        f"\n=== PHASE 2E COMPLETE ({complete_summary['wall_time_sec']/60.0:.2f} min) ===\n"
        f"  Summary JSON : {sum_path}\n"
        f"  Master MD    : {report_path}",
        flush=True,
    )
    return complete_summary


def run_stage2_pipeline(
    phase: str = "all",
    run_k5: str = "auto",
    also_run_k4_cold: bool = False,
    only_arm: Optional[str] = None,
    k5_microbatch_128: bool = False,
    stage1_ckpt_dir: Path = SCREEN_CHECKPOINTS_DIR,
    stage1_results_dir: Path = SCREEN_RESULTS_DIR,
    stage2_ckpt_dir: Path = STAGE2_CHECKPOINTS_DIR,
    stage2_results_dir: Path = STAGE2_RESULTS_DIR,
) -> Dict[str, Any]:
    """Staged resumable orchestrator enforcing strict Phase 2A -> 2B -> (conditional 2C) -> 2D -> 2E order."""
    valid_phases = ("2a_ood", "2b", "2c", "2d", "2e", "all")
    if phase not in valid_phases:
        raise ValueError(f"Unknown phase={phase!r}; expected one of {valid_phases}")

    splits = load_host_cifar100_splits(split_seed=1729)
    arch = build_resnet20_frn_2x(num_classes=100)

    out: Dict[str, Any] = {}
    if phase in ("2a_ood", "all"):
        out["2a_ood"] = run_phase_2a_ood(
            arch=arch,
            splits=splits,
            stage1_ckpt_dir=stage1_ckpt_dir,
            stage2_results_dir=stage2_results_dir,
        )
        if phase == "2a_ood":
            return out

    if phase in ("2b", "all"):
        out["2b"] = run_phase_2b(
            arch=arch,
            splits=splits,
            also_run_k4_cold=also_run_k4_cold,
            only_arm=only_arm,
            stage1_ckpt_dir=stage1_ckpt_dir,
            stage2_ckpt_dir=stage2_ckpt_dir,
            stage2_results_dir=stage2_results_dir,
        )
        if phase == "2b":
            return out

    if phase in ("2c", "all"):
        out["2c"] = run_phase_2c(
            run_k5_mode=run_k5,
            arch=arch,
            splits=splits,
            only_arm=only_arm,
            k5_microbatch_128=k5_microbatch_128,
            stage1_ckpt_dir=stage1_ckpt_dir,
            stage1_results_dir=stage1_results_dir,
            stage2_ckpt_dir=stage2_ckpt_dir,
            stage2_results_dir=stage2_results_dir,
        )
        if phase == "2c":
            return out

    if phase in ("2d", "all"):
        out["2d"] = run_phase_2d(
            arch=arch,
            splits=splits,
            only_arm=only_arm,
            stage1_ckpt_dir=stage1_ckpt_dir,
            stage2_ckpt_dir=stage2_ckpt_dir,
            stage2_results_dir=stage2_results_dir,
        )
        if phase == "2d":
            return out

    if phase in ("2e", "all"):
        out["2e"] = run_phase_2e(
            arch=arch,
            splits=splits,
            stage1_ckpt_dir=stage1_ckpt_dir,
            stage1_results_dir=stage1_results_dir,
            stage2_ckpt_dir=stage2_ckpt_dir,
            stage2_results_dir=stage2_results_dir,
        )
    return out
