"""Pure PrO-EFP (`force_mode = "standard"`) & Out-of-Distribution (OOD) Evaluation Suite
across FashionMNIST, 4-Domain Heterogeneous FashionMNIST, and CIFAR-10 ResNet-20-FRN.

Implements the complete experimental plan in:
  `markdowns/minibatch_efp_for_neural_network_pro_posteriors_pure_pro_ood_plan.md`

Key non-negotiable properties:
  1. 100% Pure PrO objective (`force_mode = "standard"` for Log-Score PrO-EFP and unmodified
     Brier first variation for Brier PrO-EFP; zero `deficit_recruiting`).
  2. Strictly table-free O(1)-in-n two-stream shadow-bank architecture (zero length-n arrays).
  3. Equal inference cost: all evaluated predictors deploy a single bank of N = 8 networks.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import tarfile
import time
from typing import Any, Dict, List, Optional, Tuple

import pro_efp.config  # noqa: F401
import jax
import jax.numpy as jnp
import numpy as np
from scipy.ndimage import rotate as ndimage_rotate

from pro_efp.nn.architectures import (
    ArchitectureSpec,
    build_head_noise_mask,
    build_prior_variance_preconditioner,
    build_tier0_fmnist_cnn,
    build_tier1_resnet20_frn,
)
from pro_efp.nn.core import (
    apply_birth_death_cloning,
    compute_b_factor,
    compute_stein_repulsion_loss,
    raw_labelled_log_probs_from_logits,
    update_particle_energy_ema_on_bz,
    v7_particle_data_loss_from_logits,
    v7_sghmc_step_vector,
)
from pro_efp.nn.data import (
    CIFAR10C_CORRUPTIONS,
    DATA_ROOT,
    FMNIST_URLS,
    HeterogeneousFashionMNISTSplits,
    HostArrayBatchSource,
    HostFashionMNISTSplits,
    NNDataset,
    TwoStreamBatchLoader,
    _download_with_fallback,
    _read_idx_images,
    _read_idx_labels,
    load_cifar10,
    load_cifar100_test,
    load_fmnist_heterogeneous_splits,
    load_host_fashion_mnist_splits,
    load_svhn_test,
)
from pro_efp.nn.followup_v7 import (
    FINAL_EXP_SNAPSHOTS_DIR,
    FOLLOWUP_V7_SNAPSHOTS_DIR,
    PROJECT_ROOT,
    TWO_STREAM_SNAPSHOTS_DIR,
    V7Config,
    V7Trainer,
    _evaluate_f3_benchmark_bank,
    _run_method_a_de_f3,
    _save_json_atomic,
    _summarize_domain_specialization,
    _train_or_load_warm_de_baselines_for_seed,
    compute_gain_harm_against_d0,
    evaluate_bank_panel_detailed,
)
from pro_efp.nn.metrics import (
    compute_auroc_ood_positive,
    compute_classification_metrics,
    compute_entropy_and_mi,
)


PURE_PRO_OOD_SNAPSHOTS_DIR = PROJECT_ROOT / "snapshots" / "nn" / "pure_pro_ood"
PURE_PRO_OOD_RESULTS_DIR = PROJECT_ROOT / "results" / "nn" / "pure_pro_ood"
PURE_PRO_OOD_FIGURES_DIR = PROJECT_ROOT / "figures" / "nn" / "pure_pro_ood"
REPORTS_DIR = PROJECT_ROOT / "reports"

MNIST_TEST_URLS = {
    "test_images": [
        "https://storage.googleapis.com/cvdf-datasets/mnist/t10k-images-idx3-ubyte.gz",
    ],
    "test_labels": [
        "https://storage.googleapis.com/cvdf-datasets/mnist/t10k-labels-idx1-ubyte.gz",
    ],
}

KMNIST_TEST_URLS = {
    "test_images": [
        "http://codh.rois.ac.jp/kmnist/dataset/kmnist/t10k-images-idx3-ubyte.gz",
    ],
    "test_labels": [
        "http://codh.rois.ac.jp/kmnist/dataset/kmnist/t10k-labels-idx1-ubyte.gz",
    ],
}


def _mean_std_dict(vals: List[float]) -> Dict[str, Any]:
    arr = np.asarray(vals, dtype=np.float64)
    ddof = 1 if arr.size > 1 else 0
    return {
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr, ddof=ddof)),
        "values": [float(v) for v in arr],
    }


# ---------------------------------------------------------------------------
# OOD Metrics & Dataset Builders (§3.1, §3.2, §4.2)
# ---------------------------------------------------------------------------

def compute_fpr_at_tpr95_ood_positive(id_scores: np.ndarray, ood_scores: np.ndarray) -> float:
    """Compute False Positive Rate (fraction of ID examples above threshold) when True Positive Rate
    (fraction of OOD examples above threshold) is 95% (§3.2).
    Higher score indicates higher uncertainty (more likely OOD).
    """
    s_id = np.asarray(id_scores, dtype=np.float64).ravel()
    s_ood = np.asarray(ood_scores, dtype=np.float64).ravel()
    # Threshold tau such that 95% of OOD examples have score >= tau (i.e. 5th percentile of OOD scores)
    tau = float(np.quantile(s_ood, 0.05))
    fpr = float(np.mean(s_id >= tau))
    return fpr


def predict_bank_probs_and_members(
    arch: ArchitectureSpec,
    bank: np.ndarray | jnp.ndarray,
    images: np.ndarray | jnp.ndarray,
    chunk_size: int = 512,
) -> Tuple[np.ndarray, np.ndarray]:
    """Evaluate mixture probabilities p_bar of shape (M, K) and member probabilities of shape (N, M, K)
    in float64 using chunked forward passes.
    """
    bank_jnp = jnp.asarray(bank, dtype=jnp.float32)
    n_particles = int(bank_jnp.shape[0])
    total_m = int(images.shape[0])
    eff_chunk = min(chunk_size, 256) if arch.dim > 100_000 else chunk_size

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

    p_mix_list = []
    p_mem_list = []
    for start in range(0, total_m, eff_chunk):
        end = min(start + eff_chunk, total_m)
        x_c = jnp.asarray(images[start:end], dtype=jnp.float32)
        logits_c = np.asarray(_eval_logits(bank_jnp, x_c), dtype=np.float64)  # (N, B, K)
        logits_max = np.max(logits_c, axis=-1, keepdims=True)
        shifted = logits_c - logits_max
        probs_c = np.exp(shifted)
        probs_c /= np.sum(probs_c, axis=-1, keepdims=True)
        p_mix_c = np.mean(probs_c, axis=0)
        p_mix_c /= np.sum(p_mix_c, axis=-1, keepdims=True)
        p_mix_list.append(p_mix_c)
        p_mem_list.append(probs_c)

    p_mix_all = np.concatenate(p_mix_list, axis=0)   # (M, K)
    p_mem_all = np.concatenate(p_mem_list, axis=1)   # (N, M, K)
    return p_mix_all, p_mem_all


def evaluate_semantic_ood_pair(
    id_p_mix: np.ndarray,
    id_p_mem: np.ndarray,
    ood_p_mix: np.ndarray,
    ood_p_mem: np.ndarray,
) -> Dict[str, float]:
    """Compute all §3.2 semantic OOD metrics between ID predictions and OOD predictions:
      - ood_mean_confidence: E[max_c bar_p(c | x)] on OOD
      - id_mean_confidence: E[max_c bar_p(c | x)] on ID
      - ood_mean_entropy: E[H[bar_p(x)]] on OOD
      - id_mean_entropy: E[H[bar_p(x)]] on ID
      - ood_mean_mi: E[MI(x)] on OOD
      - id_mean_mi: E[MI(x)] on ID
      - auroc_entropy: AUROC using H[bar_p(x)]
      - auroc_mi: AUROC using MI(x)
      - fpr95_entropy: FPR@95 using H[bar_p(x)]
      - fpr95_mi: FPR@95 using MI(x)
    """
    ent_id, mi_id = compute_entropy_and_mi(id_p_mix, id_p_mem)
    ent_ood, mi_ood = compute_entropy_and_mi(ood_p_mix, ood_p_mem)
    conf_id = np.max(id_p_mix, axis=-1)
    conf_ood = np.max(ood_p_mix, axis=-1)

    return {
        "id_mean_confidence": float(np.mean(conf_id)),
        "ood_mean_confidence": float(np.mean(conf_ood)),
        "id_mean_entropy": float(np.mean(ent_id)),
        "ood_mean_entropy": float(np.mean(ent_ood)),
        "id_mean_mi": float(np.mean(mi_id)),
        "ood_mean_mi": float(np.mean(mi_ood)),
        "auroc_entropy": float(compute_auroc_ood_positive(ent_id, ent_ood)),
        "auroc_mi": float(compute_auroc_ood_positive(mi_id, mi_ood)),
        "fpr95_entropy": float(compute_fpr_at_tpr95_ood_positive(ent_id, ent_ood)),
        "fpr95_mi": float(compute_fpr_at_tpr95_ood_positive(mi_id, mi_ood)),
    }


def load_mnist_and_kmnist_ood_test(
    fmnist_mean: float,
    fmnist_std: float,
    data_dir: Path = DATA_ROOT,
) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """Load MNIST (10,000 test) and KMNIST (10,000 test) normalized by the exact FashionMNIST
    training mean and standard deviation (§3.2).
    """
    mnist_dir = data_dir / "mnist"
    m_img_path = _download_with_fallback(MNIST_TEST_URLS["test_images"], mnist_dir / "t10k-images-idx3-ubyte.gz")
    m_lbl_path = _download_with_fallback(MNIST_TEST_URLS["test_labels"], mnist_dir / "t10k-labels-idx1-ubyte.gz")
    mnist_x_01 = _read_idx_images(m_img_path).astype(np.float32) / 255.0
    mnist_y = _read_idx_labels(m_lbl_path).astype(np.int32)
    mnist_x = ((mnist_x_01 - float(fmnist_mean)) / float(fmnist_std)).astype(np.float32)

    kmnist_dir = data_dir / "kmnist"
    k_img_path = _download_with_fallback(KMNIST_TEST_URLS["test_images"], kmnist_dir / "t10k-images-idx3-ubyte.gz")
    k_lbl_path = _download_with_fallback(KMNIST_TEST_URLS["test_labels"], kmnist_dir / "t10k-labels-idx1-ubyte.gz")
    kmnist_x_01 = _read_idx_images(k_img_path).astype(np.float32) / 255.0
    kmnist_y = _read_idx_labels(k_lbl_path).astype(np.int32)
    kmnist_x = ((kmnist_x_01 - float(fmnist_mean)) / float(fmnist_std)).astype(np.float32)

    return {
        "mnist": (mnist_x, mnist_y),
        "kmnist": (kmnist_x, kmnist_y),
    }


def build_fashion_mnist_c_test_suites(
    fmnist_mean: float,
    fmnist_std: float,
    data_dir: Path = DATA_ROOT,
    seed: int = 202607,
) -> Tuple[Dict[str, Dict[int, np.ndarray]], np.ndarray]:
    """Generate the 5 standard FashionMNIST-C corruptions at severities s in {1, 3, 5}
    in [0, 1] pixel space before normalizing with FashionMNIST training mean/std (§3.1):
      1. gaussian_noise: sigma_s in {0.08, 0.18, 0.30}
      2. shot_noise: Poisson(lambda_s * x) / lambda_s, lambda_s in {60, 15, 5}
      3. motion_blur: 1D box kernel of length L_s in {3, 5, 9}
      4. contrast: 0.5 + c_s * (x - 0.5), c_s in {0.65, 0.35, 0.15}
      5. rotation: in-plane bilinear rotation by angle theta_s in {15, 30, 45} degrees
    """
    cache_path = data_dir / "fmnist" / f"fmnist_c_sev135_seed{seed}.npz"
    fmnist_dir = data_dir / "fmnist"
    img_path = _download_with_fallback(FMNIST_URLS["test_images"], fmnist_dir / "t10k-images-idx3-ubyte.gz")
    lbl_path = _download_with_fallback(FMNIST_URLS["test_labels"], fmnist_dir / "t10k-labels-idx1-ubyte.gz")
    raw_test_x = _read_idx_images(img_path).astype(np.float32) / 255.0  # (10000, 28, 28, 1) in [0, 1]
    raw_test_y = _read_idx_labels(lbl_path).astype(np.int32)

    corruptions = ("gaussian_noise", "shot_noise", "motion_blur", "contrast", "rotation")
    severities = (1, 3, 5)

    if cache_path.exists():
        d = np.load(cache_path, allow_pickle=True)
        suites: Dict[str, Dict[int, np.ndarray]] = {c: {} for c in corruptions}
        for c in corruptions:
            for s in severities:
                suites[c][s] = np.asarray(d[f"{c}_s{s}"], dtype=np.float32)
        return suites, raw_test_y

    rng = np.random.default_rng(seed)
    suites = {c: {} for c in corruptions}

    # 1. Gaussian noise
    sigma_map = {1: 0.08, 3: 0.18, 5: 0.30}
    for s, sigma in sigma_map.items():
        eps = rng.normal(loc=0.0, scale=sigma, size=raw_test_x.shape).astype(np.float32)
        x_corr = np.clip(raw_test_x + eps, 0.0, 1.0)
        suites["gaussian_noise"][s] = ((x_corr - float(fmnist_mean)) / float(fmnist_std)).astype(np.float32)

    # 2. Shot (Poisson) noise
    lam_map = {1: 60.0, 3: 15.0, 5: 5.0}
    for s, lam in lam_map.items():
        counts = rng.poisson(lam=np.maximum(raw_test_x * lam, 0.0)).astype(np.float32)
        x_corr = np.clip(counts / float(lam), 0.0, 1.0)
        suites["shot_noise"][s] = ((x_corr - float(fmnist_mean)) / float(fmnist_std)).astype(np.float32)

    # 3. Motion blur (1D box kernel of length L_s in {3, 5, 9}, half horizontal, half vertical)
    len_map = {1: 3, 3: 5, 5: 9}
    n_test = raw_test_x.shape[0]
    for s, klen in len_map.items():
        pad = klen // 2
        padded_h = np.pad(raw_test_x, ((0, 0), (0, 0), (pad, pad), (0, 0)), mode="edge")
        blur_h = np.zeros_like(raw_test_x)
        for offset in range(klen):
            blur_h += padded_h[:, :, offset : offset + 28, :] / float(klen)

        padded_v = np.pad(raw_test_x, ((0, 0), (pad, pad), (0, 0), (0, 0)), mode="edge")
        blur_v = np.zeros_like(raw_test_x)
        for offset in range(klen):
            blur_v += padded_v[:, offset : offset + 28, :, :] / float(klen)

        mask_h = (np.arange(n_test) % 2 == 0)[:, None, None, None]
        x_corr = np.clip(np.where(mask_h, blur_h, blur_v), 0.0, 1.0)
        suites["motion_blur"][s] = ((x_corr - float(fmnist_mean)) / float(fmnist_std)).astype(np.float32)

    # 4. Contrast
    contrast_map = {1: 0.65, 3: 0.35, 5: 0.15}
    for s, c_factor in contrast_map.items():
        x_corr = np.clip(0.5 + float(c_factor) * (raw_test_x - 0.5), 0.0, 1.0)
        suites["contrast"][s] = ((x_corr - float(fmnist_mean)) / float(fmnist_std)).astype(np.float32)

    # 5. Rotation (+theta_s for even indices, -theta_s for odd indices, bilinear order=1)
    angle_map = {1: 15.0, 3: 30.0, 5: 45.0}
    for s, deg in angle_map.items():
        rot_pos = ndimage_rotate(raw_test_x[:, :, :, 0], angle=float(deg), axes=(1, 2), reshape=False, order=1, mode="constant", cval=0.0)
        rot_neg = ndimage_rotate(raw_test_x[:, :, :, 0], angle=-float(deg), axes=(1, 2), reshape=False, order=1, mode="constant", cval=0.0)
        mask_pos = (np.arange(n_test) % 2 == 0)[:, None, None]
        x_rot = np.where(mask_pos, rot_pos, rot_neg)[:, :, :, None]
        x_corr = np.clip(x_rot, 0.0, 1.0).astype(np.float32)
        suites["rotation"][s] = ((x_corr - float(fmnist_mean)) / float(fmnist_std)).astype(np.float32)

    save_dict = {f"{c}_s{s}": suites[c][s] for c in corruptions for s in severities}
    np.savez(cache_path, **save_dict)
    return suites, raw_test_y


# ---------------------------------------------------------------------------
# Run P1 Helpers: Cold DE (seeds 11, 22, 33), Pure PrO-EFP, Joint PrO-SGHMC
# ---------------------------------------------------------------------------

def _load_or_build_cold_prior_bank_for_seed(
    arch: ArchitectureSpec,
    seed: int,
    two_stream_dir: Path = TWO_STREAM_SNAPSHOTS_DIR,
    v7_snap_dir: Path = FOLLOWUP_V7_SNAPSHOTS_DIR,
    out_snap_dir: Path = PURE_PRO_OOD_SNAPSHOTS_DIR,
) -> np.ndarray:
    """Load or deterministically sample the N=8 prior bank for `seed`."""
    for d_dir in (two_stream_dir, v7_snap_dir, out_snap_dir):
        cand = d_dir / f"cold_prior_bank_seed{seed}.npz"
        if cand.exists():
            d = np.load(cand, allow_pickle=True)
            key = "prior_bank" if "prior_bank" in d else ("bank" if "bank" in d else "selected_members")
            return np.asarray(d[key], dtype=np.float32)

    out_snap_dir.mkdir(parents=True, exist_ok=True)
    member_list = []
    for m in range(8):
        k_m = jax.random.PRNGKey(10_000 * int(seed) + int(m) + 1)
        member_list.append(arch.sample_prior(k_m, 1)[0])
    prior_bank = np.asarray(jnp.stack(member_list, axis=0), dtype=np.float32)
    np.savez(out_snap_dir / f"cold_prior_bank_seed{seed}.npz", prior_bank=prior_bank)
    return prior_bank


def _train_or_load_cold_de_24ep_for_seed(
    arch: ArchitectureSpec,
    splits: HostFashionMNISTSplits,
    prior_bank: np.ndarray,
    seed: int,
    two_stream_dir: Path = TWO_STREAM_SNAPSHOTS_DIR,
    out_snap_dir: Path = PURE_PRO_OOD_SNAPSHOTS_DIR,
) -> np.ndarray:
    """Load or train the matched 24-epoch Cold-Start Deep Ensemble comparator for `seed`."""
    for d_dir in (two_stream_dir, out_snap_dir):
        cand = d_dir / f"cold_de_comparator_24ep_seed{seed}.npz"
        if cand.exists():
            d = np.load(cand, allow_pickle=True)
            key = "selected_members" if "selected_members" in d else "selected_bank"
            return np.asarray(d[key], dtype=np.float32)

    out_snap_dir.mkdir(parents=True, exist_ok=True)
    print(f"  [P1-B] Training 24-epoch Cold-Start DE comparator for seed={seed}...")
    de_res = _run_method_a_de_f3(
        arch=arch,
        splits=splits,
        init_cold_bank=prior_bank,
        seed=seed,
        cold_epochs=24,
        warm_epochs=1,
    )
    selected_members = np.asarray(de_res["cold_24ep"]["_cal_selected_bank"], dtype=np.float32)
    polyak_members = np.asarray(de_res["cold_24ep"]["_polyak_bank"], dtype=np.float32)
    np.savez(
        out_snap_dir / f"cold_de_comparator_24ep_seed{seed}.npz",
        selected_members=selected_members,
        polyak_members=polyak_members,
    )
    return selected_members


def _evaluate_fmnist_bank_val_and_test(
    arch: ArchitectureSpec,
    bank: np.ndarray | jnp.ndarray,
    splits: HostFashionMNISTSplits | HeterogeneousFashionMNISTSplits,
    test_x: np.ndarray,
    test_y: np.ndarray,
    test_domains: Optional[np.ndarray] = None,
    d0_curve_eval: Optional[Dict[str, Any]] = None,
    d0_held_eval: Optional[Dict[str, Any]] = None,
    tail_19_idx: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Evaluate an 8-network bank on cal_1024, curve_1928, heldout_2048, pooled_3976, and 10k test."""
    is_hetero = isinstance(splits, HeterogeneousFashionMNISTSplits)
    cal_dom = splits.cal_1024_domains if is_hetero else None
    curve_dom = splits.curve_1928_domains if is_hetero else None
    held_dom = splits.heldout_2048_domains if is_hetero else None

    need_arrays = d0_curve_eval is not None
    ev_cal = evaluate_bank_panel_detailed(arch, bank, splits.cal_1024_x, splits.cal_1024_y, domains=cal_dom)
    ev_curve = evaluate_bank_panel_detailed(
        arch, bank, splits.curve_1928_x, splits.curve_1928_y, domains=curve_dom, return_arrays=need_arrays
    )
    ev_held = evaluate_bank_panel_detailed(
        arch, bank, splits.heldout_2048_x, splits.heldout_2048_y, domains=held_dom, return_arrays=need_arrays
    )
    ev_test = evaluate_bank_panel_detailed(arch, bank, test_x, test_y, domains=test_domains)

    n_curve = splits.curve_1928_x.shape[0]
    n_held = splits.heldout_2048_x.shape[0]
    n_tot = float(n_curve + n_held)

    pooled_3976 = {
        "nll": float((n_curve * ev_curve["nll"] + n_held * ev_held["nll"]) / n_tot),
        "acc": float((n_curve * ev_curve["acc"] + n_held * ev_held["acc"]) / n_tot),
        "brier": float((n_curve * ev_curve["brier"] + n_held * ev_held["brier"]) / n_tot),
        "ece": float((n_curve * ev_curve["ece"] + n_held * ev_held["ece"]) / n_tot),
        "mean_member_nll": float((n_curve * ev_curve["mean_member_nll"] + n_held * ev_held["mean_member_nll"]) / n_tot),
        "mean_member_acc": float((n_curve * ev_curve["mean_member_acc"] + n_held * ev_held["mean_member_acc"]) / n_tot),
        "min_member_acc": float(min(ev_curve["min_member_acc"], ev_held["min_member_acc"])),
        "jensen_gap": float(
            (n_curve * ev_curve["jensen_gap"] + n_held * ev_held["jensen_gap"]) / n_tot
        ),
        "force_retention_mean": float(
            (n_curve * ev_curve["force_retention_mean"] + n_held * ev_held["force_retention_mean"]) / n_tot
        ),
        "oracle_coverage": float(
            (n_curve * ev_curve["oracle_coverage"] + n_held * ev_held["oracle_coverage"]) / n_tot
        ),
    }

    gain_harm_summary = None
    if d0_curve_eval is not None and d0_held_eval is not None:
        gh_curve = compute_gain_harm_against_d0(ev_curve, d0_curve_eval, tail_19_idx=tail_19_idx)
        gh_held = compute_gain_harm_against_d0(ev_held, d0_held_eval)
        gain_harm_summary = {
            "curve_1928": gh_curve,
            "heldout_2048": gh_held,
            "pooled_gain": float((n_curve * gh_curve["gain"] + n_held * gh_held["gain"]) / n_tot),
            "pooled_harm": float((n_curve * gh_curve["harm"] + n_held * gh_held["harm"]) / n_tot),
            "pooled_delta_nll": float((n_curve * gh_curve["delta_nll"] + n_held * gh_held["delta_nll"]) / n_tot),
            "tail_19_mean_delta_nll": gh_curve.get("tail_19_mean_delta_nll"),
        }

    # Strip large per-example arrays before returning
    for d_ev in (ev_curve, ev_held):
        for k_arr in ("log_probs_true", "probs_all", "p_true_members"):
            d_ev.pop(k_arr, None)

    out: Dict[str, Any] = {
        "cal_1024": ev_cal,
        "curve_1928": ev_curve,
        "heldout_2048": ev_held,
        "pooled_3976": pooled_3976,
        "test_10000": ev_test,
    }
    if gain_harm_summary is not None:
        out["gain_harm_vs_d0"] = gain_harm_summary
    if is_hetero:
        pooled_spec = (
            n_curve * np.asarray(ev_curve["domain_specialization_matrix"], dtype=np.float64)
            + n_held * np.asarray(ev_held["domain_specialization_matrix"], dtype=np.float64)
        ) / n_tot
        out["pooled_val_domain_specialization"] = _summarize_domain_specialization(pooled_spec.tolist())
        if test_domains is not None and "domain_specialization_matrix" in ev_test:
            out["test_domain_specialization"] = _summarize_domain_specialization(
                ev_test["domain_specialization_matrix"]
            )
    return out


def run_pure_pro_efp_trajectory(
    arch: ArchitectureSpec,
    splits: HostFashionMNISTSplits | HeterogeneousFashionMNISTSplits,
    init_bank: np.ndarray,
    passes: int,
    eta: float,
    seed: int,
    noise_mode: str = "zero_noise_stein",
    score_mode: str = "log",
    birth_death_enabled: bool = True,
    kappa_ramp_passes: int = 0,
    c_d: float = 2345.21,
    b_theta: int = 512,
    b_z: int = 512,
    r_moves: int = 2,
    augment_cifar: bool = False,
) -> Dict[str, Any]:
    """Run 100% Pure PrO-EFP (`force_mode = 'standard'`, `loo_shadow_denominator = True`)
    for `passes` passes, tracking both the terminal live bank and the `cal_1024`-selected
    Polyak/live bank.
    """
    t0 = time.perf_counter()
    loader = TwoStreamBatchLoader(splits.train_source, n_particles=8, seed=seed)
    eff_tau_bd = 0.35 * max(1.0, float(compute_b_factor(c_d, splits.n_train)) / 9.98)
    cfg = V7Config(
        n_train=splits.n_train,
        n_particles=8,
        c_d=float(c_d),
        b_theta=int(b_theta),
        b_z=int(b_z),
        r_moves=int(r_moves),
        eta=float(eta),
        gamma=0.1,
        seed=int(seed),
        loo_shadow_denominator=True,
        force_mode="standard",
        birth_death_enabled=bool(birth_death_enabled),
        birth_death_interval_rounds=27,
        tau_bd=float(eff_tau_bd),
        noise_mode=noise_mode,
        score_mode=score_mode,
        kappa=0.0,
        kappa_ramp_passes=int(kappa_ramp_passes),
        augment_cifar=bool(augment_cifar),
    )
    trainer = V7Trainer(arch=arch, config=cfg, loader=loader, init_bank=init_bank)

    selection_metric = "brier" if score_mode == "brier" else "nll"
    init_cal = evaluate_bank_panel_detailed(arch, init_bank, splits.cal_1024_x, splits.cal_1024_y)
    best_cal_score = float(init_cal[selection_metric])
    best_bank = np.array(init_bank, dtype=np.float32, copy=True)
    best_source = "init"
    best_pass = 0

    w_max_all = 0.0
    w_q999_list = []

    for p_idx in range(1, int(passes) + 1):
        for _ in range(cfg.rounds_per_pass):
            r_stat = trainer.step_round()
            w_max_all = max(w_max_all, float(r_stat["w_max"]))
            w_q999_list.append(float(r_stat["w_q999"]))

        live_cal = evaluate_bank_panel_detailed(arch, trainer.bank, splits.cal_1024_x, splits.cal_1024_y)
        poly_cal = evaluate_bank_panel_detailed(arch, trainer.polyak_bank, splits.cal_1024_x, splits.cal_1024_y)

        for cand_tag, cand_ev, cand_arr in [
            ("live", live_cal, trainer.bank),
            ("polyak", poly_cal, trainer.polyak_bank),
        ]:
            sc = float(cand_ev[selection_metric])
            if math.isfinite(sc) and sc < best_cal_score:
                best_cal_score = sc
                best_bank = np.array(cand_arr, dtype=np.float32, copy=True)
                best_source = cand_tag
                best_pass = int(p_idx)

    return {
        "wall_sec": float(time.perf_counter() - t0),
        "eta": float(eta),
        "passes": int(passes),
        "force_mode": "standard",
        "noise_mode": noise_mode,
        "score_mode": score_mode,
        "kappa_ramp_passes": int(kappa_ramp_passes),
        "w_max": float(w_max_all),
        "w_q999_mean": float(np.mean(w_q999_list)) if w_q999_list else 1.0,
        "birth_death_count": len(trainer.birth_death_events),
        "selected_pass": int(best_pass),
        "selected_source": best_source,
        "_selected_bank": best_bank,
        "_terminal_live_bank": np.array(trainer.bank, dtype=np.float32, copy=True),
        "_terminal_polyak_bank": np.array(trainer.polyak_bank, dtype=np.float32, copy=True),
    }


def run_pure_joint_pro_sghmc_trajectory(
    arch: ArchitectureSpec,
    splits: HostFashionMNISTSplits | HeterogeneousFashionMNISTSplits,
    init_bank: np.ndarray,
    passes: int,
    eta: float,
    seed: int,
    noise_mode: str = "zero_noise_stein",
    birth_death_enabled: bool = True,
    kappa_ramp_passes: int = 0,
    c_d: float = 2345.21,
) -> Dict[str, Any]:
    """Run Method C (Joint PrO-SGHMC) with 100% Pure PrO (`force_mode = 'standard'`,
    instantaneous LOO bank denominator on a shared minibatch B_theta).
    """
    t0 = time.perf_counter()
    n_train = splits.n_train
    n_particles = 8
    b_theta = 512
    r_moves = 2
    gamma = 0.1
    b_factor = compute_b_factor(c_d, n_train)
    rounds_per_pass = max(1, int(round(float(n_train) / float(r_moves * b_theta))))
    polyak_alpha = 1.0 - math.pow(2.0, -1.0 / float(2 * rounds_per_pass))
    beta_bd = 0.1
    stein_scale = 1.0
    precond_D = build_prior_variance_preconditioner(arch, dtype=jnp.float32)
    head_mask = build_head_noise_mask(arch, dtype=jnp.float32)
    effective_force_mode = "geodesic" if int(kappa_ramp_passes) > 0 else "standard"
    total_ramp_rounds = max(1, int(kappa_ramp_passes) * rounds_per_pass)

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
        kappa_val: jnp.ndarray,
    ):
        k_next, k_particles = jax.random.split(rng_key)
        p_keys = jax.random.split(k_particles, n_particles)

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
                    force_mode=effective_force_mode,
                    loo_shadow_denominator=True,
                    kappa=kappa_val,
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
    rng_key = jax.random.PRNGKey(950_000 + int(seed))
    loader = TwoStreamBatchLoader(splits.train_source, n_particles=8, seed=seed + 555)

    init_cal = evaluate_bank_panel_detailed(arch, init_bank, splits.cal_1024_x, splits.cal_1024_y)
    best_cal_nll = float(init_cal["nll"])
    best_bank = np.array(init_bank, dtype=np.float32, copy=True)
    best_source = "init"
    best_pass = 0
    w_max_all = 0.0
    step_count = 0
    bd_count = 0

    for p_idx in range(1, int(passes) + 1):
        for _ in range(rounds_per_pass):
            if int(kappa_ramp_passes) > 0 and step_count < total_ramp_rounds:
                kappa_t = float(1.0 - (float(step_count) / float(total_ramp_rounds)))
            else:
                kappa_t = 0.0
            for _ in range(r_moves):
                x_s_np, y_s_np = loader.sample_tracker_batch(b_theta)
                x_s = jnp.asarray(x_s_np, dtype=jnp.float32)
                y_s = jnp.asarray(y_s_np, dtype=jnp.int32)
                bank, v_bank, polyak_bank, energy_ema, rng_key, w_mat = _joint_move_step(
                    bank,
                    v_bank,
                    polyak_bank,
                    energy_ema,
                    x_s,
                    y_s,
                    rng_key,
                    jnp.float32(eta),
                    jnp.float32(kappa_t),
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

        live_cal = evaluate_bank_panel_detailed(arch, bank, splits.cal_1024_x, splits.cal_1024_y)
        poly_cal = evaluate_bank_panel_detailed(arch, polyak_bank, splits.cal_1024_x, splits.cal_1024_y)
        for cand_tag, cand_ev, cand_arr in [
            ("live", live_cal, bank),
            ("polyak", poly_cal, polyak_bank),
        ]:
            sc = float(cand_ev["nll"])
            if math.isfinite(sc) and sc < best_cal_nll:
                best_cal_nll = sc
                best_bank = np.array(cand_arr, dtype=np.float32, copy=True)
                best_source = cand_tag
                best_pass = int(p_idx)

    return {
        "wall_sec": float(time.perf_counter() - t0),
        "eta": float(eta),
        "passes": int(passes),
        "force_mode": "standard",
        "noise_mode": noise_mode,
        "kappa_ramp_passes": int(kappa_ramp_passes),
        "w_max": float(w_max_all),
        "birth_death_count": int(bd_count),
        "selected_pass": int(best_pass),
        "selected_source": best_source,
        "_selected_bank": best_bank,
        "_terminal_live_bank": np.array(bank, dtype=np.float32, copy=True),
        "_terminal_polyak_bank": np.array(polyak_bank, dtype=np.float32, copy=True),
    }


# ---------------------------------------------------------------------------
# Run P1: 100% Pure PrO-EFP Ablation (`force_mode = "standard"`) (§2)
# ---------------------------------------------------------------------------

def run_p1_pure_pro_fmnist(
    results_dir: Path = PURE_PRO_OOD_RESULTS_DIR,
    snap_dir: Path = PURE_PRO_OOD_SNAPSHOTS_DIR,
    seeds: Tuple[int, ...] = (11, 22, 33),
) -> Dict[str, Any]:
    """Execute Run P1 (§2.1–2.3):
      - P1-A: Clean FashionMNIST Warm-Start Pure PrO-EFP (12 passes from D0) vs D0, D1, D2, and Joint PrO-SGHMC
      - P1-B: Clean FashionMNIST Cold-Start Pure PrO-EFP (24 passes from Prior) vs Cold DE (24ep) and Joint PrO-SGHMC
      - P1-C: 4-Domain Heterogeneous FashionMNIST Pure PrO-EFP (Cold 24p & Warm 12p) vs DE and Joint PrO-SGHMC
      - P1-D: Clean FashionMNIST Pure Brier PrO-EFP (Warm 24p & Cold 24p)
    Saves all 8-network banks to `snap_dir` for zero-retraining OOD evaluation in Run P2.
    """
    t0 = time.perf_counter()
    snap_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    print("\n================================================================================")
    print("=== [Run P1] 100% Pure PrO-EFP Ablation (force_mode='standard', Seeds 11,22,33) ===")
    print("================================================================================")

    splits = load_host_fashion_mnist_splits(split_seed=1729)
    test_x, test_y = splits.get_test_split(unseal_override=True)
    arch = build_tier0_fmnist_cnn()

    # Identify the 19 tail outlier examples on curve_1928 for seed 11 post-mortem comparison
    w24_path = TWO_STREAM_SNAPSHOTS_DIR / "warm_coupled_seed11" / "pass_24.npz"
    d0_11_path = TWO_STREAM_SNAPSHOTS_DIR / "warm_de_bank_seed11_cal1024.npz"
    tail_19_idx: Optional[np.ndarray] = None
    if w24_path.exists() and d0_11_path.exists():
        w24_b = np.asarray(np.load(w24_path, allow_pickle=True)["bank"], dtype=np.float32)
        d0_11_b = np.asarray(np.load(d0_11_path, allow_pickle=True)["selected_members"], dtype=np.float32)
        ev_w24_c = evaluate_bank_panel_detailed(arch, w24_b, splits.curve_1928_x, splits.curve_1928_y, return_arrays=True)
        ev_d0_c = evaluate_bank_panel_detailed(arch, d0_11_b, splits.curve_1928_x, splits.curve_1928_y, return_arrays=True)
        diff_19 = (-ev_w24_c["log_probs_true"]) - (-ev_d0_c["log_probs_true"])
        k19 = int(round(0.01 * splits.curve_1928_x.shape[0]))
        tail_19_idx = np.argsort(diff_19)[::-1][:k19]

    p1a_per_seed: Dict[str, Any] = {}
    p1b_per_seed: Dict[str, Any] = {}
    p1d_per_seed: Dict[str, Any] = {}

    for s_val in seeds:
        print(f"\n--- [Run P1-A / P1-B / P1-D] Clean FashionMNIST | Seed {s_val} ---")
        # 1. Load D0, D1, D2 warm DE baselines
        de_warm_banks = _train_or_load_warm_de_baselines_for_seed(arch, splits, seed=s_val)
        d0_bank = de_warm_banks["d0_bank"]
        d1_bank = de_warm_banks["d1_bank"]
        d2_bank = de_warm_banks["d2_bank"]

        np.savez(snap_dir / f"fmnist_d0_seed{s_val}.npz", bank=d0_bank)
        np.savez(snap_dir / f"fmnist_d1_seed{s_val}.npz", bank=d1_bank)
        np.savez(snap_dir / f"fmnist_d2_seed{s_val}.npz", bank=d2_bank)

        d0_curve_arr = evaluate_bank_panel_detailed(arch, d0_bank, splits.curve_1928_x, splits.curve_1928_y, return_arrays=True)
        d0_held_arr = evaluate_bank_panel_detailed(arch, d0_bank, splits.heldout_2048_x, splits.heldout_2048_y, return_arrays=True)

        ev_d0 = _evaluate_fmnist_bank_val_and_test(arch, d0_bank, splits, test_x, test_y, d0_curve_eval=d0_curve_arr, d0_held_eval=d0_held_arr, tail_19_idx=tail_19_idx)
        ev_d1 = _evaluate_fmnist_bank_val_and_test(arch, d1_bank, splits, test_x, test_y, d0_curve_eval=d0_curve_arr, d0_held_eval=d0_held_arr, tail_19_idx=tail_19_idx)
        ev_d2 = _evaluate_fmnist_bank_val_and_test(arch, d2_bank, splits, test_x, test_y, d0_curve_eval=d0_curve_arr, d0_held_eval=d0_held_arr, tail_19_idx=tail_19_idx)

        # 2. P1-A: Warm-Start Pure PrO-EFP (12 passes from D0, force_mode="standard")
        # Both noise_mode="zero_noise_stein" and noise_mode="full_sghmc"
        warm_stein_path = snap_dir / f"fmnist_pure_log_pro_warm_stein_seed{s_val}.npz"
        if warm_stein_path.exists():
            ws_d = np.load(warm_stein_path, allow_pickle=True)
            warm_pure_stein = {
                "eta": 0.0006,
                "passes": 12,
                "force_mode": "standard",
                "noise_mode": "zero_noise_stein",
                "score_mode": "log",
                "_selected_bank": np.asarray(ws_d["bank"], dtype=np.float32),
                "_terminal_live_bank": np.asarray(ws_d["live_bank"], dtype=np.float32),
                "_terminal_polyak_bank": np.asarray(ws_d["polyak_bank"], dtype=np.float32),
            }
        else:
            warm_pure_stein = run_pure_pro_efp_trajectory(
                arch=arch,
                splits=splits,
                init_bank=d0_bank,
                passes=12,
                eta=0.0006,
                seed=s_val,
                noise_mode="zero_noise_stein",
                score_mode="log",
                birth_death_enabled=True,
            )
            np.savez(
                warm_stein_path,
                bank=warm_pure_stein["_selected_bank"],
                live_bank=warm_pure_stein["_terminal_live_bank"],
                polyak_bank=warm_pure_stein["_terminal_polyak_bank"],
            )
        ev_warm_pure_stein = _evaluate_fmnist_bank_val_and_test(
            arch, warm_pure_stein["_selected_bank"], splits, test_x, test_y,
            d0_curve_eval=d0_curve_arr, d0_held_eval=d0_held_arr, tail_19_idx=tail_19_idx,
        )
        ev_warm_pure_stein_live = _evaluate_fmnist_bank_val_and_test(
            arch, warm_pure_stein["_terminal_live_bank"], splits, test_x, test_y,
            d0_curve_eval=d0_curve_arr, d0_held_eval=d0_held_arr, tail_19_idx=tail_19_idx,
        )

        warm_sghmc_path = snap_dir / f"fmnist_pure_log_pro_warm_sghmc_seed{s_val}.npz"
        if warm_sghmc_path.exists():
            wg_d = np.load(warm_sghmc_path, allow_pickle=True)
            warm_pure_sghmc = {
                "eta": 0.0003,
                "passes": 12,
                "force_mode": "standard",
                "noise_mode": "full_sghmc",
                "score_mode": "log",
                "_selected_bank": np.asarray(wg_d["bank"], dtype=np.float32),
                "_terminal_live_bank": np.asarray(wg_d["live_bank"], dtype=np.float32),
                "_terminal_polyak_bank": np.asarray(wg_d["polyak_bank"], dtype=np.float32),
            }
        else:
            warm_pure_sghmc = run_pure_pro_efp_trajectory(
                arch=arch,
                splits=splits,
                init_bank=d0_bank,
                passes=12,
                eta=0.0003,
                seed=s_val,
                noise_mode="full_sghmc",
                score_mode="log",
                birth_death_enabled=True,
            )
            np.savez(
                warm_sghmc_path,
                bank=warm_pure_sghmc["_selected_bank"],
                live_bank=warm_pure_sghmc["_terminal_live_bank"],
                polyak_bank=warm_pure_sghmc["_terminal_polyak_bank"],
            )
        ev_warm_pure_sghmc = _evaluate_fmnist_bank_val_and_test(
            arch, warm_pure_sghmc["_selected_bank"], splits, test_x, test_y,
            d0_curve_eval=d0_curve_arr, d0_held_eval=d0_held_arr, tail_19_idx=tail_19_idx,
        )

        warm_joint_path = snap_dir / f"fmnist_joint_pure_pro_warm_seed{s_val}.npz"
        if warm_joint_path.exists():
            wj_d = np.load(warm_joint_path, allow_pickle=True)
            warm_joint_pure = {
                "eta": 0.0006,
                "passes": 12,
                "force_mode": "standard",
                "noise_mode": "zero_noise_stein",
                "_selected_bank": np.asarray(wj_d["bank"], dtype=np.float32),
                "_terminal_live_bank": np.asarray(wj_d["live_bank"], dtype=np.float32),
                "_terminal_polyak_bank": np.asarray(wj_d["polyak_bank"], dtype=np.float32),
            }
        else:
            warm_joint_pure = run_pure_joint_pro_sghmc_trajectory(
                arch=arch,
                splits=splits,
                init_bank=d0_bank,
                passes=12,
                eta=0.0006,
                seed=s_val,
                noise_mode="zero_noise_stein",
                birth_death_enabled=True,
            )
            np.savez(
                warm_joint_path,
                bank=warm_joint_pure["_selected_bank"],
                live_bank=warm_joint_pure["_terminal_live_bank"],
                polyak_bank=warm_joint_pure["_terminal_polyak_bank"],
            )
        ev_warm_joint_pure = _evaluate_fmnist_bank_val_and_test(
            arch, warm_joint_pure["_selected_bank"], splits, test_x, test_y,
            d0_curve_eval=d0_curve_arr, d0_held_eval=d0_held_arr, tail_19_idx=tail_19_idx,
        )

        print(
            f"  [P1-A Warm Seed {s_val}] "
            f"D0 val={ev_d0['pooled_3976']['nll']:.6f} test={ev_d0['test_10000']['nll']:.6f} | "
            f"D2 val={ev_d2['pooled_3976']['nll']:.6f} test={ev_d2['test_10000']['nll']:.6f} | "
            f"PurePrO(Stein) val={ev_warm_pure_stein['pooled_3976']['nll']:.6f} test={ev_warm_pure_stein['test_10000']['nll']:.6f} | "
            f"PurePrO(SGHMC) val={ev_warm_pure_sghmc['pooled_3976']['nll']:.6f} test={ev_warm_pure_sghmc['test_10000']['nll']:.6f} | "
            f"JointPrO val={ev_warm_joint_pure['pooled_3976']['nll']:.6f} test={ev_warm_joint_pure['test_10000']['nll']:.6f}"
        )

        p1a_per_seed[f"seed_{s_val}"] = {
            "seed": int(s_val),
            "D0": ev_d0,
            "D1": ev_d1,
            "D2": ev_d2,
            "Pure_Log_PrO_EFP_Stein": {
                **{k: v for k, v in warm_pure_stein.items() if not k.startswith("_")},
                "eval_selected": ev_warm_pure_stein,
                "eval_terminal_live": ev_warm_pure_stein_live,
            },
            "Pure_Log_PrO_EFP_SGHMC": {
                **{k: v for k, v in warm_pure_sghmc.items() if not k.startswith("_")},
                "eval_selected": ev_warm_pure_sghmc,
            },
            "Joint_Pure_PrO_SGHMC": {
                **{k: v for k, v in warm_joint_pure.items() if not k.startswith("_")},
                "eval_selected": ev_warm_joint_pure,
            },
        }

        # 3. P1-B: Cold-Start Pure PrO-EFP (24 passes from Prior Bank)
        prior_bank = _load_or_build_cold_prior_bank_for_seed(arch, seed=s_val)
        cold_de_bank = _train_or_load_cold_de_24ep_for_seed(arch, splits, prior_bank=prior_bank, seed=s_val)
        np.savez(snap_dir / f"fmnist_cold_de_24ep_seed{s_val}.npz", bank=cold_de_bank)
        ev_cold_de = _evaluate_fmnist_bank_val_and_test(arch, cold_de_bank, splits, test_x, test_y)

        cold_stein_path = snap_dir / f"fmnist_pure_log_pro_cold_stein_seed{s_val}.npz"
        if cold_stein_path.exists():
            cs_d = np.load(cold_stein_path, allow_pickle=True)
            unramped_stein_b = np.asarray(cs_d["unramped_bank"], dtype=np.float32)
            ramp6_stein_b = np.asarray(cs_d["ramp6_bank"], dtype=np.float32)
            ev_cold_stein_unramped = _evaluate_fmnist_bank_val_and_test(arch, unramped_stein_b, splits, test_x, test_y)
            ev_cold_stein_ramp6 = _evaluate_fmnist_bank_val_and_test(arch, ramp6_stein_b, splits, test_x, test_y)
            cold_pure_stein_unramped = {"eta": 0.00015, "passes": 24, "force_mode": "standard", "noise_mode": "zero_noise_stein", "kappa_ramp_passes": 0}
            cold_pure_stein_ramp6 = {"eta": 0.00015, "passes": 24, "force_mode": "standard", "noise_mode": "zero_noise_stein", "kappa_ramp_passes": 6}
            if float(ev_cold_stein_ramp6["cal_1024"]["nll"]) < float(ev_cold_stein_unramped["cal_1024"]["nll"]):
                deployed_cold_stein_eval = ev_cold_stein_ramp6
                deployed_cold_stein_mode = "ramp6_exact_passes_7_to_24"
            else:
                deployed_cold_stein_eval = ev_cold_stein_unramped
                deployed_cold_stein_mode = "unramped_passes_1_to_24"
        else:
            cold_pure_stein_unramped = run_pure_pro_efp_trajectory(
                arch=arch,
                splits=splits,
                init_bank=prior_bank,
                passes=24,
                eta=0.00015,
                seed=s_val,
                noise_mode="zero_noise_stein",
                score_mode="log",
                birth_death_enabled=True,
                kappa_ramp_passes=0,
            )
            ev_cold_stein_unramped = _evaluate_fmnist_bank_val_and_test(
                arch, cold_pure_stein_unramped["_selected_bank"], splits, test_x, test_y
            )
            cold_pure_stein_ramp6 = run_pure_pro_efp_trajectory(
                arch=arch,
                splits=splits,
                init_bank=prior_bank,
                passes=24,
                eta=0.00015,
                seed=s_val,
                noise_mode="zero_noise_stein",
                score_mode="log",
                birth_death_enabled=True,
                kappa_ramp_passes=6,
            )
            ev_cold_stein_ramp6 = _evaluate_fmnist_bank_val_and_test(
                arch, cold_pure_stein_ramp6["_selected_bank"], splits, test_x, test_y
            )
            if float(ev_cold_stein_ramp6["cal_1024"]["nll"]) < float(ev_cold_stein_unramped["cal_1024"]["nll"]):
                deployed_cold_stein_bank = cold_pure_stein_ramp6["_selected_bank"]
                deployed_cold_stein_eval = ev_cold_stein_ramp6
                deployed_cold_stein_mode = "ramp6_exact_passes_7_to_24"
            else:
                deployed_cold_stein_bank = cold_pure_stein_unramped["_selected_bank"]
                deployed_cold_stein_eval = ev_cold_stein_unramped
                deployed_cold_stein_mode = "unramped_passes_1_to_24"
            np.savez(
                cold_stein_path,
                bank=deployed_cold_stein_bank,
                unramped_bank=cold_pure_stein_unramped["_selected_bank"],
                ramp6_bank=cold_pure_stein_ramp6["_selected_bank"],
            )

        cold_sghmc_path = snap_dir / f"fmnist_pure_log_pro_cold_sghmc_seed{s_val}.npz"
        if cold_sghmc_path.exists():
            cg_d = np.load(cold_sghmc_path, allow_pickle=True)
            unramped_sghmc_b = np.asarray(cg_d["unramped_bank"], dtype=np.float32)
            ramp6_sghmc_b = np.asarray(cg_d["ramp6_bank"], dtype=np.float32)
            ev_cold_sghmc_unramped = _evaluate_fmnist_bank_val_and_test(arch, unramped_sghmc_b, splits, test_x, test_y)
            ev_cold_sghmc_ramp6 = _evaluate_fmnist_bank_val_and_test(arch, ramp6_sghmc_b, splits, test_x, test_y)
            cold_pure_sghmc_unramped = {"eta": 0.00015, "passes": 24, "force_mode": "standard", "noise_mode": "full_sghmc", "kappa_ramp_passes": 0}
            cold_pure_sghmc_ramp6 = {"eta": 0.00015, "passes": 24, "force_mode": "standard", "noise_mode": "full_sghmc", "kappa_ramp_passes": 6}
            if float(ev_cold_sghmc_ramp6["cal_1024"]["nll"]) < float(ev_cold_sghmc_unramped["cal_1024"]["nll"]):
                deployed_cold_sghmc_eval = ev_cold_sghmc_ramp6
                deployed_cold_sghmc_mode = "ramp6_exact_passes_7_to_24"
            else:
                deployed_cold_sghmc_eval = ev_cold_sghmc_unramped
                deployed_cold_sghmc_mode = "unramped_passes_1_to_24"
        else:
            cold_pure_sghmc_unramped = run_pure_pro_efp_trajectory(
                arch=arch,
                splits=splits,
                init_bank=prior_bank,
                passes=24,
                eta=0.00015,
                seed=s_val,
                noise_mode="full_sghmc",
                score_mode="log",
                birth_death_enabled=True,
                kappa_ramp_passes=0,
            )
            ev_cold_sghmc_unramped = _evaluate_fmnist_bank_val_and_test(
                arch, cold_pure_sghmc_unramped["_selected_bank"], splits, test_x, test_y
            )
            cold_pure_sghmc_ramp6 = run_pure_pro_efp_trajectory(
                arch=arch,
                splits=splits,
                init_bank=prior_bank,
                passes=24,
                eta=0.00015,
                seed=s_val,
                noise_mode="full_sghmc",
                score_mode="log",
                birth_death_enabled=True,
                kappa_ramp_passes=6,
            )
            ev_cold_sghmc_ramp6 = _evaluate_fmnist_bank_val_and_test(
                arch, cold_pure_sghmc_ramp6["_selected_bank"], splits, test_x, test_y
            )
            if float(ev_cold_sghmc_ramp6["cal_1024"]["nll"]) < float(ev_cold_sghmc_unramped["cal_1024"]["nll"]):
                deployed_cold_sghmc_bank = cold_pure_sghmc_ramp6["_selected_bank"]
                deployed_cold_sghmc_eval = ev_cold_sghmc_ramp6
                deployed_cold_sghmc_mode = "ramp6_exact_passes_7_to_24"
            else:
                deployed_cold_sghmc_bank = cold_pure_sghmc_unramped["_selected_bank"]
                deployed_cold_sghmc_eval = ev_cold_sghmc_unramped
                deployed_cold_sghmc_mode = "unramped_passes_1_to_24"
            np.savez(
                cold_sghmc_path,
                bank=deployed_cold_sghmc_bank,
                unramped_bank=cold_pure_sghmc_unramped["_selected_bank"],
                ramp6_bank=cold_pure_sghmc_ramp6["_selected_bank"],
            )

        cold_joint_path = snap_dir / f"fmnist_joint_pure_pro_cold_seed{s_val}.npz"
        if cold_joint_path.exists():
            cj_d = np.load(cold_joint_path, allow_pickle=True)
            cold_joint_pure = {
                "eta": 0.00015,
                "passes": 24,
                "force_mode": "standard",
                "noise_mode": "zero_noise_stein",
                "kappa_ramp_passes": 6,
                "_selected_bank": np.asarray(cj_d["bank"], dtype=np.float32),
            }
        else:
            cold_joint_pure = run_pure_joint_pro_sghmc_trajectory(
                arch=arch,
                splits=splits,
                init_bank=prior_bank,
                passes=24,
                eta=0.00015,
                seed=s_val,
                noise_mode="zero_noise_stein",
                birth_death_enabled=True,
                kappa_ramp_passes=6,
            )
            np.savez(
                cold_joint_path,
                bank=cold_joint_pure["_selected_bank"],
            )
        ev_cold_joint_pure = _evaluate_fmnist_bank_val_and_test(
            arch, cold_joint_pure["_selected_bank"], splits, test_x, test_y
        )

        print(
            f"  [P1-B Cold Seed {s_val}] "
            f"Cold_DE val={ev_cold_de['pooled_3976']['nll']:.6f} test={ev_cold_de['test_10000']['nll']:.6f} | "
            f"PurePrO(Stein, unramp={ev_cold_stein_unramped['pooled_3976']['nll']:.4f}, ramp6={ev_cold_stein_ramp6['pooled_3976']['nll']:.4f}, test={deployed_cold_stein_eval['test_10000']['nll']:.4f}) | "
            f"PurePrO(SGHMC, unramp={ev_cold_sghmc_unramped['pooled_3976']['nll']:.4f}, ramp6={ev_cold_sghmc_ramp6['pooled_3976']['nll']:.4f}, test={deployed_cold_sghmc_eval['test_10000']['nll']:.4f}) | "
            f"JointPrO val={ev_cold_joint_pure['pooled_3976']['nll']:.4f} test={ev_cold_joint_pure['test_10000']['nll']:.4f}"
        )

        p1b_per_seed[f"seed_{s_val}"] = {
            "seed": int(s_val),
            "Cold_DE_24ep": ev_cold_de,
            "Pure_Log_PrO_EFP_Stein_Unramped": {
                **{k: v for k, v in cold_pure_stein_unramped.items() if not k.startswith("_")},
                "eval_selected": ev_cold_stein_unramped,
            },
            "Pure_Log_PrO_EFP_Stein_Ramp6": {
                **{k: v for k, v in cold_pure_stein_ramp6.items() if not k.startswith("_")},
                "eval_selected": ev_cold_stein_ramp6,
            },
            "Pure_Log_PrO_EFP_Stein_Deployed": {
                "selected_mode": deployed_cold_stein_mode,
                "eval_selected": deployed_cold_stein_eval,
            },
            "Pure_Log_PrO_EFP_SGHMC_Unramped": {
                **{k: v for k, v in cold_pure_sghmc_unramped.items() if not k.startswith("_")},
                "eval_selected": ev_cold_sghmc_unramped,
            },
            "Pure_Log_PrO_EFP_SGHMC_Ramp6": {
                **{k: v for k, v in cold_pure_sghmc_ramp6.items() if not k.startswith("_")},
                "eval_selected": ev_cold_sghmc_ramp6,
            },
            "Pure_Log_PrO_EFP_SGHMC_Deployed": {
                "selected_mode": deployed_cold_sghmc_mode,
                "eval_selected": deployed_cold_sghmc_eval,
            },
            "Joint_Pure_PrO_SGHMC": {
                **{k: v for k, v in cold_joint_pure.items() if not k.startswith("_")},
                "eval_selected": ev_cold_joint_pure,
            },
        }

        # 4. P1-D: Pure Brier PrO-EFP (unmodified Brier first variation, Warm 24p & Cold 24p)
        warm_brier_path = snap_dir / f"fmnist_brier_pro_warm_seed{s_val}.npz"
        if warm_brier_path.exists():
            wb_d = np.load(warm_brier_path, allow_pickle=True)
            warm_brier = {
                "eta": 0.0006,
                "passes": 24,
                "force_mode": "standard",
                "noise_mode": "zero_noise_stein",
                "score_mode": "brier",
                "_selected_bank": np.asarray(wb_d["bank"], dtype=np.float32),
            }
        else:
            warm_brier = run_pure_pro_efp_trajectory(
                arch=arch,
                splits=splits,
                init_bank=d0_bank,
                passes=24,
                eta=0.0006,
                seed=s_val,
                noise_mode="zero_noise_stein",
                score_mode="brier",
                birth_death_enabled=True,
            )
            np.savez(
                warm_brier_path,
                bank=warm_brier["_selected_bank"],
                live_bank=warm_brier["_terminal_live_bank"],
                polyak_bank=warm_brier["_terminal_polyak_bank"],
            )
        ev_warm_brier = _evaluate_fmnist_bank_val_and_test(
            arch, warm_brier["_selected_bank"], splits, test_x, test_y,
            d0_curve_eval=d0_curve_arr, d0_held_eval=d0_held_arr, tail_19_idx=tail_19_idx,
        )

        cold_brier_path = snap_dir / f"fmnist_brier_pro_cold_seed{s_val}.npz"
        if cold_brier_path.exists():
            cb_d = np.load(cold_brier_path, allow_pickle=True)
            cold_brier = {
                "eta": 0.0012,
                "passes": 24,
                "force_mode": "standard",
                "noise_mode": "zero_noise_stein",
                "score_mode": "brier",
                "_selected_bank": np.asarray(cb_d["bank"], dtype=np.float32),
            }
        else:
            cold_brier = run_pure_pro_efp_trajectory(
                arch=arch,
                splits=splits,
                init_bank=prior_bank,
                passes=24,
                eta=0.0012,
                seed=s_val,
                noise_mode="zero_noise_stein",
                score_mode="brier",
                birth_death_enabled=True,
            )
            np.savez(
                cold_brier_path,
                bank=cold_brier["_selected_bank"],
                live_bank=cold_brier["_terminal_live_bank"],
                polyak_bank=cold_brier["_terminal_polyak_bank"],
            )
        ev_cold_brier = _evaluate_fmnist_bank_val_and_test(
            arch, cold_brier["_selected_bank"], splits, test_x, test_y
        )

        print(
            f"  [P1-D Brier Seed {s_val}] "
            f"Warm Brier val_brier={ev_warm_brier['pooled_3976']['brier']:.6f} val_nll={ev_warm_brier['pooled_3976']['nll']:.6f} "
            f"test_brier={ev_warm_brier['test_10000']['brier']:.6f} test_nll={ev_warm_brier['test_10000']['nll']:.6f} | "
            f"Cold Brier val_brier={ev_cold_brier['pooled_3976']['brier']:.6f} test_brier={ev_cold_brier['test_10000']['brier']:.6f}"
        )

        p1d_per_seed[f"seed_{s_val}"] = {
            "seed": int(s_val),
            "Brier_PrO_EFP_Warm": {
                **{k: v for k, v in warm_brier.items() if not k.startswith("_")},
                "eval_selected": ev_warm_brier,
            },
            "Brier_PrO_EFP_Cold": {
                **{k: v for k, v in cold_brier.items() if not k.startswith("_")},
                "eval_selected": ev_cold_brier,
            },
        }

    # 5. P1-C: 4-Domain Heterogeneous FashionMNIST (`load_fmnist_heterogeneous_splits`) across seeds
    existing_p1_json = results_dir / "run_p1_pure_pro_fmnist.json"
    p1c_per_seed: Dict[str, Any] = {}
    if existing_p1_json.exists():
        import json as _json
        with open(existing_p1_json, "r", encoding="utf-8") as _f:
            _prev_p1 = _json.load(_f)
        if "p1_c_heterogeneous_4domain_fmnist" in _prev_p1:
            p1c_per_seed = _prev_p1["p1_c_heterogeneous_4domain_fmnist"].get("per_seed", {})

    print("\n--- [Run P1-C] 4-Domain Heterogeneous FashionMNIST (Seeds 11, 22, 33) ---")
    splits_het = load_fmnist_heterogeneous_splits(split_seed=1729)
    het_test_x, het_test_y = splits_het.get_test_split(unseal_override=True)
    het_test_dom = splits_het._test_domains_sealed

    for s_val in seeds:
        if f"seed_{s_val}" in p1c_per_seed:
            continue
        prior_bank_h = _load_or_build_cold_prior_bank_for_seed(arch, seed=s_val)
        de_het = _run_method_a_de_f3(
            arch=arch,
            splits=splits_het,
            init_cold_bank=prior_bank_h,
            seed=s_val,
            cold_epochs=24,
            warm_epochs=12,
        )
        cold_de_h_bank = de_het["cold_24ep"][
            "_polyak_bank" if de_het["cold_24ep"]["deployed_key"] == "polyak_bank" else "_cal_selected_bank"
        ]
        warm_de_h_bank = de_het["warm_12ep"][
            "_polyak_bank" if de_het["warm_12ep"]["deployed_key"] == "polyak_bank" else "_cal_selected_bank"
        ]
        warm_init_h_bank = de_het["cold_24ep"]["_cal_selected_bank"]

        ev_het_de_cold = _evaluate_fmnist_bank_val_and_test(
            arch, cold_de_h_bank, splits_het, het_test_x, het_test_y, test_domains=het_test_dom
        )
        ev_het_de_warm = _evaluate_fmnist_bank_val_and_test(
            arch, warm_de_h_bank, splits_het, het_test_x, het_test_y, test_domains=het_test_dom
        )

        # Cold 24p Pure PrO-EFP (Stein and SGHMC) + Joint PrO-SGHMC
        het_cold_stein = run_pure_pro_efp_trajectory(
            arch=arch,
            splits=splits_het,
            init_bank=prior_bank_h,
            passes=24,
            eta=0.0006,
            seed=s_val,
            noise_mode="zero_noise_stein",
            score_mode="log",
            birth_death_enabled=True,
            kappa_ramp_passes=6,
        )
        ev_het_cold_stein = _evaluate_fmnist_bank_val_and_test(
            arch, het_cold_stein["_selected_bank"], splits_het, het_test_x, het_test_y, test_domains=het_test_dom
        )

        het_cold_sghmc = run_pure_pro_efp_trajectory(
            arch=arch,
            splits=splits_het,
            init_bank=prior_bank_h,
            passes=24,
            eta=0.0006,
            seed=s_val,
            noise_mode="full_sghmc",
            score_mode="log",
            birth_death_enabled=True,
            kappa_ramp_passes=6,
        )
        ev_het_cold_sghmc = _evaluate_fmnist_bank_val_and_test(
            arch, het_cold_sghmc["_selected_bank"], splits_het, het_test_x, het_test_y, test_domains=het_test_dom
        )

        het_cold_joint = run_pure_joint_pro_sghmc_trajectory(
            arch=arch,
            splits=splits_het,
            init_bank=prior_bank_h,
            passes=24,
            eta=0.0006,
            seed=s_val,
            noise_mode="zero_noise_stein",
            birth_death_enabled=True,
            kappa_ramp_passes=6,
        )
        ev_het_cold_joint = _evaluate_fmnist_bank_val_and_test(
            arch, het_cold_joint["_selected_bank"], splits_het, het_test_x, het_test_y, test_domains=het_test_dom
        )

        # Warm 12p Pure PrO-EFP (Stein and SGHMC) + Joint PrO-SGHMC
        het_warm_stein = run_pure_pro_efp_trajectory(
            arch=arch,
            splits=splits_het,
            init_bank=warm_init_h_bank,
            passes=12,
            eta=0.0006,
            seed=s_val,
            noise_mode="zero_noise_stein",
            score_mode="log",
            birth_death_enabled=True,
            kappa_ramp_passes=0,
        )
        ev_het_warm_stein = _evaluate_fmnist_bank_val_and_test(
            arch, het_warm_stein["_selected_bank"], splits_het, het_test_x, het_test_y, test_domains=het_test_dom
        )

        het_warm_sghmc = run_pure_pro_efp_trajectory(
            arch=arch,
            splits=splits_het,
            init_bank=warm_init_h_bank,
            passes=12,
            eta=0.0003,
            seed=s_val,
            noise_mode="full_sghmc",
            score_mode="log",
            birth_death_enabled=True,
            kappa_ramp_passes=0,
        )
        ev_het_warm_sghmc = _evaluate_fmnist_bank_val_and_test(
            arch, het_warm_sghmc["_selected_bank"], splits_het, het_test_x, het_test_y, test_domains=het_test_dom
        )

        het_warm_joint = run_pure_joint_pro_sghmc_trajectory(
            arch=arch,
            splits=splits_het,
            init_bank=warm_init_h_bank,
            passes=12,
            eta=0.0006,
            seed=s_val,
            noise_mode="zero_noise_stein",
            birth_death_enabled=True,
            kappa_ramp_passes=0,
        )
        ev_het_warm_joint = _evaluate_fmnist_bank_val_and_test(
            arch, het_warm_joint["_selected_bank"], splits_het, het_test_x, het_test_y, test_domains=het_test_dom
        )

        print(
            f"  [P1-C Het Seed {s_val} Cold] "
            f"DE val={ev_het_de_cold['pooled_3976']['nll']:.4f} test={ev_het_de_cold['test_10000']['nll']:.4f} | "
            f"PurePrO(Stein) val={ev_het_cold_stein['pooled_3976']['nll']:.4f} test={ev_het_cold_stein['test_10000']['nll']:.4f} | "
            f"PurePrO(SGHMC) val={ev_het_cold_sghmc['pooled_3976']['nll']:.4f} test={ev_het_cold_sghmc['test_10000']['nll']:.4f} | "
            f"JointPrO val={ev_het_cold_joint['pooled_3976']['nll']:.4f} test={ev_het_cold_joint['test_10000']['nll']:.4f}"
        )
        print(
            f"  [P1-C Het Seed {s_val} Warm] "
            f"DE val={ev_het_de_warm['pooled_3976']['nll']:.4f} test={ev_het_de_warm['test_10000']['nll']:.4f} | "
            f"PurePrO(Stein) val={ev_het_warm_stein['pooled_3976']['nll']:.4f} test={ev_het_warm_stein['test_10000']['nll']:.4f} | "
            f"PurePrO(SGHMC) val={ev_het_warm_sghmc['pooled_3976']['nll']:.4f} test={ev_het_warm_sghmc['test_10000']['nll']:.4f} | "
            f"JointPrO val={ev_het_warm_joint['pooled_3976']['nll']:.4f} test={ev_het_warm_joint['test_10000']['nll']:.4f}"
        )

        p1c_per_seed[f"seed_{s_val}"] = {
            "seed": int(s_val),
            "cold_24pass": {
                "Method_A_DE": ev_het_de_cold,
                "Method_B_Pure_PrO_EFP_Stein": ev_het_cold_stein,
                "Method_B_Pure_PrO_EFP_SGHMC": ev_het_cold_sghmc,
                "Method_C_Joint_Pure_PrO_SGHMC": ev_het_cold_joint,
            },
            "warm_12pass": {
                "Method_A_Continued_DE": ev_het_de_warm,
                "Method_B_Pure_PrO_EFP_Stein": ev_het_warm_stein,
                "Method_B_Pure_PrO_EFP_SGHMC": ev_het_warm_sghmc,
                "Method_C_Joint_Pure_PrO_SGHMC": ev_het_warm_joint,
            },
        }

    # Build 3-seed aggregate summaries
    s_keys = [f"seed_{s}" for s in seeds]

    def _agg_eval(getter) -> Dict[str, Any]:
        evals = [getter(k) for k in s_keys]
        return {
            "pooled_3976": {
                metric: _mean_std_dict([ev["pooled_3976"][metric] for ev in evals])
                for metric in ("nll", "acc", "brier", "ece", "jensen_gap", "force_retention_mean")
            },
            "test_10000": {
                metric: _mean_std_dict([ev["test_10000"][metric] for ev in evals])
                for metric in ("nll", "acc", "brier", "ece", "jensen_gap", "force_retention_mean")
            },
        }

    p1a_summary = {
        "D0": _agg_eval(lambda k: p1a_per_seed[k]["D0"]),
        "D1": _agg_eval(lambda k: p1a_per_seed[k]["D1"]),
        "D2": _agg_eval(lambda k: p1a_per_seed[k]["D2"]),
        "Pure_Log_PrO_EFP_Stein": _agg_eval(lambda k: p1a_per_seed[k]["Pure_Log_PrO_EFP_Stein"]["eval_selected"]),
        "Pure_Log_PrO_EFP_SGHMC": _agg_eval(lambda k: p1a_per_seed[k]["Pure_Log_PrO_EFP_SGHMC"]["eval_selected"]),
        "Joint_Pure_PrO_SGHMC": _agg_eval(lambda k: p1a_per_seed[k]["Joint_Pure_PrO_SGHMC"]["eval_selected"]),
    }

    p1b_summary = {
        "Cold_DE_24ep": _agg_eval(lambda k: p1b_per_seed[k]["Cold_DE_24ep"]),
        "Pure_Log_PrO_EFP_Stein_Unramped": _agg_eval(lambda k: p1b_per_seed[k]["Pure_Log_PrO_EFP_Stein_Unramped"]["eval_selected"]),
        "Pure_Log_PrO_EFP_Stein_Ramp6": _agg_eval(lambda k: p1b_per_seed[k]["Pure_Log_PrO_EFP_Stein_Ramp6"]["eval_selected"]),
        "Pure_Log_PrO_EFP_Stein_Deployed": _agg_eval(lambda k: p1b_per_seed[k]["Pure_Log_PrO_EFP_Stein_Deployed"]["eval_selected"]),
        "Pure_Log_PrO_EFP_SGHMC_Unramped": _agg_eval(lambda k: p1b_per_seed[k]["Pure_Log_PrO_EFP_SGHMC_Unramped"]["eval_selected"]),
        "Pure_Log_PrO_EFP_SGHMC_Ramp6": _agg_eval(lambda k: p1b_per_seed[k]["Pure_Log_PrO_EFP_SGHMC_Ramp6"]["eval_selected"]),
        "Pure_Log_PrO_EFP_SGHMC_Deployed": _agg_eval(lambda k: p1b_per_seed[k]["Pure_Log_PrO_EFP_SGHMC_Deployed"]["eval_selected"]),
        "Joint_Pure_PrO_SGHMC": _agg_eval(lambda k: p1b_per_seed[k]["Joint_Pure_PrO_SGHMC"]["eval_selected"]),
    }

    p1c_summary = {
        "cold_24pass": {
            m_name: _agg_eval(lambda k, mn=m_name: p1c_per_seed[k]["cold_24pass"][mn])
            for m_name in (
                "Method_A_DE",
                "Method_B_Pure_PrO_EFP_Stein",
                "Method_B_Pure_PrO_EFP_SGHMC",
                "Method_C_Joint_Pure_PrO_SGHMC",
            )
        },
        "warm_12pass": {
            m_name: _agg_eval(lambda k, mn=m_name: p1c_per_seed[k]["warm_12pass"][mn])
            for m_name in (
                "Method_A_Continued_DE",
                "Method_B_Pure_PrO_EFP_Stein",
                "Method_B_Pure_PrO_EFP_SGHMC",
                "Method_C_Joint_Pure_PrO_SGHMC",
            )
        },
    }

    p1d_summary = {
        "Brier_PrO_EFP_Warm": _agg_eval(lambda k: p1d_per_seed[k]["Brier_PrO_EFP_Warm"]["eval_selected"]),
        "Brier_PrO_EFP_Cold": _agg_eval(lambda k: p1d_per_seed[k]["Brier_PrO_EFP_Cold"]["eval_selected"]),
    }

    out = {
        "experiment": "Run_P1_100pct_Pure_PrO_Ablation",
        "force_mode": "standard",
        "seeds": list(seeds),
        "p1_a_warm_start_clean_fmnist": {
            "per_seed": p1a_per_seed,
            "summary_3seed": p1a_summary,
        },
        "p1_b_cold_start_clean_fmnist": {
            "per_seed": p1b_per_seed,
            "summary_3seed": p1b_summary,
        },
        "p1_c_heterogeneous_4domain_fmnist": {
            "per_seed": p1c_per_seed,
            "summary_3seed": p1c_summary,
        },
        "p1_d_brier_pro_efp_clean_fmnist": {
            "per_seed": p1d_per_seed,
            "summary_3seed": p1d_summary,
        },
        "wall_time_sec": float(time.perf_counter() - t0),
    }
    out_path = results_dir / "run_p1_pure_pro_fmnist.json"
    _save_json_atomic(out, out_path)
    print(f"\n=== [Run P1 Complete] Saved to {out_path} ({out['wall_time_sec']:.1f}s) ===")
    return out


# ---------------------------------------------------------------------------
# Run P2: Out-of-Distribution (OOD) Evaluation Suite on FashionMNIST Banks (§3)
# ---------------------------------------------------------------------------

def run_p2_ood_suite_fmnist(
    results_dir: Path = PURE_PRO_OOD_RESULTS_DIR,
    snap_dir: Path = PURE_PRO_OOD_SNAPSHOTS_DIR,
    seeds: Tuple[int, ...] = (11, 22, 33),
) -> Dict[str, Any]:
    """Execute Run P2 (§3.1 & §3.2):
    Zero-retraining evaluation of all saved 8-network banks from Run P1 across `seeds`:
      - Panel 1 (§3.1): Covariate-Shifted OOD on FashionMNIST-C (5 corruptions x severities {1, 3, 5})
      - Panel 2 (§3.2): Unseen-Class Semantic OOD on MNIST (Near-OOD) and KMNIST (Far-OOD) vs FashionMNIST ID
    """
    t0 = time.perf_counter()
    results_dir.mkdir(parents=True, exist_ok=True)
    print("\n================================================================================")
    print("=== [Run P2] Out-of-Distribution (OOD) Suite on FashionMNIST (Zero Retraining) ===")
    print("================================================================================")

    splits = load_host_fashion_mnist_splits(split_seed=1729)
    id_test_x, id_test_y = splits.get_test_split(unseal_override=True)
    arch = build_tier0_fmnist_cnn()

    print("  [Run P2] Preparing FashionMNIST-C (5 corruptions x severities {1,3,5}) and MNIST/KMNIST OOD sets...")
    fmnist_c_suites, fmnist_c_y = build_fashion_mnist_c_test_suites(
        fmnist_mean=splits.mean,
        fmnist_std=splits.std,
    )
    sem_ood_sets = load_mnist_and_kmnist_ood_test(
        fmnist_mean=splits.mean,
        fmnist_std=splits.std,
    )
    mnist_x, _ = sem_ood_sets["mnist"]
    kmnist_x, _ = sem_ood_sets["kmnist"]

    predictor_specs = [
        ("D0_Warm_DE", "fmnist_d0_seed{seed}.npz"),
        ("D1_Continued_DE", "fmnist_d1_seed{seed}.npz"),
        ("D2_WeightAvg_DE", "fmnist_d2_seed{seed}.npz"),
        ("Pure_Log_PrO_EFP_Warm_Stein", "fmnist_pure_log_pro_warm_stein_seed{seed}.npz"),
        ("Pure_Log_PrO_EFP_Warm_SGHMC", "fmnist_pure_log_pro_warm_sghmc_seed{seed}.npz"),
        ("Brier_PrO_EFP_Warm", "fmnist_brier_pro_warm_seed{seed}.npz"),
        ("Joint_Pure_PrO_SGHMC_Warm", "fmnist_joint_pure_pro_warm_seed{seed}.npz"),
        ("Cold_DE_24ep", "fmnist_cold_de_24ep_seed{seed}.npz"),
        ("Pure_Log_PrO_EFP_Cold_Stein", "fmnist_pure_log_pro_cold_stein_seed{seed}.npz"),
        ("Pure_Log_PrO_EFP_Cold_SGHMC", "fmnist_pure_log_pro_cold_sghmc_seed{seed}.npz"),
        ("Brier_PrO_EFP_Cold", "fmnist_brier_pro_cold_seed{seed}.npz"),
        ("Joint_Pure_PrO_SGHMC_Cold", "fmnist_joint_pure_pro_cold_seed{seed}.npz"),
    ]

    corruptions = ("gaussian_noise", "shot_noise", "motion_blur", "contrast", "rotation")
    severities = (1, 3, 5)

    per_seed_results: Dict[str, Any] = {}
    for s_val in seeds:
        print(f"\n--- [Run P2] Evaluating OOD Suite for Seed {s_val} ---")
        seed_rec: Dict[str, Any] = {}
        for pred_name, fname_tmpl in predictor_specs:
            fpath = snap_dir / fname_tmpl.format(seed=s_val)
            if not fpath.exists():
                raise FileNotFoundError(f"Missing P1 checkpoint {fpath}; run P1 first.")
            bank = np.asarray(np.load(fpath, allow_pickle=True)["bank"], dtype=np.float32)

            # 1. ID Test & Semantic OOD (MNIST & KMNIST)
            id_p_mix, id_p_mem = predict_bank_probs_and_members(arch, bank, id_test_x)
            id_cls = compute_classification_metrics(id_p_mix, id_test_y)
            id_cls.pop("reliability", None)

            mnist_p_mix, mnist_p_mem = predict_bank_probs_and_members(arch, bank, mnist_x)
            kmnist_p_mix, kmnist_p_mem = predict_bank_probs_and_members(arch, bank, kmnist_x)

            mnist_ood = evaluate_semantic_ood_pair(id_p_mix, id_p_mem, mnist_p_mix, mnist_p_mem)
            kmnist_ood = evaluate_semantic_ood_pair(id_p_mix, id_p_mem, kmnist_p_mix, kmnist_p_mem)

            # 2. Covariate-Shifted OOD (FashionMNIST-C across 5 corruptions x 3 severities = 15 pairs)
            by_corruption: Dict[str, Any] = {}
            by_severity: Dict[str, Dict[str, List[float]]] = {
                str(s): {"nll": [], "ece": [], "brier": [], "acc": []} for s in severities
            }
            all_15_nll, all_15_ece, all_15_brier, all_15_acc = [], [], [], []

            for c_name in corruptions:
                by_corruption[c_name] = {}
                for s in severities:
                    x_cs = fmnist_c_suites[c_name][s]
                    p_mix_cs, _ = predict_bank_probs_and_members(arch, bank, x_cs)
                    m_cs = compute_classification_metrics(p_mix_cs, fmnist_c_y)
                    rec_cs = {
                        "nll": float(m_cs["mixture_nll"]),
                        "ece": float(m_cs["ece"]),
                        "brier": float(m_cs["brier"]),
                        "acc": float(m_cs["accuracy"]),
                    }
                    by_corruption[c_name][f"severity_{s}"] = rec_cs
                    by_severity[str(s)]["nll"].append(rec_cs["nll"])
                    by_severity[str(s)]["ece"].append(rec_cs["ece"])
                    by_severity[str(s)]["brier"].append(rec_cs["brier"])
                    by_severity[str(s)]["acc"].append(rec_cs["acc"])
                    all_15_nll.append(rec_cs["nll"])
                    all_15_ece.append(rec_cs["ece"])
                    all_15_brier.append(rec_cs["brier"])
                    all_15_acc.append(rec_cs["acc"])

            severity_means = {
                f"severity_{s}": {
                    "mean_nll": float(np.mean(by_severity[str(s)]["nll"])),
                    "mean_ece": float(np.mean(by_severity[str(s)]["ece"])),
                    "mean_brier": float(np.mean(by_severity[str(s)]["brier"])),
                    "mean_acc": float(np.mean(by_severity[str(s)]["acc"])),
                }
                for s in severities
            }
            fmnist_c_overall = {
                "mean_nll": float(np.mean(all_15_nll)),
                "mean_ece": float(np.mean(all_15_ece)),
                "mean_brier": float(np.mean(all_15_brier)),
                "mean_acc": float(np.mean(all_15_acc)),
            }

            seed_rec[pred_name] = {
                "id_test_10000": id_cls,
                "covariate_shift_fmnist_c": {
                    "overall_mean": fmnist_c_overall,
                    "by_severity": severity_means,
                    "by_corruption": by_corruption,
                },
                "semantic_ood": {
                    "mnist_near_ood": mnist_ood,
                    "kmnist_far_ood": kmnist_ood,
                },
            }
            print(
                f"  [Seed {s_val} | {pred_name:28s}] "
                f"FMNIST-C: NLL={fmnist_c_overall['mean_nll']:.4f} ECE={fmnist_c_overall['mean_ece']:.4f} "
                f"Brier={fmnist_c_overall['mean_brier']:.4f} Acc={fmnist_c_overall['mean_acc']:.4f} | "
                f"MNIST: Conf={mnist_ood['ood_mean_confidence']:.4f} AUROC(H)={mnist_ood['auroc_entropy']:.4f} AUROC(MI)={mnist_ood['auroc_mi']:.4f} FPR95(H)={mnist_ood['fpr95_entropy']:.4f} | "
                f"KMNIST: Conf={kmnist_ood['ood_mean_confidence']:.4f} AUROC(H)={kmnist_ood['auroc_entropy']:.4f} AUROC(MI)={kmnist_ood['auroc_mi']:.4f}"
            )
        per_seed_results[f"seed_{s_val}"] = seed_rec

    # Aggregate across seeds
    s_keys = [f"seed_{s}" for s in seeds]
    summary_3seed: Dict[str, Any] = {}
    for pred_name, _ in predictor_specs:
        summary_3seed[pred_name] = {
            "id_test_10000": {
                m: _mean_std_dict([per_seed_results[k][pred_name]["id_test_10000"][m] for k in s_keys])
                for m in ("mixture_nll", "accuracy", "brier", "ece")
            },
            "covariate_shift_fmnist_c": {
                "overall": {
                    m: _mean_std_dict([per_seed_results[k][pred_name]["covariate_shift_fmnist_c"]["overall_mean"][m] for k in s_keys])
                    for m in ("mean_nll", "mean_ece", "mean_brier", "mean_acc")
                },
                "by_severity": {
                    f"severity_{s}": {
                        m: _mean_std_dict([per_seed_results[k][pred_name]["covariate_shift_fmnist_c"]["by_severity"][f"severity_{s}"][m] for k in s_keys])
                        for m in ("mean_nll", "mean_ece", "mean_brier", "mean_acc")
                    }
                    for s in severities
                },
            },
            "semantic_ood": {
                ood_key: {
                    m: _mean_std_dict([per_seed_results[k][pred_name]["semantic_ood"][ood_key][m] for k in s_keys])
                    for m in (
                        "id_mean_confidence",
                        "ood_mean_confidence",
                        "id_mean_entropy",
                        "ood_mean_entropy",
                        "id_mean_mi",
                        "ood_mean_mi",
                        "auroc_entropy",
                        "auroc_mi",
                        "fpr95_entropy",
                        "fpr95_mi",
                    )
                }
                for ood_key in ("mnist_near_ood", "kmnist_far_ood")
            },
        }

    out = {
        "experiment": "Run_P2_OOD_Evaluation_Suite_FashionMNIST",
        "seeds": list(seeds),
        "corruptions": list(corruptions),
        "severities": list(severities),
        "per_seed": per_seed_results,
        "summary_3seed": summary_3seed,
        "wall_time_sec": float(time.perf_counter() - t0),
    }
    out_path = results_dir / "run_p2_ood_suite_fmnist.json"
    _save_json_atomic(out, out_path)
    print(f"\n=== [Run P2 Complete] Saved to {out_path} ({out['wall_time_sec']:.1f}s) ===")
    return out


# ---------------------------------------------------------------------------
# Run P3: CIFAR-10 ResNet-20-FRN Confirmation (§4)
# ---------------------------------------------------------------------------

@dataclass
class HostCIFAR10Splits:
    """Host-resident CIFAR-10 splits with stratified cal_1024 and eval_3976 validation panels."""

    n_train: int
    train_source: HostArrayBatchSource
    cal_1024_x: np.ndarray
    cal_1024_y: np.ndarray
    eval_3976_x: np.ndarray
    eval_3976_y: np.ndarray
    val_5000_x: np.ndarray
    val_5000_y: np.ndarray
    test_10000_x: np.ndarray
    test_10000_y: np.ndarray
    mean: np.ndarray
    std: np.ndarray


def build_host_cifar10_splits(dataset: NNDataset, split_seed: int = 1729) -> HostCIFAR10Splits:
    """Partition the 5,000 stratified CIFAR-10 validation examples into cal_1024 and eval_3976."""
    val_x = np.asarray(dataset.val_images, dtype=np.float32)
    val_y = np.asarray(dataset.val_labels, dtype=np.int32)
    cal_counts = [103 if c < 4 else 102 for c in range(10)]
    rng = np.random.default_rng(split_seed + 200)
    cal_list, eval_list = [], []
    for c in range(10):
        c_idx = np.flatnonzero(val_y == c)
        perm = rng.permutation(c_idx)
        n_cal = cal_counts[c]
        cal_list.append(perm[:n_cal])
        eval_list.append(perm[n_cal:])
    cal_idx = rng.permutation(np.concatenate(cal_list)).astype(np.int64)
    eval_idx = rng.permutation(np.concatenate(eval_list)).astype(np.int64)

    train_source = HostArrayBatchSource(
        images=np.asarray(dataset.train_images, dtype=np.float32),
        labels=np.asarray(dataset.train_labels, dtype=np.int32),
    )
    return HostCIFAR10Splits(
        n_train=int(dataset.n_train),
        train_source=train_source,
        cal_1024_x=val_x[cal_idx],
        cal_1024_y=val_y[cal_idx],
        eval_3976_x=val_x[eval_idx],
        eval_3976_y=val_y[eval_idx],
        val_5000_x=val_x,
        val_5000_y=val_y,
        test_10000_x=np.asarray(dataset.test_images, dtype=np.float32),
        test_10000_y=np.asarray(dataset.test_labels, dtype=np.int32),
        mean=np.asarray(dataset.mean, dtype=np.float32),
        std=np.asarray(dataset.std, dtype=np.float32),
    )


def _train_or_load_cifar10_de_baselines_for_seed(
    arch: ArchitectureSpec,
    dataset: NNDataset,
    c_splits: HostCIFAR10Splits,
    seed: int,
    continuation_epochs: int = 12,
    snap_dir: Path = PURE_PRO_OOD_SNAPSHOTS_DIR,
) -> Dict[str, np.ndarray]:
    """Load or train CIFAR-10 ResNet-20-FRN Warm DE (D0), Continued DE (D1), and
    Weight-Averaged DE (D2, 2-pass Polyak half-life) for `seed`.
    """
    from pro_efp.nn.core import prepare_batch_images as _prep_cifar_batch
    from pro_efp.nn.methods import _de_member_loss, train_deep_ensemble

    snap_dir.mkdir(parents=True, exist_ok=True)
    d0_path = snap_dir / f"cifar10_d0_seed{seed}.npz"
    d1_path = snap_dir / f"cifar10_d1_seed{seed}.npz"
    d2_path = snap_dir / f"cifar10_d2_seed{seed}.npz"

    if d0_path.exists() and d1_path.exists() and d2_path.exists():
        return {
            "d0_bank": np.asarray(np.load(d0_path, allow_pickle=True)["bank"], dtype=np.float32),
            "d1_bank": np.asarray(np.load(d1_path, allow_pickle=True)["bank"], dtype=np.float32),
            "d2_bank": np.asarray(np.load(d2_path, allow_pickle=True)["bank"], dtype=np.float32),
        }

    legacy_warm = PROJECT_ROOT / "snapshots" / "nn" / f"tier1_seed{seed}_de_warm.npz"
    seed11_warm = PROJECT_ROOT / "snapshots" / "nn" / "tier1_seed11_de_warm.npz"
    n_train = dataset.n_train
    n_particles = 8
    batch_size = 128
    steps_per_epoch = n_train // batch_size
    momentum = 0.9

    if legacy_warm.exists():
        print(f"  [P3 CIFAR-10 Seed {seed}] Loading existing Warm DE (D0) from {legacy_warm.name}...")
        w_d = np.load(legacy_warm, allow_pickle=True)
        d0_bank = np.asarray(w_d["members"], dtype=np.float32)
        d0_vels = (
            np.asarray(w_d["velocities"], dtype=np.float32)
            if "velocities" in w_d
            else np.zeros_like(d0_bank, dtype=np.float32)
        )
    elif seed11_warm.exists():
        print(
            f"  [P3 CIFAR-10 Seed {seed}] Branching seed-specific Warm DE (D0) from {seed11_warm.name} "
            f"(1 independent SGD epoch at lr=0.0015)..."
        )
        w11 = np.load(seed11_warm, allow_pickle=True)
        base_bank = np.asarray(w11["final_epoch_members"], dtype=np.float32)
        base_vels = (
            np.asarray(w11["velocities"], dtype=np.float32)
            if "velocities" in w11
            else np.zeros_like(base_bank, dtype=np.float32)
        )

        @jax.jit
        def _branch_d0_epoch(th_bank, vel_bank, perms_batches):
            def _b_step(carry, inputs):
                th_b, vel_b = carry
                ids_bank_s, step_idx = inputs
                aug_keys = jax.random.split(jax.random.PRNGKey(650_000 * int(seed) + step_idx), n_particles)

                def _m_body(_, m_inp):
                    th, vel, ids_b, aug_k = m_inp
                    x_b, y_b = _prep_cifar_batch(dataset, ids_b, aug_key=aug_k)
                    g = jax.grad(_de_member_loss, argnums=1)(arch, th, x_b, y_b, n_train, 0.0)
                    vel_next = jnp.float32(momentum) * vel + g
                    th_next = th - jnp.float32(0.0015) * vel_next
                    return None, (th_next, vel_next)

                _, (th_next, vel_next) = jax.lax.scan(_m_body, None, (th_b, vel_b, ids_bank_s, aug_keys))
                return (th_next, vel_next), None

            (th_o, vel_o), _ = jax.lax.scan(
                _b_step, (th_bank, vel_bank), (perms_batches, jnp.arange(steps_per_epoch, dtype=jnp.int32))
            )
            return th_o, vel_o

        rngs_d0 = [np.random.default_rng(250_000 * int(seed) + 1_000 * int(m) + 5) for m in range(n_particles)]
        perms_d0 = np.stack(
            [rngs_d0[m].permutation(n_train)[: steps_per_epoch * batch_size].astype(np.int32) for m in range(n_particles)],
            axis=0,
        )
        perms_d0_b = jnp.asarray(
            perms_d0.reshape(n_particles, steps_per_epoch, batch_size).transpose(1, 0, 2),
            dtype=jnp.int32,
        )
        th_d0, vel_d0 = _branch_d0_epoch(
            jnp.asarray(base_bank, dtype=jnp.float32),
            jnp.asarray(base_vels, dtype=jnp.float32),
            perms_d0_b,
        )
        d0_bank = np.asarray(th_d0, dtype=np.float32)
        d0_vels = np.asarray(vel_d0, dtype=np.float32)
    else:
        print(f"  [P3 CIFAR-10 Seed {seed}] Training Warm DE (D0, 100 epochs)...")
        de_warm = train_deep_ensemble(
            arch=arch,
            dataset=dataset,
            n_particles=8,
            epochs=100,
            seed=seed,
            lr0=0.1,
            batch_size=128,
            momentum=0.9,
        )
        d0_bank = np.asarray(de_warm.members, dtype=np.float32)
        d0_vels = np.asarray(de_warm.velocities, dtype=np.float32)
        np.savez(
            legacy_warm,
            members=d0_bank,
            final_epoch_members=np.asarray(de_warm.final_epoch_members, dtype=np.float32),
            velocities=d0_vels,
            rms_grad=np.asarray(de_warm.rms_grad, dtype=np.float32),
            gradient_pass_equivalents=np.float64(de_warm.gradient_pass_equivalents),
            wall_time_sec=np.float64(de_warm.wall_time_sec),
        )

    np.savez(d0_path, bank=d0_bank)

    # Run equal-compute DE continuation (cosine LR 0.0015 -> 0.00015) tracking
    # both per-member cal_1024-selected bank (D1) and 2-pass Polyak weight-averaged bank (D2)
    print(f"  [P3 CIFAR-10 Seed {seed}] Running {continuation_epochs}-epoch Continued DE (D1) & Polyak DE (D2)...")
    total_steps = max(1, continuation_epochs * steps_per_epoch)
    lr0 = 0.0015
    lr_min_ratio = 0.1
    alpha_step = 1.0 - math.pow(2.0, -1.0 / float(2 * steps_per_epoch))

    @jax.jit
    def _run_cont_epoch(th_bank, vel_bank, poly_bank, perms_batches, epoch_start_step):
        def _batch_step(carry, inputs):
            th_b, vel_b, poly_b = carry
            ids_bank_s, step_idx = inputs
            c_frac = 0.5 * (1.0 + jnp.cos(jnp.pi * step_idx.astype(jnp.float32) / float(total_steps)))
            lr_t = jnp.float32(lr0) * (jnp.float32(lr_min_ratio) + jnp.float32(1.0 - lr_min_ratio) * c_frac)
            aug_keys = jax.random.split(jax.random.PRNGKey(700_000 * int(seed) + step_idx), n_particles)

            def _member_body(_, m_inp):
                th, vel, ids_b, aug_k = m_inp
                x_b, y_b = _prep_cifar_batch(dataset, ids_b, aug_key=aug_k)
                g = jax.grad(_de_member_loss, argnums=1)(arch, th, x_b, y_b, n_train, 0.0)
                vel_next = jnp.float32(momentum) * vel + g
                th_next = th - lr_t * vel_next
                return None, (th_next, vel_next)

            _, (th_next, vel_next) = jax.lax.scan(
                _member_body, None, (th_b, vel_b, ids_bank_s, aug_keys)
            )
            a_f = jnp.float32(alpha_step)
            poly_next = (jnp.float32(1.0) - a_f) * poly_b + a_f * th_next
            return (th_next, vel_next, poly_next), None

        step_indices = epoch_start_step + jnp.arange(steps_per_epoch, dtype=jnp.int32)
        (th_out, vel_out, poly_out), _ = jax.lax.scan(
            _batch_step, (th_bank, vel_bank, poly_bank), (perms_batches, step_indices)
        )
        return th_out, vel_out, poly_out

    thetas = jnp.asarray(d0_bank, dtype=jnp.float32)
    velocities = jnp.asarray(d0_vels, dtype=jnp.float32)
    poly_bank = jnp.asarray(d0_bank, dtype=jnp.float32)

    init_cal = evaluate_bank_panel_detailed(arch, d0_bank, c_splits.cal_1024_x, c_splits.cal_1024_y, chunk_size=256)
    best_d1_thetas = np.array(d0_bank, dtype=np.float32, copy=True)
    best_d1_member_nlls = np.asarray(init_cal["member_nlls"], dtype=np.float64).copy()
    best_d2_bank = np.array(d0_bank, dtype=np.float32, copy=True)
    best_d2_cal_nll = float(init_cal["nll"])

    rngs = [np.random.default_rng(300_000 * int(seed) + 1_000 * int(m) + 13) for m in range(n_particles)]
    global_step = 0
    for _ in range(continuation_epochs):
        perms = np.stack(
            [rngs[m].permutation(n_train)[: steps_per_epoch * batch_size].astype(np.int32) for m in range(n_particles)],
            axis=0,
        )
        perms_batches = jnp.asarray(
            perms.reshape(n_particles, steps_per_epoch, batch_size).transpose(1, 0, 2),
            dtype=jnp.int32,
        )
        thetas, velocities, poly_bank = _run_cont_epoch(
            thetas, velocities, poly_bank, perms_batches, jnp.int32(global_step)
        )
        global_step += steps_per_epoch

        ep_live_cal = evaluate_bank_panel_detailed(arch, thetas, c_splits.cal_1024_x, c_splits.cal_1024_y, chunk_size=256)
        for m in range(n_particles):
            if ep_live_cal["member_nlls"][m] < best_d1_member_nlls[m]:
                best_d1_member_nlls[m] = float(ep_live_cal["member_nlls"][m])
                best_d1_thetas[m] = np.asarray(thetas[m], dtype=np.float32)

        ep_poly_cal = evaluate_bank_panel_detailed(arch, poly_bank, c_splits.cal_1024_x, c_splits.cal_1024_y, chunk_size=256)
        if float(ep_poly_cal["nll"]) < best_d2_cal_nll:
            best_d2_cal_nll = float(ep_poly_cal["nll"])
            best_d2_bank = np.array(poly_bank, dtype=np.float32, copy=True)

    np.savez(d1_path, bank=best_d1_thetas)
    np.savez(d2_path, bank=best_d2_bank)
    return {
        "d0_bank": d0_bank,
        "d1_bank": best_d1_thetas,
        "d2_bank": best_d2_bank,
    }


def evaluate_cifar10c_raw_and_brier_multi(
    arch: ArchitectureSpec,
    predictors: Dict[str, np.ndarray],
    cifar10_mean: np.ndarray,
    cifar10_std: np.ndarray,
    data_dir: Path = DATA_ROOT,
    chunk_size: int = 512,
) -> Dict[str, Dict[str, Any]]:
    """Evaluate multiple 8-network banks on CIFAR-10-C (15 corruptions x 5 severities)
    in a single streaming pass using a fused multi-predictor GPU kernel, recording NLL, ECE, Brier,
    and Accuracy per severity and overall (§4.2).
    """
    import io

    tar_path = data_dir / "cifar10c" / "CIFAR-10-C.tar"
    p_names = list(predictors.keys())
    n_preds = len(p_names)
    stacked_banks = jnp.asarray(
        np.stack([predictors[pn] for pn in p_names], axis=0), dtype=jnp.float32
    )  # (P, N, d)
    flat_banks = stacked_banks.reshape(-1, arch.dim)  # (P*N, d)
    n_particles = stacked_banks.shape[1]

    cache_key = ("cifar10c_fused_mix_probs", n_preds, n_particles)
    if cache_key not in arch._compiled_cache:
        @jax.jit
        def _fused_mix_probs(all_th: jnp.ndarray, x_c: jnp.ndarray) -> jnp.ndarray:
            logits_flat = jax.lax.map(lambda th: arch.apply(th, x_c), all_th)  # (P*N, B, K)
            probs_flat = jax.nn.softmax(logits_flat, axis=-1)
            probs_pn = probs_flat.reshape((n_preds, n_particles, x_c.shape[0], arch.num_classes))
            return jnp.mean(probs_pn, axis=1)  # (P, B, K)

        arch._compiled_cache[cache_key] = _fused_mix_probs
    _fused_mix_probs = arch._compiled_cache[cache_key]

    records = {
        p_name: {s: {"nll": [], "ece": [], "brier": [], "acc": []} for s in range(1, 6)}
        for p_name in p_names
    }

    with tarfile.open(tar_path, "r") as tar:
        lbl_member = tar.extractfile("CIFAR-10-C/labels.npy")
        all_labels = np.load(io.BytesIO(lbl_member.read())).astype(np.int32)

        for corr in CIFAR10C_CORRUPTIONS:
            m = tar.extractfile(f"CIFAR-10-C/{corr}.npy")
            corr_imgs = np.load(io.BytesIO(m.read()))  # (50000, 32, 32, 3)
            for sev in range(1, 6):
                s_start = (sev - 1) * 10_000
                s_end = sev * 10_000
                x_raw = corr_imgs[s_start:s_end].astype(np.float32) / 255.0
                x_norm = ((x_raw - cifar10_mean) / cifar10_std).astype(np.float32)
                y_sev = all_labels[s_start:s_end]

                chunks_p = []
                for c_start in range(0, 10_000, chunk_size):
                    c_end = min(c_start + chunk_size, 10_000)
                    x_c = jnp.asarray(x_norm[c_start:c_end], dtype=jnp.float32)
                    chunks_p.append(np.asarray(_fused_mix_probs(flat_banks, x_c), dtype=np.float64))
                p_mix_all_preds = np.concatenate(chunks_p, axis=1)  # (P, 10000, K)

                for p_idx, p_name in enumerate(p_names):
                    met = compute_classification_metrics(p_mix_all_preds[p_idx], y_sev)
                    records[p_name][sev]["nll"].append(float(met["mixture_nll"]))
                    records[p_name][sev]["ece"].append(float(met["ece"]))
                    records[p_name][sev]["brier"].append(float(met["brier"]))
                    records[p_name][sev]["acc"].append(float(met["accuracy"]))

    summaries: Dict[str, Dict[str, Any]] = {}
    for p_name in predictors:
        by_sev = {}
        all_nll, all_ece, all_brier, all_acc = [], [], [], []
        for sev in range(1, 6):
            by_sev[f"severity_{sev}"] = {
                "mean_nll": float(np.mean(records[p_name][sev]["nll"])),
                "mean_ece": float(np.mean(records[p_name][sev]["ece"])),
                "mean_brier": float(np.mean(records[p_name][sev]["brier"])),
                "mean_acc": float(np.mean(records[p_name][sev]["acc"])),
            }
            all_nll.extend(records[p_name][sev]["nll"])
            all_ece.extend(records[p_name][sev]["ece"])
            all_brier.extend(records[p_name][sev]["brier"])
            all_acc.extend(records[p_name][sev]["acc"])
        summaries[p_name] = {
            "overall_mean": {
                "mean_nll": float(np.mean(all_nll)),
                "mean_ece": float(np.mean(all_ece)),
                "mean_brier": float(np.mean(all_brier)),
                "mean_acc": float(np.mean(all_acc)),
            },
            "by_severity": by_sev,
        }
    return summaries


def run_p3_cifar10_resnet20_confirmation(
    results_dir: Path = PURE_PRO_OOD_RESULTS_DIR,
    snap_dir: Path = PURE_PRO_OOD_SNAPSHOTS_DIR,
    seeds: Tuple[int, ...] = (11, 22, 33),
    passes: int = 4,
) -> Dict[str, Any]:
    """Execute Run P3 (§4): CIFAR-10 ResNet-20-FRN Confirmation across `seeds`:
      - Compares Warm DE (D0), Continued DE (D1), Weight-Averaged DE (D2),
        Pure Log-PrO-EFP (`force_mode='standard'`, shared minibatch crop+flip),
        and Pure Brier-PrO-EFP (`score_mode='brier'`, shared minibatch crop+flip).
      - Evaluates on:
        1. CIFAR-10 Val (`cal_1024`, `eval_3976`) and Test (`10,000`)
        2. Covariate-Shifted OOD: CIFAR-10-C (15 corruptions x 5 severities)
        3. Unseen-Class Semantic OOD: SVHN Test (`26,032`) and CIFAR-100 Test (`10,000`)
    """
    t0 = time.perf_counter()
    snap_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)
    out_path = results_dir / "run_p3_cifar10_confirmation.json"
    print("\n================================================================================")
    print("=== [Run P3] CIFAR-10 ResNet-20-FRN Pure PrO-EFP & OOD Confirmation Suite ===")
    print("================================================================================")

    dataset = load_cifar10(split_seed=1729)
    c_splits = build_host_cifar10_splits(dataset, split_seed=1729)
    arch = build_tier1_resnet20_frn()
    c_d_cifar = 11_469.0

    svhn_x = np.asarray(load_svhn_test(c_splits.mean, c_splits.std), dtype=np.float32)
    cifar100_x = np.asarray(load_cifar100_test(c_splits.mean, c_splits.std), dtype=np.float32)

    # Adapter so `run_pure_pro_efp_trajectory` can use `c_splits` directly
    class _CIFAR10TrainerSplitsAdapter:
        def __init__(self, cs: HostCIFAR10Splits):
            self.n_train = cs.n_train
            self.train_source = cs.train_source
            self.cal_1024_x = cs.cal_1024_x
            self.cal_1024_y = cs.cal_1024_y

    adapter = _CIFAR10TrainerSplitsAdapter(c_splits)
    pred_names = (
        "D0_Warm_DE",
        "D1_Continued_DE",
        "D2_WeightAvg_DE",
        "Pure_Log_PrO_EFP_Stein",
        "Pure_Log_PrO_EFP_SGHMC",
        "Brier_PrO_EFP",
    )

    per_seed_results: Dict[str, Any] = {}
    if out_path.exists():
        try:
            cached_p3 = json.loads(out_path.read_text(encoding="utf-8"))
            if "per_seed" in cached_p3:
                per_seed_results.update(cached_p3["per_seed"])
        except Exception:
            pass

    for s_val in seeds:
        print(f"\n--- [Run P3] CIFAR-10 ResNet-20-FRN | Seed {s_val} ---")
        de_banks = _train_or_load_cifar10_de_baselines_for_seed(
            arch=arch,
            dataset=dataset,
            c_splits=c_splits,
            seed=s_val,
            continuation_epochs=passes,
            snap_dir=snap_dir,
        )
        d0_bank = de_banks["d0_bank"]
        d1_bank = de_banks["d1_bank"]
        d2_bank = de_banks["d2_bank"]

        # Train or load Pure_Log_PrO_EFP_Stein, Pure_Log_PrO_EFP_SGHMC, and Brier_PrO_EFP
        log_stein_path = snap_dir / f"cifar10_pure_log_pro_stein_seed{s_val}.npz"
        if log_stein_path.exists():
            log_stein_bank = np.asarray(np.load(log_stein_path, allow_pickle=True)["bank"], dtype=np.float32)
        else:
            print(f"  [P3 Seed {s_val}] Running {passes}-pass Pure_Log_PrO_EFP (zero_noise_stein, force_mode='standard')...")
            res_log_stein = run_pure_pro_efp_trajectory(
                arch=arch,
                splits=adapter,
                init_bank=d0_bank,
                passes=passes,
                eta=1.5e-5,
                seed=s_val,
                noise_mode="zero_noise_stein",
                score_mode="log",
                birth_death_enabled=True,
                c_d=c_d_cifar,
                b_theta=512,
                b_z=512,
                r_moves=2,
                augment_cifar=True,
            )
            log_stein_bank = res_log_stein["_selected_bank"]
            np.savez(
                log_stein_path,
                bank=log_stein_bank,
                live_bank=res_log_stein["_terminal_live_bank"],
                polyak_bank=res_log_stein["_terminal_polyak_bank"],
            )

        log_sghmc_path = snap_dir / f"cifar10_pure_log_pro_sghmc_seed{s_val}.npz"
        if log_sghmc_path.exists():
            log_sghmc_bank = np.asarray(np.load(log_sghmc_path, allow_pickle=True)["bank"], dtype=np.float32)
        else:
            print(f"  [P3 Seed {s_val}] Running {passes}-pass Pure_Log_PrO_EFP (full_sghmc, force_mode='standard')...")
            res_log_sghmc = run_pure_pro_efp_trajectory(
                arch=arch,
                splits=adapter,
                init_bank=d0_bank,
                passes=passes,
                eta=1.0e-5,
                seed=s_val,
                noise_mode="full_sghmc",
                score_mode="log",
                birth_death_enabled=True,
                c_d=c_d_cifar,
                b_theta=512,
                b_z=512,
                r_moves=2,
                augment_cifar=True,
            )
            log_sghmc_bank = res_log_sghmc["_selected_bank"]
            np.savez(
                log_sghmc_path,
                bank=log_sghmc_bank,
                live_bank=res_log_sghmc["_terminal_live_bank"],
                polyak_bank=res_log_sghmc["_terminal_polyak_bank"],
            )

        brier_path = snap_dir / f"cifar10_brier_pro_seed{s_val}.npz"
        if brier_path.exists():
            brier_bank = np.asarray(np.load(brier_path, allow_pickle=True)["bank"], dtype=np.float32)
        else:
            print(f"  [P3 Seed {s_val}] Running {passes}-pass Pure Brier_PrO_EFP (score_mode='brier')...")
            res_brier = run_pure_pro_efp_trajectory(
                arch=arch,
                splits=adapter,
                init_bank=d0_bank,
                passes=passes,
                eta=3.0e-5,
                seed=s_val,
                noise_mode="zero_noise_stein",
                score_mode="brier",
                birth_death_enabled=True,
                c_d=c_d_cifar,
                b_theta=512,
                b_z=512,
                r_moves=2,
                augment_cifar=True,
            )
            brier_bank = res_brier["_selected_bank"]
            np.savez(
                brier_path,
                bank=brier_bank,
                live_bank=res_brier["_terminal_live_bank"],
                polyak_bank=res_brier["_terminal_polyak_bank"],
            )

        predictors_seed = {
            "D0_Warm_DE": d0_bank,
            "D1_Continued_DE": d1_bank,
            "D2_WeightAvg_DE": d2_bank,
            "Pure_Log_PrO_EFP_Stein": log_stein_bank,
            "Pure_Log_PrO_EFP_SGHMC": log_sghmc_bank,
            "Brier_PrO_EFP": brier_bank,
        }

        print(f"  [P3 Seed {s_val}] Evaluating CIFAR-10-C (15 corruptions x 5 severities) for all 6 predictors...")
        c10c_multi = evaluate_cifar10c_raw_and_brier_multi(
            arch=arch,
            predictors=predictors_seed,
            cifar10_mean=c_splits.mean,
            cifar10_std=c_splits.std,
            chunk_size=256,
        )

        seed_rec: Dict[str, Any] = {}
        for p_name, p_bank in predictors_seed.items():
            ev_cal = evaluate_bank_panel_detailed(arch, p_bank, c_splits.cal_1024_x, c_splits.cal_1024_y, chunk_size=256)
            ev_val = evaluate_bank_panel_detailed(arch, p_bank, c_splits.eval_3976_x, c_splits.eval_3976_y, chunk_size=256)
            ev_test = evaluate_bank_panel_detailed(arch, p_bank, c_splits.test_10000_x, c_splits.test_10000_y, chunk_size=256)

            id_p_mix, id_p_mem = predict_bank_probs_and_members(arch, p_bank, c_splits.test_10000_x, chunk_size=256)
            svhn_p_mix, svhn_p_mem = predict_bank_probs_and_members(arch, p_bank, svhn_x, chunk_size=256)
            c100_p_mix, c100_p_mem = predict_bank_probs_and_members(arch, p_bank, cifar100_x, chunk_size=256)

            svhn_ood = evaluate_semantic_ood_pair(id_p_mix, id_p_mem, svhn_p_mix, svhn_p_mem)
            c100_ood = evaluate_semantic_ood_pair(id_p_mix, id_p_mem, c100_p_mix, c100_p_mem)

            seed_rec[p_name] = {
                "cal_1024": ev_cal,
                "eval_3976": ev_val,
                "test_10000": ev_test,
                "cifar10c": c10c_multi[p_name],
                "semantic_ood": {
                    "svhn": svhn_ood,
                    "cifar100": c100_ood,
                },
            }
            c10c_ov = c10c_multi[p_name]["overall_mean"]
            print(
                f"  [CIFAR-10 Seed {s_val} | {p_name:24s}] "
                f"Val NLL={ev_val['nll']:.4f} | Test NLL={ev_test['nll']:.4f} Acc={ev_test['acc']:.4f} Brier={ev_test['brier']:.4f} ECE={ev_test['ece']:.4f} | "
                f"C10-C: NLL={c10c_ov['mean_nll']:.4f} ECE={c10c_ov['mean_ece']:.4f} Brier={c10c_ov['mean_brier']:.4f} Acc={c10c_ov['mean_acc']:.4f} | "
                f"SVHN AUROC(H)={svhn_ood['auroc_entropy']:.4f} (MI={svhn_ood['auroc_mi']:.4f}) | "
                f"C100 AUROC(H)={c100_ood['auroc_entropy']:.4f} (MI={c100_ood['auroc_mi']:.4f})"
            )

        per_seed_results[f"seed_{s_val}"] = seed_rec
        _save_json_atomic({"per_seed": per_seed_results}, out_path)

    # 3-seed aggregate summary
    s_keys = [f"seed_{s}" for s in seeds]
    summary_3seed: Dict[str, Any] = {}
    for p_name in pred_names:
        summary_3seed[p_name] = {
            "eval_3976": {
                m: _mean_std_dict([per_seed_results[k][p_name]["eval_3976"][m] for k in s_keys])
                for m in ("nll", "acc", "brier", "ece", "jensen_gap", "force_retention_mean")
            },
            "test_10000": {
                m: _mean_std_dict([per_seed_results[k][p_name]["test_10000"][m] for k in s_keys])
                for m in ("nll", "acc", "brier", "ece", "jensen_gap", "force_retention_mean")
            },
            "cifar10c_overall": {
                m: _mean_std_dict([per_seed_results[k][p_name]["cifar10c"]["overall_mean"][m] for k in s_keys])
                for m in ("mean_nll", "mean_ece", "mean_brier", "mean_acc")
            },
            "cifar10c_by_severity": {
                f"severity_{sev}": {
                    m: _mean_std_dict([per_seed_results[k][p_name]["cifar10c"]["by_severity"][f"severity_{sev}"][m] for k in s_keys])
                    for m in ("mean_nll", "mean_ece", "mean_brier", "mean_acc")
                }
                for sev in range(1, 6)
            },
            "semantic_ood": {
                ood_key: {
                    m: _mean_std_dict([per_seed_results[k][p_name]["semantic_ood"][ood_key][m] for k in s_keys])
                    for m in (
                        "id_mean_confidence",
                        "ood_mean_confidence",
                        "id_mean_entropy",
                        "ood_mean_entropy",
                        "id_mean_mi",
                        "ood_mean_mi",
                        "auroc_entropy",
                        "auroc_mi",
                        "fpr95_entropy",
                        "fpr95_mi",
                    )
                }
                for ood_key in ("svhn", "cifar100")
            },
        }

    out = {
        "experiment": "Run_P3_CIFAR10_ResNet20_FRN_Confirmation",
        "architecture": arch.name,
        "num_params": int(arch.dim),
        "n_train": int(c_splits.n_train),
        "c_d": float(c_d_cifar),
        "b_factor": float(compute_b_factor(c_d_cifar, c_splits.n_train)),
        "seeds": list(seeds),
        "passes": int(passes),
        "per_seed": per_seed_results,
        "summary_3seed": summary_3seed,
        "wall_time_sec": float(time.perf_counter() - t0),
    }
    out_path = results_dir / "run_p3_cifar10_confirmation.json"
    _save_json_atomic(out, out_path)
    print(f"\n=== [Run P3 Complete] Saved to {out_path} ({out['wall_time_sec']:.1f}s) ===")
    return out
