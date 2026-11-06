"""Evaluation metrics, self-consistency certificates, OOD detection, CIFAR-10-C, and fitting diagnostics (§6')."""

from __future__ import annotations

import math
from pathlib import Path
import tarfile
from typing import Any, Dict, List, Optional, Tuple

import jax
import jax.numpy as jnp
import numpy as np

from pro_efp.nn.architectures import ArchitectureSpec
from pro_efp.nn.core import (
    class_probs_from_logits,
    cv_gradient_single,
    evaluate_bank_features_chunked,
    plain_gradient_single,
    ReferenceState,
)
from pro_efp.nn.data import CIFAR10C_CORRUPTIONS, DATA_ROOT, NNDataset, _download_with_fallback


def predict_bank_probs(
    arch: ArchitectureSpec,
    models: jnp.ndarray,
    images: jnp.ndarray,
    eps: float,
    chunk_size: int = 1024,
    return_member_probs: bool = False,
) -> Dict[str, np.ndarray]:
    """Evaluate mixture predictive probabilities for a bank of M networks (M = N or 5N) on un-augmented images (§5.3, §6.1).
    Never averages logits or log-probabilities; always averages probabilities arithmetic-mean wise.
    Returns dict with 'p_bar_raw', 'p_bar_eps' of shape (n_examples, K), and optionally 'member_probs_raw', 'member_probs_eps'.
    """
    if models.ndim == 3:
        # Flatten (5, N, k) -> (5N, k)
        models = models.reshape(-1, models.shape[-1])
    m_nets, dim = models.shape
    n_ex = images.shape[0]
    k_cls = arch.num_classes
    eff_chunk_size = min(chunk_size, 256) if arch.dim > 1_000_000 else chunk_size

    cache_key = ("predict_probs_map",)
    if cache_key not in arch._compiled_cache:
        @jax.jit
        def _probs_map(th_bank, x_c):
            logits = jax.lax.map(lambda th: arch.apply(th, x_c), th_bank)  # (M, B, K)
            return jax.nn.softmax(logits, axis=-1)
        arch._compiled_cache[cache_key] = _probs_map
    _probs_map = arch._compiled_cache[cache_key]

    p_bar_raw_list = []
    member_raw_list = [] if return_member_probs else None

    for start in range(0, n_ex, eff_chunk_size):
        end = min(start + eff_chunk_size, n_ex)
        x_c = images[start:end]
        p_m = np.asarray(_probs_map(models, x_c), dtype=np.float64)  # (M, B, K)

        p_bar_c = np.mean(p_m, axis=0)  # (B, K) arithmetic mean of probabilities
        p_bar_raw_list.append(p_bar_c)
        if return_member_probs:
            member_raw_list.append(p_m)

    p_bar_raw = np.concatenate(p_bar_raw_list, axis=0)  # (n_ex, K)
    p_bar_eps = (1.0 - float(eps)) * p_bar_raw + (float(eps) / float(k_cls))

    out = {
        "p_bar_raw": p_bar_raw,
        "p_bar_eps": p_bar_eps,
    }
    if return_member_probs:
        mem_raw = np.concatenate(member_raw_list, axis=1)  # (M, n_ex, K)
        mem_eps = (1.0 - float(eps)) * mem_raw + (float(eps) / float(k_cls))
        out["member_probs_raw"] = mem_raw
        out["member_probs_eps"] = mem_eps
    return out


def compute_classification_metrics(
    p_bar: np.ndarray,
    labels: np.ndarray,
    num_bins: int = 15,
) -> Dict[str, Any]:
    """Compute Mixture NLL, Accuracy, Multiclass Brier, and 15-bin ECE + reliability diagram (§6.1)."""
    p = np.asarray(p_bar, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    m, k_cls = p.shape

    # Guard against exact 0 in raw softmax only at 1e-300 to avoid -inf while preserving float64 precision
    p_true = np.clip(p[np.arange(m), y], 1e-300, 1.0)
    mixture_nll = float(np.mean(-np.log(p_true)))

    preds = np.argmax(p, axis=-1)
    correct = (preds == y).astype(np.float64)
    accuracy = float(np.mean(correct))

    one_hot = np.eye(k_cls, dtype=np.float64)[y]
    brier = float(np.mean(np.sum((p - one_hot) ** 2, axis=-1)))

    confidences = np.max(p, axis=-1)
    bin_edges = np.linspace(0.0, 1.0, num_bins + 1)
    ece = 0.0
    bin_counts = np.zeros(num_bins, dtype=np.int64)
    bin_accs = np.zeros(num_bins, dtype=np.float64)
    bin_confs = np.zeros(num_bins, dtype=np.float64)

    for b in range(num_bins):
        lo, hi = bin_edges[b], bin_edges[b + 1]
        if b == 0:
            mask = (confidences >= lo) & (confidences <= hi)
        else:
            mask = (confidences > lo) & (confidences <= hi)
        cnt = int(np.sum(mask))
        bin_counts[b] = cnt
        if cnt > 0:
            acc_b = float(np.mean(correct[mask]))
            conf_b = float(np.mean(confidences[mask]))
            bin_accs[b] = acc_b
            bin_confs[b] = conf_b
            ece += (float(cnt) / float(m)) * abs(acc_b - conf_b)

    return {
        "mixture_nll": mixture_nll,
        "accuracy": accuracy,
        "brier": brier,
        "ece": float(ece),
        "reliability": {
            "bin_edges": bin_edges.tolist(),
            "bin_counts": bin_counts.tolist(),
            "bin_accs": bin_accs.tolist(),
            "bin_confs": bin_confs.tolist(),
        },
    }


def evaluate_predictor_on_split(
    arch: ArchitectureSpec,
    models: jnp.ndarray,
    images: jnp.ndarray,
    labels: jnp.ndarray,
    eps: float,
    chunk_size: int = 1024,
) -> Dict[str, Any]:
    """Evaluate a predictor under both the configuration's smoothed model (eps) and raw softmax (§2.1, §6.1)."""
    preds = predict_bank_probs(arch, models, images, eps=eps, chunk_size=chunk_size)
    metrics_eps = compute_classification_metrics(preds["p_bar_eps"], np.asarray(labels))
    metrics_raw = compute_classification_metrics(preds["p_bar_raw"], np.asarray(labels))
    return {
        "eps_model": metrics_eps,
        "raw_model": metrics_raw,
    }


def compute_entropy_and_mi(
    p_bar: np.ndarray,
    member_probs: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Compute predictive entropy H[p_bar] and mutual information H[p_bar] - (1/M) sum_j H[p_j] (§6.1)."""
    p_safe = np.clip(p_bar, 1e-300, 1.0)
    ent_bar = -np.sum(p_safe * np.log(p_safe), axis=-1)
    if member_probs is None:
        return ent_bar, None
    mem_safe = np.clip(member_probs, 1e-300, 1.0)
    ent_mem = -np.sum(mem_safe * np.log(mem_safe), axis=-1)  # (M, n_ex)
    mi = ent_bar - np.mean(ent_mem, axis=0)
    return ent_bar, np.maximum(mi, 0.0)


def compute_auroc_ood_positive(id_scores: np.ndarray, ood_scores: np.ndarray) -> float:
    """Compute exact AUROC with OOD as positive class (1) and ID as negative class (0) (§6.1)."""
    s_id = np.asarray(id_scores, dtype=np.float64).ravel()
    s_ood = np.asarray(ood_scores, dtype=np.float64).ravel()
    n_id = s_id.shape[0]
    n_ood = s_ood.shape[0]
    scores = np.concatenate([s_id, s_ood])
    # Rank with average ties
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty_like(scores, dtype=np.float64)
    sorted_scores = scores[order]
    n_tot = scores.shape[0]
    i = 0
    while i < n_tot:
        j = i + 1
        while j < n_tot and sorted_scores[j] == sorted_scores[i]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        ranks[order[i:j]] = avg_rank
        i = j
    ood_rank_sum = float(np.sum(ranks[n_id:]))
    auroc = (ood_rank_sum - 0.5 * float(n_ood) * float(n_ood + 1)) / float(n_id * n_ood)
    return float(auroc)


def evaluate_ood_suite(
    arch: ArchitectureSpec,
    models: jnp.ndarray,
    id_images: jnp.ndarray,
    svhn_images: jnp.ndarray,
    cifar100_images: jnp.ndarray,
    eps: float,
    compute_mi: bool = True,
    chunk_size: int = 1024,
) -> Dict[str, Any]:
    """Evaluate OOD detection AUROC on SVHN and CIFAR-100 using predictive entropy and mutual information (§6.1)."""
    id_pred = predict_bank_probs(
        arch, models, id_images, eps=eps, chunk_size=chunk_size, return_member_probs=compute_mi
    )
    svhn_pred = predict_bank_probs(
        arch, models, svhn_images, eps=eps, chunk_size=chunk_size, return_member_probs=compute_mi
    )
    c100_pred = predict_bank_probs(
        arch, models, cifar100_images, eps=eps, chunk_size=chunk_size, return_member_probs=compute_mi
    )

    out = {}
    for tag, p_key, m_key in [
        ("eps_model", "p_bar_eps", "member_probs_eps"),
        ("raw_model", "p_bar_raw", "member_probs_raw"),
    ]:
        ent_id, mi_id = compute_entropy_and_mi(id_pred[p_key], id_pred.get(m_key))
        ent_svhn, mi_svhn = compute_entropy_and_mi(svhn_pred[p_key], svhn_pred.get(m_key))
        ent_c100, mi_c100 = compute_entropy_and_mi(c100_pred[p_key], c100_pred.get(m_key))
        res = {
            "svhn_entropy_auroc": compute_auroc_ood_positive(ent_id, ent_svhn),
            "cifar100_entropy_auroc": compute_auroc_ood_positive(ent_id, ent_c100),
        }
        if compute_mi and mi_id is not None:
            res["svhn_mi_auroc"] = compute_auroc_ood_positive(mi_id, mi_svhn)
            res["cifar100_mi_auroc"] = compute_auroc_ood_positive(mi_id, mi_c100)
        out[tag] = res
    return out


def evaluate_cifar10c_suite_multi(
    arch: ArchitectureSpec,
    predictors: Dict[str, jnp.ndarray],
    cifar10_mean: np.ndarray,
    cifar10_std: np.ndarray,
    eps: float,
    data_dir: Path = DATA_ROOT,
    chunk_size: int = 1024,
) -> Dict[str, Dict[str, Any]]:
    """Evaluate multiple predictors on CIFAR-10-C in a single streaming pass over CIFAR-10-C.tar (§6.1)."""
    c_dir = data_dir / "cifar10c"
    tar_path = _download_with_fallback(
        [
            "https://huggingface.co/datasets/Sijiax/CIFAR-10-C/resolve/main/CIFAR-10-C.tar",
            "https://zenodo.org/records/2535967/files/CIFAR-10-C.tar",
        ],
        c_dir / "CIFAR-10-C.tar",
        timeout=900,
    )

    import io

    severity_records = {
        pred_name: {
            "eps_model": {s: {"nll": [], "acc": [], "ece": []} for s in range(1, 6)},
            "raw_model": {s: {"nll": [], "acc": [], "ece": []} for s in range(1, 6)},
        }
        for pred_name in predictors
    }

    with tarfile.open(tar_path, "r") as tar:
        lbl_member = tar.extractfile("CIFAR-10-C/labels.npy")
        all_labels = np.load(io.BytesIO(lbl_member.read())).astype(np.int32)

        for corr in CIFAR10C_CORRUPTIONS:
            m = tar.extractfile(f"CIFAR-10-C/{corr}.npy")
            corr_imgs = np.load(io.BytesIO(m.read()))  # (50000, 32, 32, 3), uint8
            for sev in range(1, 6):
                s_start = (sev - 1) * 10_000
                s_end = sev * 10_000
                x_raw = corr_imgs[s_start:s_end].astype(np.float32) / 255.0
                x_norm = jnp.asarray((x_raw - cifar10_mean) / cifar10_std, dtype=jnp.float32)
                y_sev = all_labels[s_start:s_end]

                for pred_name, models in predictors.items():
                    preds = predict_bank_probs(arch, models, x_norm, eps=eps, chunk_size=chunk_size)
                    for tag, p_key in [("eps_model", "p_bar_eps"), ("raw_model", "p_bar_raw")]:
                        met = compute_classification_metrics(preds[p_key], y_sev)
                        severity_records[pred_name][tag][sev]["nll"].append(met["mixture_nll"])
                        severity_records[pred_name][tag][sev]["acc"].append(met["accuracy"])
                        severity_records[pred_name][tag][sev]["ece"].append(met["ece"])

    all_summaries = {}
    for pred_name in predictors:
        summary = {"eps_model": {}, "raw_model": {}}
        for tag in ("eps_model", "raw_model"):
            for sev in range(1, 6):
                summary[tag][f"severity_{sev}"] = {
                    "mean_nll": float(np.mean(severity_records[pred_name][tag][sev]["nll"])),
                    "mean_accuracy": float(np.mean(severity_records[pred_name][tag][sev]["acc"])),
                    "mean_ece": float(np.mean(severity_records[pred_name][tag][sev]["ece"])),
                }
        all_summaries[pred_name] = summary
    return all_summaries


def evaluate_cifar10c_suite(
    arch: ArchitectureSpec,
    models: jnp.ndarray,
    cifar10_mean: np.ndarray,
    cifar10_std: np.ndarray,
    eps: float,
    data_dir: Path = DATA_ROOT,
    chunk_size: int = 1024,
) -> Dict[str, Any]:
    """Evaluate CIFAR-10-C across the 15 standard corruptions at severities 1..5 (§6.1)."""
    return evaluate_cifar10c_suite_multi(
        arch, {"single": models}, cifar10_mean, cifar10_std, eps, data_dir=data_dir, chunk_size=chunk_size
    )["single"]


def compute_final_certificate(
    arch: ArchitectureSpec,
    dataset: NNDataset,
    retained_checkpoints: jnp.ndarray,
    logz_T: jnp.ndarray,
    eps: float,
    aug_seed_root: int = 900_001,
) -> Dict[str, float]:
    """Compute self-consistency certificate at final frozen z_T on the full training set (§2.8, §6.3):
      - Plug-in gap hat_G = (1/n) sum_i [ hat_mu_i / z_{T,i} - 1 - log(hat_mu_i / z_{T,i}) ]
      - Split-half product gap hat_G_prod = (1/(2n)) sum_i (hat_mu_{A,i}/z_{T,i} - 1)(hat_mu_{B,i}/z_{T,i} - 1)
      - Time-block jackknife standard error across the 5 retained pass checkpoints
      - Panel A vs Panel B predictive disagreement on the probe
      - Sensitivity to discarding 2 additional passes (using last 3 passes instead of 5)
    """
    # retained_checkpoints has shape (R_passes, N, k), typically (5, N, k)
    r_passes, n_particles, _ = retained_checkpoints.shape
    n_train = dataset.n_train
    all_ids = jnp.arange(n_train, dtype=jnp.int32)
    z_T = np.exp(np.asarray(logz_T, dtype=np.float64))
    logz_T_np = np.asarray(logz_T, dtype=np.float64)

    # Evaluate features phi_{p, j, i} for each pass p in 1..R_passes
    phi_passes = np.empty((r_passes, n_particles, n_train), dtype=np.float64)
    for p in range(r_passes):
        aug_key = jax.random.PRNGKey(aug_seed_root + p) if dataset.is_cifar else None
        phi_p = evaluate_bank_features_chunked(
            arch, dataset, retained_checkpoints[p], all_ids, eps=eps, aug_key=aug_key
        )
        phi_passes[p] = np.asarray(phi_p, dtype=np.float64)

    def _gaps_from_subarray(phi_sub: np.ndarray) -> Tuple[float, float]:
        # phi_sub: (R_sub, N, n_train)
        mu_hat = np.mean(phi_sub, axis=(0, 1))
        ratio = mu_hat / z_T
        plugin = float(np.mean(ratio - 1.0 - np.log(ratio)))

        half_n = n_particles // 2
        mu_A = np.mean(phi_sub[:, :half_n, :], axis=(0, 1))
        mu_B = np.mean(phi_sub[:, half_n:, :], axis=(0, 1))
        prod = float(0.5 * np.mean(((mu_A / z_T) - 1.0) * ((mu_B / z_T) - 1.0)))
        return plugin, prod

    gap_plugin, gap_prod = _gaps_from_subarray(phi_passes)

    # Time-block jackknife SE over the R_passes blocks
    if r_passes > 1:
        jk_plugin = np.empty(r_passes, dtype=np.float64)
        jk_prod = np.empty(r_passes, dtype=np.float64)
        for p in range(r_passes):
            mask = np.arange(r_passes) != p
            jk_plugin[p], jk_prod[p] = _gaps_from_subarray(phi_passes[mask])
        factor = (r_passes - 1.0) / float(r_passes)
        plugin_se = float(math.sqrt(factor * np.sum((jk_plugin - np.mean(jk_plugin)) ** 2)))
        prod_se = float(math.sqrt(factor * np.sum((jk_prod - np.mean(jk_prod)) ** 2)))
    else:
        plugin_se, prod_se = 0.0, 0.0

    # Sensitivity to discarding more passes (keep last 3 passes if r_passes >= 5)
    keep_late = max(1, r_passes - 2)
    late_plugin, late_prod = _gaps_from_subarray(phi_passes[-keep_late:])

    # Panel A vs Panel B predictive disagreement (JSD) on the 1,000-example probe
    probe_x = dataset.train_images[dataset.probe_1000_ids]
    half_n = n_particles // 2
    panel_A_models = retained_checkpoints[:, :half_n, :].reshape(-1, retained_checkpoints.shape[-1])
    panel_B_models = retained_checkpoints[:, half_n:, :].reshape(-1, retained_checkpoints.shape[-1])
    p_A = predict_bank_probs(arch, panel_A_models, probe_x, eps=eps)["p_bar_eps"]
    p_B = predict_bank_probs(arch, panel_B_models, probe_x, eps=eps)["p_bar_eps"]
    p_M = 0.5 * (p_A + p_B)
    kl_A = np.sum(p_A * (np.log(np.clip(p_A, 1e-300, 1.0)) - np.log(np.clip(p_M, 1e-300, 1.0))), axis=-1)
    kl_B = np.sum(p_B * (np.log(np.clip(p_B, 1e-300, 1.0)) - np.log(np.clip(p_M, 1e-300, 1.0))), axis=-1)
    panel_probe_jsd = float(np.mean(0.5 * (kl_A + kl_B)))

    return {
        "plugin_gap": gap_plugin,
        "plugin_gap_se": plugin_se,
        "split_half_product_gap": gap_prod,
        "split_half_product_gap_se": prod_se,
        "late_window_plugin_gap": late_plugin,
        "late_window_product_gap": late_prod,
        "panel_probe_jsd": panel_probe_jsd,
        "logz_T_mean": float(np.mean(logz_T_np)),
    }


def estimate_noise_ratio_rho(
    arch: ArchitectureSpec,
    dataset: NNDataset,
    bank: jnp.ndarray,
    logz: jnp.ndarray,
    ref_state: Optional[ReferenceState],
    eta: float,
    gamma: float,
    precond_D: jnp.ndarray,
    b_theta: int,
    eps: float,
    rng_key: jax.Array,
    num_batches: int = 6,
    tau: float = 1.0,
) -> Dict[str, Any]:
    """Estimate SGHMC noise ratio rho_a = eta * n * D_aa * Var_C(hat_g_a) / (2 * gamma) at fixed weights and z (§4.5).
    Evaluates on particle 0 across num_batches fresh batches C and reports global quantiles and layerwise means.
    """
    grads = []
    theta_0 = bank[0]
    for b in range(num_batches):
        k_b = jax.random.fold_in(rng_key, b)
        k_ids, k_aug = jax.random.split(k_b)
        c_ids = jax.random.choice(k_ids, dataset.n_train, shape=(min(b_theta, dataset.n_train),), replace=False)
        if ref_state is not None:
            g_b = cv_gradient_single(
                arch, dataset, 0, theta_0, logz, ref_state, c_ids, k_aug, eps=eps, tau=tau
            )
        else:
            g_b = plain_gradient_single(
                arch, dataset, theta_0, logz, c_ids, k_aug, eps=eps, tau=tau
            )
        grads.append(np.asarray(g_b, dtype=np.float64))

    g_stack = np.stack(grads, axis=0)  # (num_batches, dim)
    var_g = np.var(g_stack, axis=0, ddof=1)
    d_np = np.asarray(precond_D, dtype=np.float64)
    rho_vec = (float(eta) * float(dataset.n_train) * d_np * var_g) / (2.0 * float(gamma))

    layer_rho = {}
    for s in arch.slices:
        layer_rho[s.name] = float(np.mean(rho_vec[s.start : s.end]))

    return {
        "rho_median": float(np.quantile(rho_vec, 0.5)),
        "rho_p90": float(np.quantile(rho_vec, 0.90)),
        "rho_p99": float(np.quantile(rho_vec, 0.99)),
        "rho_max_layer": float(max(layer_rho.values())),
        "layer_rho": layer_rho,
    }


def compute_probe_disagreement_and_movement(
    arch: ArchitectureSpec,
    dataset: NNDataset,
    bank: jnp.ndarray,
    prev_probe_probs: Optional[np.ndarray],
    eps: float,
) -> Tuple[Dict[str, float], np.ndarray]:
    """Compute pairwise JSD between members and predictive movement D_pred on the fixed 1,000-example probe (§6.4)."""
    probe_x = dataset.train_images[dataset.probe_1000_ids]
    pred_dict = predict_bank_probs(
        arch, bank, probe_x, eps=eps, return_member_probs=True
    )
    mem_probs = pred_dict["member_probs_eps"]  # (N, 1000, K)
    n_particles = mem_probs.shape[0]

    # Pairwise JSD
    jsd_vals = []
    for j in range(n_particles):
        for l in range(j + 1, n_particles):
            pj = np.clip(mem_probs[j], 1e-300, 1.0)
            pl = np.clip(mem_probs[l], 1e-300, 1.0)
            pm = 0.5 * (pj + pl)
            kl_j = np.sum(pj * (np.log(pj) - np.log(pm)), axis=-1)
            kl_l = np.sum(pl * (np.log(pl) - np.log(pm)), axis=-1)
            jsd_vals.append(float(np.mean(0.5 * (kl_j + kl_l))))
    pairwise_jsd = float(np.mean(jsd_vals)) if jsd_vals else 0.0

    # Predictive movement D_pred: mean KL(P_prev || P_curr) across particles and probe examples
    if prev_probe_probs is not None:
        p_prev = np.clip(prev_probe_probs, 1e-300, 1.0)
        p_curr = np.clip(mem_probs, 1e-300, 1.0)
        d_pred = float(np.mean(np.sum(p_prev * (np.log(p_prev) - np.log(p_curr)), axis=-1)))
    else:
        d_pred = 0.0

    return {"pairwise_jsd": pairwise_jsd, "d_pred": d_pred}, mem_probs


# ---------------------------------------------------------------------------
# Handoff §4, §5, §7, §8, §9: Streamed Raw Log-Score & Bounded Audit Metrics
# ---------------------------------------------------------------------------

def stream_evaluate_bank_raw_log_score(
    arch: ArchitectureSpec,
    models: jnp.ndarray,
    images: np.ndarray | jnp.ndarray,
    labels: np.ndarray | jnp.ndarray,
    chunk_size: int = 512,
    hard_mask: Optional[np.ndarray] = None,
    return_per_example: bool = False,
) -> Dict[str, Any]:
    """Streamed evaluation of raw log-score mixture NLL and accuracy (§5, §9):
      NLL = -mean_i log[ M^{-1} sum_j p_i(theta_j) ]
    using labelled log-softmax and log-sum-exp over members without clipping or flooring probabilities,
    and without collecting the whole split's member predictions in memory.
    """
    if models.ndim == 3:
        models = models.reshape(-1, models.shape[-1])
    m_nets = int(models.shape[0])
    n_ex = int(images.shape[0])
    log_m_nets = math.log(float(m_nets))

    cache_key = ("stream_raw_log_probs_map",)
    if cache_key not in arch._compiled_cache:
        @jax.jit
        def _log_probs_map(th_bank: jnp.ndarray, x_c: jnp.ndarray) -> jnp.ndarray:
            logits = jax.vmap(lambda th: arch.apply(th, x_c))(th_bank)  # (M, B, K)
            return jax.nn.log_softmax(logits.astype(jnp.float64), axis=-1)

        arch._compiled_cache[cache_key] = _log_probs_map
    _log_probs_map = arch._compiled_cache[cache_key]

    log_m_true_chunks: List[np.ndarray] = []
    log_m_all_chunks: List[np.ndarray] = [] if return_per_example else []
    pred_mix_correct_sum = 0
    mem_nll_sums = np.zeros((m_nets,), dtype=np.float64)
    mem_correct_sums = np.zeros((m_nets,), dtype=np.int64)

    for start in range(0, n_ex, chunk_size):
        end = min(start + chunk_size, n_ex)
        x_c = jnp.asarray(images[start:end], dtype=jnp.float32)
        y_c = np.asarray(labels[start:end], dtype=np.int64)
        bsz = end - start
        idx_b = np.arange(bsz)

        # (M, B, K) in float64
        log_p_all = np.asarray(_log_probs_map(models, x_c), dtype=np.float64)
        log_p_true = log_p_all[:, idx_b, y_c]  # (M, B)

        # Log-sum-exp across members for true label
        max_lp_true = np.max(log_p_true, axis=0, keepdims=True)
        log_m_true_c = (
            np.squeeze(max_lp_true, axis=0)
            + np.log(np.sum(np.exp(log_p_true - max_lp_true), axis=0))
            - log_m_nets
        )  # (B,)
        log_m_true_chunks.append(log_m_true_c)

        # Log-sum-exp across members for all K classes (for mixture argmax accuracy and TV)
        max_lp_all = np.max(log_p_all, axis=0, keepdims=True)
        log_m_all_c = (
            np.squeeze(max_lp_all, axis=0)
            + np.log(np.sum(np.exp(log_p_all - max_lp_all), axis=0))
            - log_m_nets
        )  # (B, K)
        pred_mix_c = np.argmax(log_m_all_c, axis=-1)
        pred_mix_correct_sum += int(np.sum(pred_mix_c == y_c))
        if return_per_example:
            log_m_all_chunks.append(log_m_all_c)

        # Individual member sums
        mem_nll_sums += np.sum(-log_p_true, axis=1)
        mem_preds = np.argmax(log_p_all, axis=-1)  # (M, B)
        mem_correct_sums += np.sum(mem_preds == y_c[None, :], axis=1)

    log_m_true_all = np.concatenate(log_m_true_chunks, axis=0)  # (n_ex,)
    mixture_nll = float(np.mean(-log_m_true_all))
    mixture_acc = float(pred_mix_correct_sum) / float(n_ex)
    member_nlls = (mem_nll_sums / float(n_ex)).tolist()
    member_accs = (mem_correct_sums.astype(np.float64) / float(n_ex)).tolist()

    out: Dict[str, Any] = {
        "mixture_nll": mixture_nll,
        "mixture_acc": mixture_acc,
        "mean_member_nll": float(np.mean(member_nlls)),
        "mean_member_acc": float(np.mean(member_accs)),
        "min_member_acc": float(np.min(member_accs)),
        "max_member_acc": float(np.max(member_accs)),
        "member_nlls": member_nlls,
        "member_accs": member_accs,
        "ensemble_nll_gain": float(np.mean(member_nlls) - mixture_nll),
        "ensemble_acc_gain": float(mixture_acc - np.mean(member_accs)),
    }
    if hard_mask is not None:
        hm = np.asarray(hard_mask, dtype=bool)
        if np.any(hm):
            out["hard_cohort_nll"] = float(np.mean(-log_m_true_all[hm]))
            out["ordinary_cohort_nll"] = float(np.mean(-log_m_true_all[~hm])) if np.any(~hm) else mixture_nll
    if return_per_example:
        out["per_example_log_m_true"] = log_m_true_all
        out["per_example_log_m_all"] = np.concatenate(log_m_all_chunks, axis=0)
    return out


def stream_evaluate_tracker_raw_log_score(
    tracker_arch: ArchitectureSpec,
    psi: jnp.ndarray,
    images: np.ndarray | jnp.ndarray,
    labels: np.ndarray | jnp.ndarray,
    chunk_size: int = 512,
    hard_mask: Optional[np.ndarray] = None,
    return_per_example: bool = False,
) -> Dict[str, Any]:
    """Streamed evaluation of the separate deterministic tracker network q_psi(. | x) without clipping (§5, §9)."""
    n_ex = int(images.shape[0])

    cache_key = ("stream_tracker_log_probs",)
    if cache_key not in tracker_arch._compiled_cache:
        @jax.jit
        def _trk_log_probs(p_vec: jnp.ndarray, x_c: jnp.ndarray) -> jnp.ndarray:
            logits = tracker_arch.apply(p_vec, x_c)
            return jax.nn.log_softmax(logits.astype(jnp.float64), axis=-1)

        tracker_arch._compiled_cache[cache_key] = _trk_log_probs
    _trk_log_probs = tracker_arch._compiled_cache[cache_key]

    log_q_true_chunks: List[np.ndarray] = []
    log_q_all_chunks: List[np.ndarray] = [] if return_per_example else []
    correct_sum = 0

    for start in range(0, n_ex, chunk_size):
        end = min(start + chunk_size, n_ex)
        x_c = jnp.asarray(images[start:end], dtype=jnp.float32)
        y_c = np.asarray(labels[start:end], dtype=np.int64)
        bsz = end - start

        log_q_all_c = np.asarray(_trk_log_probs(psi, x_c), dtype=np.float64)
        log_q_true_c = log_q_all_c[np.arange(bsz), y_c]
        log_q_true_chunks.append(log_q_true_c)
        correct_sum += int(np.sum(np.argmax(log_q_all_c, axis=-1) == y_c))
        if return_per_example:
            log_q_all_chunks.append(log_q_all_c)

    log_q_true_all = np.concatenate(log_q_true_chunks, axis=0)
    tracker_nll = float(np.mean(-log_q_true_all))
    tracker_acc = float(correct_sum) / float(n_ex)

    out: Dict[str, Any] = {
        "tracker_nll": tracker_nll,
        "tracker_acc": tracker_acc,
    }
    if hard_mask is not None:
        hm = np.asarray(hard_mask, dtype=bool)
        if np.any(hm):
            out["hard_cohort_tracker_nll"] = float(np.mean(-log_q_true_all[hm]))
            out["ordinary_cohort_tracker_nll"] = (
                float(np.mean(-log_q_true_all[~hm])) if np.any(~hm) else tracker_nll
            )
    if return_per_example:
        out["per_example_log_q_true"] = log_q_true_all
        out["per_example_log_q_all"] = np.concatenate(log_q_all_chunks, axis=0)
    return out


def compute_labelled_log_probs_bank_and_tracker(
    arch: ArchitectureSpec,
    tracker_arch: ArchitectureSpec,
    bank: jnp.ndarray,
    psi: jnp.ndarray,
    images: np.ndarray | jnp.ndarray,
    labels: np.ndarray | jnp.ndarray,
    chunk_size: int = 512,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Stream over images/labels and return (log_p_members, log_m, log_q) of shapes (N, M), (M,), (M,) in float64."""
    n_particles = int(bank.shape[0])
    n_ex = int(images.shape[0])
    log_n = math.log(float(n_particles))

    cache_key = ("labelled_lp_bank_and_trk",)
    if cache_key not in arch._compiled_cache:
        @jax.jit
        def _eval_chunk(th_bank: jnp.ndarray, p_vec: jnp.ndarray, x_c: jnp.ndarray, y_c: jnp.ndarray):
            bsz = x_c.shape[0]
            idx = jnp.arange(bsz)
            logits_b = jax.vmap(lambda th: arch.apply(th, x_c))(th_bank)  # (N, B, K)
            lp_b = jax.nn.log_softmax(logits_b.astype(jnp.float64), axis=-1)[:, idx, y_c]  # (N, B)
            logits_q = tracker_arch.apply(p_vec, x_c)
            lq = jax.nn.log_softmax(logits_q.astype(jnp.float64), axis=-1)[idx, y_c]  # (B,)
            return lp_b, lq

        arch._compiled_cache[cache_key] = _eval_chunk
    _eval_chunk = arch._compiled_cache[cache_key]

    lp_list = []
    lq_list = []
    for start in range(0, n_ex, chunk_size):
        end = min(start + chunk_size, n_ex)
        x_c = jnp.asarray(images[start:end], dtype=jnp.float32)
        y_c = jnp.asarray(labels[start:end], dtype=jnp.int32)
        lp_c, lq_c = _eval_chunk(bank, psi, x_c, y_c)
        lp_list.append(np.asarray(lp_c, dtype=np.float64))
        lq_list.append(np.asarray(lq_c, dtype=np.float64))

    log_p_members = np.concatenate(lp_list, axis=1)  # (N, M)
    log_q = np.concatenate(lq_list, axis=0)          # (M,)
    max_lp = np.max(log_p_members, axis=0, keepdims=True)
    log_m = np.squeeze(max_lp, axis=0) + np.log(np.sum(np.exp(log_p_members - max_lp), axis=0)) - log_n
    return log_p_members, log_m, log_q


def _logaddexp_np(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.logaddexp(a, b)


def _quantiles_dict(arr: np.ndarray) -> Dict[str, float]:
    if arr.size == 0:
        return {"mean": float("nan"), "p10": float("nan"), "p50": float("nan"), "p90": float("nan")}
    return {
        "mean": float(np.mean(arr)),
        "p10": float(np.quantile(arr, 0.10)),
        "p50": float(np.quantile(arr, 0.50)),
        "p90": float(np.quantile(arr, 0.90)),
    }


def evaluate_audit_subset_256(
    arch: ArchitectureSpec,
    tracker_arch: ArchitectureSpec,
    bank_endpoint: jnp.ndarray,
    psi_old: jnp.ndarray,
    psi_new: jnp.ndarray,
    x_256: np.ndarray,
    y_256: np.ndarray,
    log_z_audit_old: np.ndarray,
    prev_support_256: Optional[np.ndarray],
    prev_log_m_256: Optional[np.ndarray],
    alpha_t: float,
    hard_mask_256: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Bounded 256-example audit separating three effects plus specialization vs. tracker lag (§4, §7):
      1. Error in fitting one update: a = log T_t - log q_t, h = log q_{t+1} - log q_t,
         progress <h, a>/<a, a>, relative residual ||h - a||/||a||.
      2. Accumulated projection error: E_t = q_t - z^a_t, e_{t+1} = q_{t+1} - T_t, E_{t+1} = (1 - alpha_t) E_t + e_{t+1}.
      3. Timing and force error (before updating z^a): hat_m_t^+ / q_t = (hat_m_t^+ / z^a_t) * (z^a_t / q_t).
      4. Specialization vs. tracker lag: A = sum_j s_j (1 - p_j), force (m / q_t) * A, A / (1 - m) on m <= 0.5
         and hard cohort, gained/lost coverage (p_j > 0.5), and corresponding change in raw mixture NLL.
    """
    log_p_members, log_m, log_q_old = compute_labelled_log_probs_bank_and_tracker(
        arch, tracker_arch, bank_endpoint, psi_old, x_256, y_256, chunk_size=256
    )
    _, _, log_q_new = compute_labelled_log_probs_bank_and_tracker(
        arch, tracker_arch, bank_endpoint, psi_new, x_256, y_256, chunk_size=256
    )

    af = float(alpha_t)
    if af <= 0.0:
        log_T = log_q_old.copy()
        log_z_audit_new = log_z_audit_old.copy()
    elif af >= 1.0:
        log_T = log_m.copy()
        log_z_audit_new = log_m.copy()
    else:
        c1 = math.log1p(-af)
        c2 = math.log(af)
        log_T = _logaddexp_np(c1 + log_q_old, c2 + log_m)
        log_z_audit_new = _logaddexp_np(c1 + log_z_audit_old, c2 + log_m)

    # 1. Error in fitting one update
    a_vec = log_T - log_q_old
    h_vec = log_q_new - log_q_old
    diff_vec = h_vec - a_vec
    dot_ha = float(np.dot(h_vec, a_vec))
    dot_aa = float(np.dot(a_vec, a_vec))
    dot_hh = float(np.dot(h_vec, h_vec))
    dot_diff = float(np.dot(diff_vec, diff_vec))
    intended_rms = float(math.sqrt(dot_aa / float(a_vec.size)))
    abs_residual_rms = float(math.sqrt(dot_diff / float(a_vec.size)))
    is_informative = bool(intended_rms > 1e-6)
    if dot_aa > 1e-24:
        progress = dot_ha / dot_aa
        rel_residual_sq = dot_diff / dot_aa
        rel_residual = math.sqrt(max(rel_residual_sq, 0.0))
    else:
        progress = 0.0
        rel_residual_sq = 0.0
        rel_residual = 0.0

    # 2. Accumulated projection error in probability units
    q_old = np.exp(log_q_old)
    q_new = np.exp(log_q_new)
    T_prob = np.exp(log_T)
    z_old = np.exp(log_z_audit_old)
    z_new = np.exp(log_z_audit_new)
    E_t = q_old - z_old
    e_next = q_new - T_prob
    E_next = q_new - z_new
    recursion_discrepancy = float(np.max(np.abs(((1.0 - af) * E_t + e_next) - E_next)))

    # 3. Timing and force error BEFORE updating z^a_t -> z^a_{t+1}
    log_m_over_q = log_m - log_q_old
    log_m_over_za = log_m - log_z_audit_old
    log_za_over_q = log_z_audit_old - log_q_old
    ratio_za_over_q = np.exp(log_za_over_q)
    ratio_m_over_za = np.exp(log_m_over_za)
    ratio_m_over_q = np.exp(log_m_over_q)
    in_band_all = (ratio_za_over_q >= 0.8) & (ratio_za_over_q <= 1.25)

    # Low reference-probability decile under current z^a_t
    decile_cutoff = float(np.quantile(log_z_audit_old, 0.10))
    low_ref_decile_mask = log_z_audit_old <= decile_cutoff

    if hard_mask_256 is not None:
        hm = np.asarray(hard_mask_256, dtype=bool)
    else:
        hm = low_ref_decile_mask
    om = ~hm

    # 4. Specialization vs. tracker lag
    p_members = np.exp(log_p_members)  # (N, 256)
    m_prob = np.exp(log_m)             # (256,)
    # Responsibilities s_j = p_j / sum_k p_k = exp(log p_j - logsumexp_k log p_k)
    max_lp = np.max(log_p_members, axis=0, keepdims=True)
    lse_lp = np.squeeze(max_lp, axis=0) + np.log(np.sum(np.exp(log_p_members - max_lp), axis=0))
    s_members = np.exp(log_p_members - lse_lp[None, :])  # (N, 256)
    A_vec = np.sum(s_members * (1.0 - p_members), axis=0)  # (256,)
    upward_logit_force = ratio_m_over_q * A_vec

    denom_1m = np.maximum(1.0 - m_prob, 1e-12)
    sat_ratio = A_vec / denom_1m
    diff_mask = m_prob <= 0.5
    sat_difficult_mean = float(np.mean(sat_ratio[diff_mask])) if np.any(diff_mask) else float(np.mean(sat_ratio))
    sat_hard_mean = float(np.mean(sat_ratio[hm])) if np.any(hm) else sat_difficult_mean
    sat_ordinary_mean = float(np.mean(sat_ratio[om])) if np.any(om) else float(np.mean(sat_ratio))

    # Coverage (number of members with true-label probability > 0.5)
    curr_support = p_members > 0.5  # (N, 256)
    curr_cov_count = np.sum(curr_support, axis=0)  # (256,)
    curr_any_cov = curr_cov_count > 0

    if prev_support_256 is not None:
        prev_sup = np.asarray(prev_support_256, dtype=bool)
        prev_cov_count = np.sum(prev_sup, axis=0)
        prev_any_cov = prev_cov_count > 0
        member_gained_cov = int(np.sum(curr_support & (~prev_sup)))
        member_lost_cov = int(np.sum((~curr_support) & prev_sup))
        example_gained_cov = int(np.sum(curr_any_cov & (~prev_any_cov)))
        example_lost_cov = int(np.sum((~curr_any_cov) & prev_any_cov))
    else:
        member_gained_cov = 0
        member_lost_cov = 0
        example_gained_cov = 0
        example_lost_cov = 0

    curr_nll_vec = -log_m
    curr_nll_mean = float(np.mean(curr_nll_vec))
    curr_hard_nll = float(np.mean(curr_nll_vec[hm])) if np.any(hm) else curr_nll_mean
    curr_ord_nll = float(np.mean(curr_nll_vec[om])) if np.any(om) else curr_nll_mean
    delta_nll_mean = (
        float(np.mean(curr_nll_vec - (-np.asarray(prev_log_m_256, dtype=np.float64))))
        if prev_log_m_256 is not None
        else 0.0
    )

    # Instantaneous low-probability bins
    bins_info = {}
    for b_label, lo, hi in [("0.0_0.1", 0.0, 0.1), ("0.1_0.2", 0.1, 0.2), ("0.2_0.5", 0.2, 0.5), ("0.5_1.0", 0.5, 1.0)]:
        b_mask = (m_prob <= hi) if lo == 0.0 else ((m_prob > lo) & (m_prob <= hi))
        cnt = int(np.sum(b_mask))
        bins_info[b_label] = {
            "count": cnt,
            "mean_log_m_over_q": float(np.mean(log_m_over_q[b_mask])) if cnt > 0 else float("nan"),
            "mean_log_m_over_za": float(np.mean(log_m_over_za[b_mask])) if cnt > 0 else float("nan"),
            "mean_log_za_over_q": float(np.mean(log_za_over_q[b_mask])) if cnt > 0 else float("nan"),
            "mean_A_over_1m": float(np.mean(sat_ratio[b_mask])) if cnt > 0 else float("nan"),
            "mean_upward_force_m_over_q_times_A": float(np.mean(upward_logit_force[b_mask])) if cnt > 0 else float("nan"),
        }

    summary = {
        "is_informative": is_informative,
        "progress": progress,
        "rel_residual": rel_residual,
        "rel_residual_sq": rel_residual_sq,
        "intended_rms": intended_rms,
        "abs_residual_rms": abs_residual_rms,
        "dot_ha": dot_ha,
        "dot_aa": dot_aa,
        "dot_hh": dot_hh,
        "dot_diff": dot_diff,
        "E_next_rms": float(np.sqrt(np.mean(E_next * E_next))),
        "e_next_rms": float(np.sqrt(np.mean(e_next * e_next))),
        "recursion_discrepancy": recursion_discrepancy,
        "frac_za_over_q_in_band_all": float(np.mean(in_band_all)),
        "frac_za_over_q_in_band_low_decile": float(np.mean(in_band_all[low_ref_decile_mask])),
        "frac_za_over_q_in_band_hard": float(np.mean(in_band_all[hm])) if np.any(hm) else float(np.mean(in_band_all)),
        "frac_za_over_q_in_band_ordinary": float(np.mean(in_band_all[om])) if np.any(om) else float(np.mean(in_band_all)),
        "za_over_q_all": _quantiles_dict(ratio_za_over_q),
        "za_over_q_hard": _quantiles_dict(ratio_za_over_q[hm]),
        "za_over_q_ordinary": _quantiles_dict(ratio_za_over_q[om]),
        "log_za_over_q_all": _quantiles_dict(log_za_over_q),
        "log_za_over_q_hard": _quantiles_dict(log_za_over_q[hm]),
        "m_over_za_all": _quantiles_dict(ratio_m_over_za),
        "m_over_za_hard": _quantiles_dict(ratio_m_over_za[hm]),
        "log_m_over_za_all": _quantiles_dict(log_m_over_za),
        "log_m_over_za_hard": _quantiles_dict(log_m_over_za[hm]),
        "log_m_over_q_all": _quantiles_dict(log_m_over_q),
        "log_m_over_q_hard": _quantiles_dict(log_m_over_q[hm]),
        "upward_force_mean_all": float(np.mean(upward_logit_force)),
        "upward_force_mean_hard": float(np.mean(upward_logit_force[hm])) if np.any(hm) else float(np.mean(upward_logit_force)),
        "A_over_1m_difficult": sat_difficult_mean,
        "A_over_1m_hard": sat_hard_mean,
        "A_over_1m_ordinary": sat_ordinary_mean,
        "difficult_count": int(np.sum(diff_mask)),
        "covered_examples_count": int(np.sum(curr_any_cov)),
        "mean_covering_members": float(np.mean(curr_cov_count)),
        "member_gained_coverage": member_gained_cov,
        "member_lost_coverage": member_lost_cov,
        "example_gained_coverage": example_gained_cov,
        "example_lost_coverage": example_lost_cov,
        "audit_mixture_nll": curr_nll_mean,
        "audit_hard_nll": curr_hard_nll,
        "audit_ordinary_nll": curr_ord_nll,
        "audit_delta_nll": delta_nll_mean,
        "instantaneous_bins": bins_info,
    }

    return {
        "summary": summary,
        "log_z_audit_new": log_z_audit_new,
        "curr_support_256": curr_support,
        "curr_log_m_256": log_m,
    }


def evaluate_heldout_ratio_gate(
    log_z_ref: np.ndarray,
    log_q_pred: np.ndarray,
    band_lo: float = 0.8,
    band_hi: float = 1.25,
    required_frac: float = 0.90,
) -> Dict[str, Any]:
    """Evaluate Section 7 Projection and tail gate ratio criterion z^a / q in [0.8, 1.25]
    overall and in the lowest reference-probability decile.
    """
    lz = np.asarray(log_z_ref, dtype=np.float64)
    lq = np.asarray(log_q_pred, dtype=np.float64)
    ratios = np.exp(lz - lq)
    in_band = (ratios >= band_lo) & (ratios <= band_hi)
    frac_all = float(np.mean(in_band))

    decile_cut = float(np.quantile(lz, 0.10))
    low_decile_mask = lz <= decile_cut
    frac_low_decile = float(np.mean(in_band[low_decile_mask]))

    passed = (frac_all >= required_frac) and (frac_low_decile >= required_frac)
    return {
        "passed": bool(passed),
        "frac_in_band_all": frac_all,
        "frac_in_band_low_decile": frac_low_decile,
        "required_frac": float(required_frac),
        "ratio_quantiles_all": _quantiles_dict(ratios),
        "ratio_quantiles_low_decile": _quantiles_dict(ratios[low_decile_mask]),
    }


def evaluate_frozen_response_self_consistency(
    block_log_means: np.ndarray,
    log_q_frozen: np.ndarray,
    hard_mask: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Estimate E_{R_q}[p_i / q_i - 1] from fresh frozen-target blocks and report by probability cohort
    with block jackknife uncertainty (§9.4).
    block_log_means has shape (n_blocks, n_examples), log_q_frozen has shape (n_examples,).
    """
    blm = np.asarray(block_log_means, dtype=np.float64)
    lq = np.asarray(log_q_frozen, dtype=np.float64)
    n_blocks, n_ex = blm.shape

    # Per-block ratio p_{b, i} / q_i - 1
    block_residuals = np.exp(blm - lq[None, :]) - 1.0  # (n_blocks, n_ex)
    mean_res_per_ex = np.mean(block_residuals, axis=0)  # (n_ex,)
    q_prob = np.exp(lq)

    cohorts: Dict[str, np.ndarray] = {
        "overall": np.ones(n_ex, dtype=bool),
        "q_le_0.2": q_prob <= 0.2,
        "q_0.2_to_0.5": (q_prob > 0.2) & (q_prob <= 0.5),
        "q_gt_0.5": q_prob > 0.5,
        "lowest_q_decile": lq <= float(np.quantile(lq, 0.10)),
    }
    if hard_mask is not None:
        hm = np.asarray(hard_mask, dtype=bool)
        cohorts["hard_cohort"] = hm
        cohorts["ordinary_cohort"] = ~hm

    cohort_reports: Dict[str, Any] = {}
    for c_name, mask in cohorts.items():
        cnt = int(np.sum(mask))
        if cnt == 0:
            cohort_reports[c_name] = {
                "count": 0,
                "mean_residual": float("nan"),
                "mean_abs_residual": float("nan"),
                "block_se": float("nan"),
                "example_se": float("nan"),
            }
            continue
        block_means_c = np.mean(block_residuals[:, mask], axis=1)  # (n_blocks,)
        overall_c = float(np.mean(block_means_c))
        abs_c = float(np.mean(np.abs(mean_res_per_ex[mask])))
        if n_blocks > 1:
            block_se = float(np.std(block_means_c, ddof=1) / math.sqrt(float(n_blocks)))
        else:
            block_se = float("nan")
        ex_se = float(np.std(mean_res_per_ex[mask], ddof=1) / math.sqrt(float(cnt))) if cnt > 1 else 0.0
        cohort_reports[c_name] = {
            "count": cnt,
            "mean_residual": overall_c,
            "mean_abs_residual": abs_c,
            "block_se": block_se,
            "example_se": ex_se,
            "block_means": block_means_c.tolist(),
        }

    return {
        "n_blocks": n_blocks,
        "n_examples": n_ex,
        "resolved": bool(n_blocks >= 2),
        "cohorts": cohort_reports,
    }


def evaluate_cold_warm_validation_equivalence(
    cold_eval: Dict[str, Any],
    warm_eval: Dict[str, Any],
    nll_tol: float = 0.01,
    tv_upper_tol: float = 0.02,
) -> Dict[str, Any]:
    """Evaluate cold/warm validation equivalence (§9.4):
      - Paired 95% interval for signed NLL difference (cold - warm) inside [-0.01, 0.01] nat/example
      - 95% upper bound below 0.02 for mean predictive total variation (half the classwise L^1 distance).
    Reports sampling uncertainty across examples separately.
    """
    log_m_true_cold = np.asarray(cold_eval["per_example_log_m_true"], dtype=np.float64)
    log_m_true_warm = np.asarray(warm_eval["per_example_log_m_true"], dtype=np.float64)
    log_m_all_cold = np.asarray(cold_eval["per_example_log_m_all"], dtype=np.float64)
    log_m_all_warm = np.asarray(warm_eval["per_example_log_m_all"], dtype=np.float64)

    n_ex = int(log_m_true_cold.shape[0])
    nll_diff_vec = (-log_m_true_cold) - (-log_m_true_warm)  # signed NLL_cold - NLL_warm
    mean_nll_diff = float(np.mean(nll_diff_vec))
    se_nll_diff = float(np.std(nll_diff_vec, ddof=1) / math.sqrt(float(n_ex))) if n_ex > 1 else 0.0
    ci95_lo = mean_nll_diff - 1.96 * se_nll_diff
    ci95_hi = mean_nll_diff + 1.96 * se_nll_diff
    nll_equiv = (ci95_lo >= -nll_tol) and (ci95_hi <= nll_tol)

    p_all_cold = np.exp(log_m_all_cold)
    p_all_warm = np.exp(log_m_all_warm)
    tv_vec = 0.5 * np.sum(np.abs(p_all_cold - p_all_warm), axis=-1)  # (n_ex,)
    mean_tv = float(np.mean(tv_vec))
    se_tv = float(np.std(tv_vec, ddof=1) / math.sqrt(float(n_ex))) if n_ex > 1 else 0.0
    tv_upper_95_one_sided = mean_tv + 1.6448536 * se_tv
    tv_upper_95_two_sided = mean_tv + 1.96 * se_tv
    tv_equiv = tv_upper_95_two_sided < tv_upper_tol

    return {
        "n_examples": n_ex,
        "mean_signed_nll_diff": mean_nll_diff,
        "se_signed_nll_diff_examples": se_nll_diff,
        "ci95_signed_nll_diff": [ci95_lo, ci95_hi],
        "nll_within_tolerance": bool(nll_equiv),
        "mean_predictive_tv": mean_tv,
        "se_predictive_tv_examples": se_tv,
        "tv_upper_95_one_sided": tv_upper_95_one_sided,
        "tv_upper_95_two_sided": tv_upper_95_two_sided,
        "tv_within_tolerance": bool(tv_equiv),
        "equivalent_both": bool(nll_equiv and tv_equiv),
    }
