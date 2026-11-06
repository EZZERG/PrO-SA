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
