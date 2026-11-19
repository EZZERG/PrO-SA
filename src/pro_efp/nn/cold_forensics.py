"""Stage D0 Forensic Post-Mortem Diagnostics for Cold-Start PrO-EFP (`ResNet-20-FRN-2x`).

Implements Section 2 of `markdowns/cifar_100_1_1m_cold_start_pro_efp_agent_spec.md`:
  1. Frozen Penultimate (`128`-d post-GAP) Feature Linear Probe:
     - Individual particle `128`-d probes (mean & SD across the 8 particles)
     - Concatenated `1,024`-d ensemble feature probe across all 8 particles
     - Strictly tuned on `cal_1024` via L2-regularized multinomial logistic regression
       and evaluated once on `test_10000`
  2. Test-Time Specialist Routing Audit (`test_10000`):
     - Unweighted mixture `p_bar(x) = (1/8) sum_j p_j(x)`
     - Entropy-gated mixture `w_j(x) propto exp(-beta_gate * H(p_j(x)))` with
       `beta_gate in {0.5, 1, 2, 4, 8}` tuned strictly on `cal_1024`
     - Max-confidence specialist `p_{j*(x)}(x)`
     - Oracle union top-1 coverage `Cov_{union@8}`
  3. Released-Particle Wrong-Class Confidence & Effective Sample Size `N_eff`:
     - `Conf_{wrong|rel} = E[ max_{c != y_i} p_j(c | x_i) | p_j(y_i | x_i) < 0.05 ]`
     - `N_eff = exp(-sum_{j=1}^8 r_{ij} log r_{ij})` with `r_{ij} = p_j(y_i|x_i) / sum_l p_l(y_i|x_i)`
"""

from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import pro_efp.config  # noqa: F401
import jax
from jax.custom_batching import custom_vmap
import jax.numpy as jnp
import numpy as np
from scipy.optimize import minimize

from pro_efp.nn.architectures import ArchitectureSpec, build_resnet20_frn_2x
from pro_efp.nn.data import HostCIFAR100Splits, load_host_cifar100_splits
from pro_efp.nn.followup_v7 import _save_json_atomic
from pro_efp.nn.metrics import compute_classification_metrics
from pro_efp.nn.resnet_cifar100_screen import (
    PROJECT_ROOT,
    SCREEN_CHECKPOINTS_DIR,
    ScreenTrainerState,
)
from pro_efp.nn.resnet_cifar100_stage2 import STAGE2_CHECKPOINTS_DIR


D0_DEFAULT_ARMS: Tuple[str, ...] = (
    "EFP_Log_Cold",
    "Method_C_Joint_Log_PrO_Cold",
    "DE_Base_Log",
    "DE_Base_RMS_Log",
)
BETA_GATE_CANDIDATES: Tuple[float, ...] = (0.5, 1.0, 2.0, 4.0, 8.0)
L2_REG_CANDIDATES: Tuple[float, ...] = (1e-1, 3e-2, 1e-2, 3e-3, 1e-3, 3e-4, 1e-4)


def resolve_stage2_or_screen_ep300_checkpoint(
    arm_name: str,
    stage2_ckpt_dir: Path = STAGE2_CHECKPOINTS_DIR,
    screen_ckpt_dir: Path = SCREEN_CHECKPOINTS_DIR,
) -> Path:
    """Locate saved `ep300.npz` checkpoint for `arm_name` in `cifar100_stage2` or `cifar100_screen`."""
    cand_s2 = stage2_ckpt_dir / arm_name / "ep300.npz"
    if cand_s2.exists():
        return cand_s2
    cand_s1 = screen_ckpt_dir / arm_name / "ep300.npz"
    if cand_s1.exists():
        return cand_s1
    raise FileNotFoundError(
        f"Could not find ep300.npz for arm {arm_name!r} in {stage2_ckpt_dir} or {screen_ckpt_dir}"
    )


def build_resnet20_frn_2x_feature_and_logit_fn(arch: ArchitectureSpec):
    """Build a Tensor-Core-accelerated (`bfloat16` conv, `float32` post-GAP) extractor returning
    `(features_128, logits_K)` for a bank `(N, k)` of `ResNet-20-FRN-2x` models.
    """
    cache_key = ("cold_forensics_feat_logits", arch.name, arch.num_classes)
    if cache_key in arch._compiled_cache:
        return arch._compiled_cache[cache_key]

    split_pts = [s.end for s in arch.slices[:-1]]
    shapes = [s.shape for s in arch.slices]
    names = [s.name for s in arch.slices]
    idx_map = {n: i for i, n in enumerate(names)}
    widths = [32, 64, 128]

    def _raw_conv_bf16(x_in: jnp.ndarray, w_in: jnp.ndarray, stride: int, padding) -> jnp.ndarray:
        dn = jax.lax.conv_dimension_numbers(x_in.shape, w_in.shape, ("NHWC", "HWIO", "NHWC"))
        return jax.lax.conv_general_dilated(
            x_in,
            w_in,
            window_strides=(stride, stride),
            padding=padding,
            dimension_numbers=dn,
            precision=jax.lax.Precision.DEFAULT,
        )

    def _frn_silu_mixed(x_in: jnp.ndarray, g_fp32: jnp.ndarray, b_fp32: jnp.ndarray, eps: float = 1e-6) -> jnp.ndarray:
        xf = x_in.astype(jnp.float32)
        nu2 = jnp.mean(xf * xf, axis=(1, 2), keepdims=True)
        x_hat = (xf * jax.lax.rsqrt(nu2 + jnp.float32(eps))).astype(x_in.dtype)
        y = (
            x_hat * (jnp.asarray(1.0, dtype=x_in.dtype) + g_fp32.astype(x_in.dtype)[None, None, None, :])
            + b_fp32.astype(x_in.dtype)[None, None, None, :]
        )
        return jax.nn.silu(y)

    def _unpack_pytree(theta: jnp.ndarray):
        parts = jnp.split(theta, split_pts, axis=-1)
        return tuple(p.reshape(p.shape[:-1] + sh) for p, sh in zip(parts, shapes))

    def _single_feat_and_logits(params: Tuple[jnp.ndarray, ...], x: jnp.ndarray) -> Tuple[jnp.ndarray, jnp.ndarray]:
        master_dtype = params[0].dtype
        act_dtype = jnp.bfloat16 if master_dtype == jnp.float32 else master_dtype

        def P(n: str, dt=act_dtype) -> jnp.ndarray:
            t = params[idx_map[n]]
            return t if dt is None else t.astype(dt)

        xb = x.astype(act_dtype)
        h = _raw_conv_bf16(xb, P("stem.conv.w"), 1, ((1, 1), (1, 1))) + P("stem.conv.b")[None, None, None, :]
        h = _frn_silu_mixed(h, P("stem.frn.g", None), P("stem.frn.b", None))

        in_ch = 32
        for stage_idx, out_ch in enumerate(widths):
            for block_idx in range(3):
                bname = f"s{stage_idx}.b{block_idx}"
                stride = 2 if (stage_idx > 0 and block_idx == 0) else 1
                residual = h
                if stride != 1 or in_ch != out_ch:
                    residual = (
                        _raw_conv_bf16(residual, P(f"{bname}.proj.w"), stride, "VALID")
                        + P(f"{bname}.proj.b")[None, None, None, :]
                    )
                y = (
                    _raw_conv_bf16(h, P(f"{bname}.conv1.w"), stride, ((1, 1), (1, 1)))
                    + P(f"{bname}.conv1.b")[None, None, None, :]
                )
                y = _frn_silu_mixed(y, P(f"{bname}.frn1.g", None), P(f"{bname}.frn1.b", None))
                y = (
                    _raw_conv_bf16(y, P(f"{bname}.conv2.w"), 1, ((1, 1), (1, 1)))
                    + P(f"{bname}.conv2.b")[None, None, None, :]
                )
                h = _frn_silu_mixed(y + residual, P(f"{bname}.frn2.g", None), P(f"{bname}.frn2.b", None))
                in_ch = out_ch

        feat_128 = jnp.mean(h.astype(master_dtype), axis=(1, 2))
        logits = (
            jnp.dot(feat_128, P("head.fc.w", None), precision=jax.lax.Precision.HIGHEST)
            + P("head.fc.b", None)[None, :]
        )
        return feat_128, logits

    @custom_vmap
    def _feat_logits_pytree(params: Tuple[jnp.ndarray, ...], x: jnp.ndarray):
        return _single_feat_and_logits(params, x)

    @_feat_logits_pytree.def_vmap
    def _feat_logits_vmap(axis_size, in_batched, params, x):
        pb_flags, xb = in_batched
        f_outs, l_outs = [], []
        for j in range(axis_size):
            pj = tuple(t[j] if b else t for t, b in zip(params, pb_flags))
            xj = x[j] if xb else x
            fj, lj = _single_feat_and_logits(pj, xj)
            f_outs.append(fj)
            l_outs.append(lj)
        return (jnp.stack(f_outs, axis=0), jnp.stack(l_outs, axis=0)), (True, True)

    @jax.jit
    def _extract_bank_chunk(bank: jnp.ndarray, x_chunk: jnp.ndarray) -> Tuple[jnp.ndarray, jnp.ndarray]:
        pt_bank = _unpack_pytree(bank)
        return jax.vmap(lambda pt: _feat_logits_pytree(pt, x_chunk))(pt_bank)

    arch._compiled_cache[cache_key] = _extract_bank_chunk
    return _extract_bank_chunk


def extract_bank_features_and_probs(
    arch: ArchitectureSpec,
    bank: np.ndarray,
    images: np.ndarray,
    chunk_size: int = 500,
    verify_logits: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """Extract post-GAP features `(N, M, 128)` in `float32` and member probabilities `(N, M, K)` in `float64`."""
    extract_fn = build_resnet20_frn_2x_feature_and_logit_fn(arch)
    bank_jnp = jnp.asarray(bank, dtype=jnp.float32)
    m_tot = int(images.shape[0])
    feat_chunks = []
    prob_chunks = []

    for start in range(0, m_tot, chunk_size):
        end = min(start + chunk_size, m_tot)
        x_c = jnp.asarray(images[start:end], dtype=jnp.float32)
        f_c, l_c = extract_fn(bank_jnp, x_c)
        if verify_logits and start == 0:
            ref_vmap = jax.jit(
                lambda tb, xc: jax.vmap(arch._forward_pytree, in_axes=(0, None))(arch._unpack_pytree(tb), xc)  # type: ignore[attr-defined]
            )(bank_jnp, x_c)
            max_diff = float(jnp.max(jnp.abs(l_c - ref_vmap)))
            if max_diff > 1e-5:
                raise AssertionError(f"Feature extractor logits mismatch vs vmap _forward_pytree: max_diff={max_diff}")
        feat_chunks.append(np.asarray(f_c, dtype=np.float32))
        l_f64 = np.asarray(l_c, dtype=np.float64)
        l_shift = l_f64 - np.max(l_f64, axis=-1, keepdims=True)
        p_c = np.exp(l_shift)
        p_c /= np.sum(p_c, axis=-1, keepdims=True)
        prob_chunks.append(p_c)

    feats = np.concatenate(feat_chunks, axis=1)  # (N, M, 128)
    probs = np.concatenate(prob_chunks, axis=1)  # (N, M, K)
    return feats, probs


def fit_tuned_l2_multinomial_probe_gpu(
    train_feat: np.ndarray,
    train_y: np.ndarray,
    cal_feat: np.ndarray,
    cal_y: np.ndarray,
    test_feat: np.ndarray,
    test_y: np.ndarray,
    num_classes: int = 100,
    l2_grid: Sequence[float] = L2_REG_CANDIDATES,
    maxiter: int = 180,
) -> Dict[str, Any]:
    """Fit an exact convex L2-regularized multinomial logistic probe on GPU via L-BFGS-B,
    standardizing features on `train_feat`, tuning L2 weight strictly on `cal_1024`,
    and evaluating once on `test_10000`.
    """
    # Standardize features strictly using clean training split mean/std
    mean_f = np.mean(train_feat, axis=0, keepdims=True, dtype=np.float64).astype(np.float32)
    std_f = np.maximum(
        np.std(train_feat, axis=0, keepdims=True, dtype=np.float64), 1e-6
    ).astype(np.float32)

    x_tr = jnp.asarray((train_feat - mean_f) / std_f, dtype=jnp.float32)
    y_tr = jnp.asarray(train_y, dtype=jnp.int32)
    x_cal = jnp.asarray((cal_feat - mean_f) / std_f, dtype=jnp.float32)
    y_cal = np.asarray(cal_y, dtype=np.int64)
    x_te = jnp.asarray((test_feat - mean_f) / std_f, dtype=jnp.float32)
    y_te = np.asarray(test_y, dtype=np.int64)

    n_tr, d_feat = int(x_tr.shape[0]), int(x_tr.shape[1])
    k_cls = int(num_classes)
    w_size = d_feat * k_cls
    tot_params = w_size + k_cls

    @jax.jit
    def _loss_and_grad(wb_flat: jnp.ndarray, lam_reg: jnp.ndarray) -> Tuple[jnp.ndarray, jnp.ndarray]:
        def _obj(wb: jnp.ndarray) -> jnp.ndarray:
            w = wb[:w_size].reshape(d_feat, k_cls)
            b = wb[w_size:]
            logits = jnp.dot(x_tr, w.astype(jnp.float32), precision=jax.lax.Precision.HIGHEST).astype(jnp.float64) + b[None, :]
            lps = jax.nn.log_softmax(logits, axis=-1)
            nll = -jnp.mean(lps[jnp.arange(n_tr), y_tr])
            reg = 0.5 * lam_reg * jnp.sum(w * w)
            return nll + reg

        return jax.value_and_grad(_obj)(wb_flat)

    @jax.jit
    def _predict_probs(wb_flat: jnp.ndarray, x_eval: jnp.ndarray) -> jnp.ndarray:
        w = wb_flat[:w_size].reshape(d_feat, k_cls)
        b = wb_flat[w_size:]
        logits = jnp.dot(x_eval, w.astype(jnp.float32), precision=jax.lax.Precision.HIGHEST).astype(jnp.float64) + b[None, :]
        return jax.nn.softmax(logits, axis=-1)

    wb_curr = np.zeros((tot_params,), dtype=np.float64)
    best_cal_nll = float("inf")
    best_wb: Optional[np.ndarray] = None
    best_lam = float(l2_grid[0])
    cal_sweep = []

    # Descending L2 continuation warm-start for rapid global convergence
    for lam in sorted(l2_grid, reverse=True):
        lam_j = jnp.float64(lam)

        def _scipy_fg(wb_np: np.ndarray):
            val, grad = _loss_and_grad(jnp.asarray(wb_np, dtype=jnp.float64), lam_j)
            return float(val), np.asarray(grad, dtype=np.float64)

        res = minimize(
            _scipy_fg,
            wb_curr,
            method="L-BFGS-B",
            jac=True,
            options={"maxiter": int(maxiter), "ftol": 1e-9, "gtol": 1e-6},
        )
        wb_curr = np.asarray(res.x, dtype=np.float64)
        p_cal = np.asarray(_predict_probs(jnp.asarray(wb_curr), x_cal), dtype=np.float64)
        p_cal_true = np.clip(p_cal[np.arange(y_cal.shape[0]), y_cal], 1e-300, 1.0)
        cal_nll = float(np.mean(-np.log(p_cal_true)))
        cal_acc = float(np.mean(np.argmax(p_cal, axis=-1) == y_cal))
        cal_sweep.append({
            "l2_reg": float(lam),
            "cal_1024_nll": cal_nll,
            "cal_1024_acc": cal_acc,
            "nit": int(res.nit),
        })
        if cal_nll < best_cal_nll:
            best_cal_nll = cal_nll
            best_wb = wb_curr.copy()
            best_lam = float(lam)

    assert best_wb is not None
    p_test = np.asarray(_predict_probs(jnp.asarray(best_wb), x_te), dtype=np.float64)
    test_cls = compute_classification_metrics(p_test, y_te, num_bins=15)
    return {
        "feature_dim": int(d_feat),
        "selected_l2_reg": best_lam,
        "cal_1024_nll": float(best_cal_nll),
        "test_10000_acc": float(test_cls["accuracy"]),
        "test_10000_nll": float(test_cls["mixture_nll"]),
        "test_10000_brier": float(test_cls["brier"]),
        "test_10000_ece": float(test_cls["ece"]),
        "cal_sweep": cal_sweep,
    }


def _member_entropies(p_members: np.ndarray) -> np.ndarray:
    """Compute per-particle predictive entropies H(p_j(x)) of shape `(N, M)` in `float64`."""
    p = np.asarray(p_members, dtype=np.float64)
    return np.sum(np.where(p > 0.0, -p * np.log(np.maximum(p, 1e-300)), 0.0), axis=-1)


def _entropy_gated_mixture(p_members: np.ndarray, ent_members: np.ndarray, beta_gate: float) -> np.ndarray:
    """Compute `sum_j w_j(x) p_j(x)` with `w_j(x) propto exp(-beta_gate * H(p_j(x)))`."""
    logits_w = -float(beta_gate) * ent_members  # (N, M)
    logits_w = logits_w - np.max(logits_w, axis=0, keepdims=True)
    w = np.exp(logits_w)
    w /= np.sum(w, axis=0, keepdims=True)
    p_ent = np.sum(w[:, :, None] * p_members, axis=0)
    p_ent /= np.sum(p_ent, axis=-1, keepdims=True)
    return p_ent


def evaluate_specialist_routing_audit(
    cal_p_members: np.ndarray,
    cal_y: np.ndarray,
    test_p_members: np.ndarray,
    test_y: np.ndarray,
    beta_candidates: Sequence[float] = BETA_GATE_CANDIDATES,
) -> Dict[str, Any]:
    """Compare the 4 parameter-free prediction aggregators (§2 item 2):
      1. Unweighted mixture `p_bar(x)`
      2. Entropy-gated mixture `p_bar_ent(x)` (`beta_gate` tuned strictly on `cal_1024`)
      3. Max-confidence specialist `p_{j*(x)}(x)`
      4. Oracle union top-1 coverage `Cov_{union@8}`
    """
    n_p, n_te, _ = test_p_members.shape
    y_cal = np.asarray(cal_y, dtype=np.int64)
    y_te = np.asarray(test_y, dtype=np.int64)

    # 1. Unweighted mixture
    p_unw_te = np.mean(test_p_members, axis=0)
    p_unw_te /= np.sum(p_unw_te, axis=-1, keepdims=True)
    m_unw = compute_classification_metrics(p_unw_te, y_te, num_bins=15)

    # Mean member accuracy
    mem_preds_te = np.argmax(test_p_members, axis=-1)  # (N, M)
    mem_corr_te = (mem_preds_te == y_te[None, :])
    mean_mem_acc = float(np.mean(mem_corr_te))
    cov_union_8 = float(np.mean(np.any(mem_corr_te, axis=0)))

    # 2. Entropy-gated mixture (tune beta_gate strictly on cal_1024 NLL; also record cal_1024 Acc winner)
    ent_cal = _member_entropies(cal_p_members)
    ent_te = _member_entropies(test_p_members)
    gate_cal_records = []
    best_beta_nll = float(beta_candidates[0])
    best_cal_nll = float("inf")
    best_beta_acc = float(beta_candidates[0])
    best_cal_acc = -1.0

    for beta in beta_candidates:
        p_g_cal = _entropy_gated_mixture(cal_p_members, ent_cal, float(beta))
        mc = compute_classification_metrics(p_g_cal, y_cal, num_bins=15)
        gate_cal_records.append({
            "beta_gate": float(beta),
            "cal_1024_nll": float(mc["mixture_nll"]),
            "cal_1024_acc": float(mc["accuracy"]),
            "cal_1024_brier": float(mc["brier"]),
        })
        if float(mc["mixture_nll"]) < best_cal_nll:
            best_cal_nll = float(mc["mixture_nll"])
            best_beta_nll = float(beta)
        if float(mc["accuracy"]) > best_cal_acc:
            best_cal_acc = float(mc["accuracy"])
            best_beta_acc = float(beta)

    p_ent_te = _entropy_gated_mixture(test_p_members, ent_te, best_beta_nll)
    m_ent = compute_classification_metrics(p_ent_te, y_te, num_bins=15)

    p_ent_acc_te = _entropy_gated_mixture(test_p_members, ent_te, best_beta_acc)
    m_ent_acc = compute_classification_metrics(p_ent_acc_te, y_te, num_bins=15)

    # 3. Max-confidence specialist
    max_conf_per_j = np.max(test_p_members, axis=-1)  # (N, M)
    j_star = np.argmax(max_conf_per_j, axis=0)        # (M,)
    p_maxconf_te = test_p_members[j_star, np.arange(n_te), :]
    m_maxconf = compute_classification_metrics(p_maxconf_te, y_te, num_bins=15)

    return {
        "n_particles": int(n_p),
        "mean_member_acc": mean_mem_acc,
        "unweighted_mixture": {
            "accuracy": float(m_unw["accuracy"]),
            "mixture_nll": float(m_unw["mixture_nll"]),
            "brier": float(m_unw["brier"]),
            "ece": float(m_unw["ece"]),
        },
        "entropy_gated_mixture": {
            "selected_beta_gate_by_cal_nll": best_beta_nll,
            "accuracy": float(m_ent["accuracy"]),
            "mixture_nll": float(m_ent["mixture_nll"]),
            "brier": float(m_ent["brier"]),
            "ece": float(m_ent["ece"]),
            "selected_beta_gate_by_cal_acc": best_beta_acc,
            "accuracy_if_tuned_by_cal_acc": float(m_ent_acc["accuracy"]),
            "nll_if_tuned_by_cal_acc": float(m_ent_acc["mixture_nll"]),
            "cal_1024_sweep": gate_cal_records,
        },
        "max_confidence_specialist": {
            "accuracy": float(m_maxconf["accuracy"]),
            "mixture_nll": float(m_maxconf["mixture_nll"]),
            "brier": float(m_maxconf["brier"]),
            "ece": float(m_maxconf["ece"]),
        },
        "oracle_cov_union_8": cov_union_8,
    }


def compute_released_wrong_conf_and_neff(
    p_members: np.ndarray,
    labels: np.ndarray,
    release_thresh: float = 0.05,
) -> Dict[str, float]:
    """Compute released-particle wrong-class confidence and effective sample size `N_eff` (§2 item 3):
      - `Conf_{wrong|rel} = E_{(x_i, y_i)}[ max_{c != y_i} p_j(c | x_i) | p_j(y_i | x_i) < 0.05 ]`
      - `N_eff = E_i[ exp(-sum_{j=1}^N r_{ij} log r_{ij}) ]` where `r_{ij} = p_j(y_i|x_i) / sum_l p_l(y_i|x_i)`.
    """
    p_mem = np.asarray(p_members, dtype=np.float64)  # (N, M, K)
    y = np.asarray(labels, dtype=np.int64)           # (M,)
    n_p, m_ex, k_cls = p_mem.shape

    idx_m = np.arange(m_ex)
    p_true = p_mem[:, idx_m, y]  # (N, M)
    rel_mask = p_true < float(release_thresh)

    # Mask out true class y_i to compute max_{c != y_i} p_j(c | x_i)
    p_wrong = p_mem.copy()
    p_wrong[:, idx_m, y] = -1.0
    max_wrong = np.max(p_wrong, axis=-1)  # (N, M)

    n_rel = int(np.sum(rel_mask))
    rel_frac = float(n_rel) / float(n_p * m_ex)
    if n_rel > 0:
        conf_wrong_given_rel = float(np.mean(max_wrong[rel_mask]))
    else:
        conf_wrong_given_rel = 0.0
    conf_wrong_uncond = float(np.mean(max_wrong))

    # Effective responsibility sample size N_eff
    sum_p_true = np.sum(p_true, axis=0, keepdims=True)  # (1, M)
    r_ij = np.where(
        sum_p_true > 1e-300,
        p_true / np.maximum(sum_p_true, 1e-300),
        1.0 / float(n_p),
    )
    ent_r = np.sum(np.where(r_ij > 0.0, -r_ij * np.log(np.maximum(r_ij, 1e-300)), 0.0), axis=0)
    n_eff_per_ex = np.exp(ent_r)

    return {
        "conf_wrong_given_rel": conf_wrong_given_rel,
        "release_fraction": rel_frac,
        "conf_wrong_unconditional": conf_wrong_uncond,
        "n_eff_mean": float(np.mean(n_eff_per_ex)),
        "n_eff_median": float(np.median(n_eff_per_ex)),
        "n_eff_p10": float(np.quantile(n_eff_per_ex, 0.10)),
    }


def run_stage_d0_forensics(
    output_json_path: Optional[Path] = None,
    arm_names: Sequence[str] = D0_DEFAULT_ARMS,
    arch: Optional[ArchitectureSpec] = None,
    splits: Optional[HostCIFAR100Splits] = None,
) -> Dict[str, Any]:
    """Execute complete Stage D0 forensic post-mortem on saved Stage 2 `ep300` checkpoints."""
    if output_json_path is not None and output_json_path.exists():
        return json.loads(output_json_path.read_text(encoding="utf-8"))

    t0 = time.perf_counter()
    if splits is None:
        splits = load_host_cifar100_splits(split_seed=1729)
    if arch is None:
        arch = build_resnet20_frn_2x(num_classes=100)

    train_x = np.asarray(splits.train_source.images, dtype=np.float32)
    train_y = np.asarray(splits.train_source.labels, dtype=np.int32)
    cal_x = np.asarray(splits.cal_1024_x, dtype=np.float32)
    cal_y = np.asarray(splits.cal_1024_y, dtype=np.int32)
    test_x, test_y = splits.get_test_split(unseal_override=True)

    arm_reports: Dict[str, Any] = {}
    for arm_name in arm_names:
        t_arm = time.perf_counter()
        ckpt_path = resolve_stage2_or_screen_ep300_checkpoint(arm_name)
        st300 = ScreenTrainerState.load(ckpt_path)
        live_bank = np.asarray(st300.bank, dtype=np.float32)
        n_p = int(live_bank.shape[0])

        print(f"  [Stage D0] Extracting post-GAP features & Live_{n_p} probs for `{arm_name}`...", flush=True)
        tr_feats, tr_probs = extract_bank_features_and_probs(
            arch, live_bank, train_x, chunk_size=500, verify_logits=True
        )
        cal_feats, cal_probs = extract_bank_features_and_probs(arch, live_bank, cal_x, chunk_size=512)
        te_feats, te_probs = extract_bank_features_and_probs(arch, live_bank, test_x, chunk_size=500)

        # Also record Stage 2 SWA_8 test accuracy purely as historical reference vs Live_8
        _, swa_te_probs = extract_bank_features_and_probs(arch, st300.tail_swa_bank, test_x, chunk_size=500)
        p_swa_mix = np.mean(swa_te_probs, axis=0)
        swa8_ref_acc = float(np.mean(np.argmax(p_swa_mix, axis=-1) == test_y))

        # 1a. Individual 128-d linear probes
        indiv_probes: List[Dict[str, Any]] = []
        for j in range(n_p):
            pr_j = fit_tuned_l2_multinomial_probe_gpu(
                tr_feats[j], train_y, cal_feats[j], cal_y, te_feats[j], test_y, num_classes=100
            )
            indiv_probes.append(pr_j)

        indiv_accs = [p["test_10000_acc"] for p in indiv_probes]
        indiv_nlls = [p["test_10000_nll"] for p in indiv_probes]

        # 1b. Concatenated 1,024-d linear probe across all 8 particles
        tr_concat = np.transpose(tr_feats, (1, 0, 2)).reshape(train_x.shape[0], n_p * 128)
        cal_concat = np.transpose(cal_feats, (1, 0, 2)).reshape(cal_x.shape[0], n_p * 128)
        te_concat = np.transpose(te_feats, (1, 0, 2)).reshape(test_x.shape[0], n_p * 128)
        concat_probe = fit_tuned_l2_multinomial_probe_gpu(
            tr_concat, train_y, cal_concat, cal_y, te_concat, test_y, num_classes=100
        )

        # 2. Specialist routing audit
        routing = evaluate_specialist_routing_audit(cal_probs, cal_y, te_probs, test_y)

        # 3. Released-particle wrong-class confidence & N_eff
        rel_test = compute_released_wrong_conf_and_neff(te_probs, test_y, release_thresh=0.05)
        rel_train = compute_released_wrong_conf_and_neff(tr_probs, train_y, release_thresh=0.05)

        dt_arm = time.perf_counter() - t_arm
        arm_reports[arm_name] = {
            "arm_name": arm_name,
            "checkpoint_path": str(ckpt_path.relative_to(PROJECT_ROOT)),
            "n_particles": n_p,
            "live_8_test_acc": routing["unweighted_mixture"]["accuracy"],
            "live_8_test_nll": routing["unweighted_mixture"]["mixture_nll"],
            "swa_8_historical_test_acc": swa8_ref_acc,
            "linear_probe": {
                "mean_128d_test_acc": float(np.mean(indiv_accs)),
                "std_128d_test_acc": float(np.std(indiv_accs)),
                "mean_128d_test_nll": float(np.mean(indiv_nlls)),
                "concat_1024d_test_acc": float(concat_probe["test_10000_acc"]),
                "concat_1024d_test_nll": float(concat_probe["test_10000_nll"]),
                "concat_1024d_selected_l2": float(concat_probe["selected_l2_reg"]),
                "per_particle_128d_test_accs": [float(a) for a in indiv_accs],
            },
            "specialist_routing_test_10000": routing,
            "released_confidence_and_neff": {
                "test_10000": rel_test,
                "train_45000": rel_train,
            },
            "wall_sec": float(dt_arm),
        }
        print(
            f"    [{arm_name}] Live8={100*routing['unweighted_mixture']['accuracy']:.2f}% | "
            f"Probe128={100*np.mean(indiv_accs):.2f}% | Probe1024={100*concat_probe['test_10000_acc']:.2f}% | "
            f"EntGate={100*routing['entropy_gated_mixture']['accuracy']:.2f}% | "
            f"MaxConf={100*routing['max_confidence_specialist']['accuracy']:.2f}% | "
            f"Union@8={100*routing['oracle_cov_union_8']:.2f}% | "
            f"ConfWrong|Rel={rel_test['conf_wrong_given_rel']:.4f} | N_eff={rel_test['n_eff_mean']:.2f} ({dt_arm:.1f}s)",
            flush=True,
        )

    # Mechanistic diagnostic interpretation (§2 item 1)
    efp_p1024 = arm_reports["EFP_Log_Cold"]["linear_probe"]["concat_1024d_test_acc"]
    de_p1024 = arm_reports["DE_Base_Log"]["linear_probe"]["concat_1024d_test_acc"]
    if efp_p1024 >= 0.70:
        verdict = "head_or_aggregation_corruption_predominates"
    elif efp_p1024 < 0.62:
        verdict = "genuine_conv_representation_starvation"
    else:
        verdict = "compound_partial_representation_degradation_plus_routing_dilution"

    out = {
        "stage": "D0_forensic_post_mortem",
        "seed": 11,
        "split_seed": 1729,
        "diagnostic_verdict": verdict,
        "efp_concat_1024d_probe_acc": float(efp_p1024),
        "de_base_concat_1024d_probe_acc": float(de_p1024),
        "arms": arm_reports,
        "wall_sec": float(time.perf_counter() - t0),
    }
    if output_json_path is not None:
        _save_json_atomic(out, output_json_path)
    return out
