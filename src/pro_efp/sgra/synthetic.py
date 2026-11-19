"""Synthetic control dataset generators (S0, S1a, S1b) and exact oracle NLL calculators (§6).

All synthetic datasets preserve the exact cleaned Split-Interleaved (u, v) coordinates,
closure-phase triangles, unit-flux forward model, and B_std error budget (sigma_i, kappa_j).
"""

from __future__ import annotations

from dataclasses import replace
import math
from typing import Any, Dict, Sequence, Tuple

import pro_efp.config  # noqa: F401
import jax.numpy as jnp
import numpy as np
from scipy.special import i0e as scipy_i0e, logsumexp

from pro_efp.sgra.data import SgrADataset
from pro_efp.sgra.model import DIM_K, GRID_N, LOG_2PI, SgrAResolveModel


MIXTURE_WEIGHTS_DEFAULT: Tuple[float, float, float, float] = (0.4, 0.3, 0.2, 0.1)


def _wrap_angle(angle: np.ndarray) -> np.ndarray:
    return np.arctan2(np.sin(angle), np.cos(angle))


def _exact_oracle_nll(
    model: SgrAResolveModel,
    dataset: SgrADataset,
    thetas_k: np.ndarray,
    weights: np.ndarray,
    split: str = "test",
) -> Dict[str, float]:
    """Compute exact oracle NLL (nats/datum) for a K-component mixture sum_k pi_k p(y | theta_k).

    Uses the exact Gaussian amplitude and von Mises closure-phase observation densities under
    the model's B_std error budget.
    """
    th = np.asarray(thetas_k, dtype=np.float64)
    if th.ndim == 1:
        th = th[None, :]
    w = np.asarray(weights, dtype=np.float64)
    w = w / np.sum(w)
    log_w = np.log(w)

    mod_amp_j, mod_cp_j = model.observables_batch(jnp.asarray(th, dtype=jnp.float64), split=split)
    mod_amp = np.asarray(mod_amp_j, dtype=np.float64)  # (K, n_amp)
    mod_cp = np.asarray(mod_cp_j, dtype=np.float64)    # (K, n_cp)

    if split == "test":
        obs_amp = np.asarray(dataset.test_amp_obs, dtype=np.float64)
        sig_amp = np.asarray(dataset.test_amp_sigma, dtype=np.float64)
        obs_cp = np.asarray(dataset.test_cp_psi, dtype=np.float64)
        kap_cp = np.asarray(dataset.test_cp_kappa, dtype=np.float64)
    else:
        obs_amp = np.asarray(dataset.train_amp_obs, dtype=np.float64)
        sig_amp = np.asarray(dataset.train_amp_sigma, dtype=np.float64)
        obs_cp = np.asarray(dataset.train_cp_psi, dtype=np.float64)
        kap_cp = np.asarray(dataset.train_cp_kappa, dtype=np.float64)

    var_amp = np.square(sig_amp)[None, :]
    ell_amp = -0.5 * np.log(2.0 * math.pi * var_amp) - 0.5 * np.square(obs_amp[None, :] - mod_amp) / var_amp
    ell_cp = (
        kap_cp[None, :] * (np.cos(obs_cp[None, :] - mod_cp) - 1.0)
        - LOG_2PI
        - np.log(scipy_i0e(kap_cp))[None, :]
    )

    log_p_amp = logsumexp(log_w[:, None] + ell_amp, axis=0)
    log_p_cp = logsumexp(log_w[:, None] + ell_cp, axis=0)

    nll_amp = float(-np.mean(log_p_amp))
    nll_cp = float(-np.mean(log_p_cp))
    nll_comb = float(-np.mean(np.concatenate([log_p_amp, log_p_cp], axis=0)))
    return {
        f"oracle_{split}_nll": nll_comb,
        f"oracle_{split}_nll_amp": nll_amp,
        f"oracle_{split}_nll_cp": nll_cp,
    }


def construct_four_mixture_skies(
    base_model: SgrAResolveModel,
    min_sep_med: float = 3.0,
    target_sep_med: float = 4.5,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Construct K = 4 distinct, prior-supported unit-flux skies around ~50 uas rings
    with distinct radii, ellipticities, and azimuthal knots (0, 90, 180, 270 deg),
    guaranteed to satisfy sep_med >= min_sep_med in visibility amplitude space (§6.2).
    """
    w_1d = np.asarray(base_model.W_1d, dtype=np.float64)
    t_spec = np.asarray(base_model.T_spec, dtype=np.float64)
    ag, bg = np.meshgrid(base_model.alpha_uas, base_model.beta_uas, indexing="ij")
    r_grid = np.hypot(ag, bg)
    phi_grid = np.arctan2(bg, ag)

    idx = np.arange(GRID_N, dtype=np.float64)
    mt = np.minimum(idx, float(GRID_N) - idx)
    mx, my = np.meshgrid(mt, mt, indexing="ij")
    kr = np.hypot(mx, my)
    # Keep strictly low-frequency modes (kr in (0, 5.5]) so prior norm ||xi_k||_2 stays modest
    low_mask = ((kr > 0.0) & (kr <= 5.5)).astype(np.float64)

    # 4 distinct morphological components around a ~50 uas ring:
    # (ring_radius_uas, ring_width_uas, knot_angle_rad, knot_strength, ellipticity_amp, ellip_angle_rad)
    specs = [
        (24.0, 6.5, 0.0, 1.35, 0.08, 0.0),               # Component 1 (pi=0.4): ~48 uas ring, East peak
        (28.5, 7.0, 0.5 * math.pi, 1.40, 0.14, 0.4),     # Component 2 (pi=0.3): ~57 uas ring, North peak
        (19.0, 6.0, math.pi, 1.45, 0.12, 1.1),           # Component 3 (pi=0.2): ~38 uas compact ring, West peak
        (32.5, 8.0, 1.5 * math.pi, 1.35, 0.18, 2.2),     # Component 4 (pi=0.1): ~65 uas extended ring, South peak
    ]

    def _build_with_contrast(contrast: float) -> Tuple[np.ndarray, float, float]:
        thetas = np.zeros((4, DIM_K), dtype=np.float64)
        for k_idx, (r0, sig_r, ang0, k_amp, ell_e, ell_ang) in enumerate(specs):
            r_eff = r_grid * (1.0 + ell_e * np.cos(2.0 * (phi_grid - ell_ang)))
            ring_field = contrast * np.exp(-0.5 * np.square((r_eff - r0) / sig_r))
            # Localized smooth azimuthal peak along the ring
            x0 = r0 * math.cos(ang0)
            y0 = r0 * math.sin(ang0)
            knot_field = (contrast * 0.55 * k_amp) * np.exp(
                -0.5 * (np.square(ag - x0) + np.square(bg - y0)) / (11.0 ** 2)
            )
            field_raw = ring_field + knot_field
            field_centered = field_raw - np.mean(field_raw)
            xi_2d = low_mask * ((w_1d @ field_centered @ w_1d) / np.maximum(t_spec, 1e-12))
            thetas[k_idx] = xi_2d.reshape(DIM_K)

        mod_tr, _ = base_model.observables_batch(jnp.asarray(thetas, dtype=jnp.float64), split="train")
        mod_te, _ = base_model.observables_batch(jnp.asarray(thetas, dtype=jnp.float64), split="test")
        a_tr = np.asarray(mod_tr, dtype=np.float64)  # (4, n_amp_train)
        a_te = np.asarray(mod_te, dtype=np.float64)  # (4, n_amp_test)
        sig_tr = np.asarray(base_model.dataset.train_amp_sigma, dtype=np.float64)
        sig_te = np.asarray(base_model.dataset.test_amp_sigma, dtype=np.float64)

        sep_tr = float(np.median((np.max(a_tr, axis=0) - np.min(a_tr, axis=0)) / sig_tr))
        sep_te = float(np.median((np.max(a_te, axis=0) - np.min(a_te, axis=0)) / sig_te))
        return thetas, sep_tr, sep_te

    # Pick contrast cleanly so sep_med >= max(min_sep_med, target_sep_med) while keeping norms modest
    chosen_thetas, chosen_sep_tr, chosen_sep_te, chosen_c = None, 0.0, 0.0, 2.0
    for c_try in np.linspace(1.6, 5.5, 40):
        th_c, s_tr, s_te = _build_with_contrast(float(c_try))
        chosen_thetas, chosen_sep_tr, chosen_sep_te, chosen_c = th_c, s_tr, s_te, float(c_try)
        if s_tr >= target_sep_med and s_te >= min_sep_med:
            break

    assert chosen_thetas is not None
    if chosen_sep_tr < min_sep_med:
        raise RuntimeError(
            f"Failed to achieve sep_med >= {min_sep_med}; got sep_tr={chosen_sep_tr:.3f}"
        )

    norms = [float(np.linalg.norm(chosen_thetas[k])) for k in range(4)]
    meta = {
        "contrast": chosen_c,
        "sep_med_train": chosen_sep_tr,
        "sep_med_test": chosen_sep_te,
        "theta_l2_norms": norms,
        "weights": list(MIXTURE_WEIGHTS_DEFAULT),
    }
    return chosen_thetas, meta


def build_synthetic_s0(
    base_dataset: SgrADataset,
    base_model: SgrAResolveModel,
    theta_star: np.ndarray,
    seed: int = 4200,
) -> Tuple[SgrADataset, Dict[str, Any]]:
    """Construct S0 (well-specified static sky) dataset and exact oracle NLLs (§6.1)."""
    rng = np.random.default_rng(int(seed))
    th = np.asarray(theta_star, dtype=np.float64).reshape(1, DIM_K)

    tr_amp_true, tr_cp_true = base_model.observables_batch(jnp.asarray(th), split="train")
    te_amp_true, te_cp_true = base_model.observables_batch(jnp.asarray(th), split="test")
    tr_a = np.asarray(tr_amp_true[0], dtype=np.float64)
    tr_c = np.asarray(tr_cp_true[0], dtype=np.float64)
    te_a = np.asarray(te_amp_true[0], dtype=np.float64)
    te_c = np.asarray(te_cp_true[0], dtype=np.float64)

    sim_tr_amp = tr_a + rng.normal(0.0, base_dataset.train_amp_sigma)
    sim_te_amp = te_a + rng.normal(0.0, base_dataset.test_amp_sigma)
    sim_tr_cp = _wrap_angle(rng.vonmises(tr_c, base_dataset.train_cp_kappa))
    sim_te_cp = _wrap_angle(rng.vonmises(te_c, base_dataset.test_cp_kappa))

    synth_ds = replace(
        base_dataset,
        error_budget="S0_B_std",
        train_amp_obs=sim_tr_amp,
        test_amp_obs=sim_te_amp,
        train_cp_psi=sim_tr_cp,
        test_cp_psi=sim_te_cp,
    )
    synth_model = SgrAResolveModel(synth_ds, lam=0.25 * float(synth_ds.n_train), unit_flux=True)
    oracle_te = _exact_oracle_nll(synth_model, synth_ds, th, np.array([1.0]), split="test")
    oracle_tr = _exact_oracle_nll(synth_model, synth_ds, th, np.array([1.0]), split="train")
    meta = {
        "control_id": "S0",
        "seed": int(seed),
        "theta_star_norm": float(np.linalg.norm(theta_star)),
        **oracle_te,
        **oracle_tr,
    }
    return synth_ds, meta


def build_synthetic_s1a(
    base_dataset: SgrADataset,
    base_model: SgrAResolveModel,
    thetas_4: np.ndarray,
    weights: Sequence[float] = MIXTURE_WEIGHTS_DEFAULT,
    seed: int = 4201,
) -> Tuple[SgrADataset, Dict[str, Any]]:
    """Construct S1a (i.i.d. per-visibility 4-component convex mixture) and oracle NLLs (§6.2)."""
    rng = np.random.default_rng(int(seed))
    w = np.asarray(weights, dtype=np.float64)
    w = w / np.sum(w)
    th4 = np.asarray(thetas_4, dtype=np.float64)
    assert th4.shape == (4, DIM_K)

    tr_amp_k, tr_cp_k = base_model.observables_batch(jnp.asarray(th4), split="train")
    te_amp_k, te_cp_k = base_model.observables_batch(jnp.asarray(th4), split="test")
    tr_a_k = np.asarray(tr_amp_k, dtype=np.float64)
    tr_c_k = np.asarray(tr_cp_k, dtype=np.float64)
    te_a_k = np.asarray(te_amp_k, dtype=np.float64)
    te_c_k = np.asarray(te_cp_k, dtype=np.float64)

    n_tr_a, n_tr_c = tr_a_k.shape[1], tr_c_k.shape[1]
    n_te_a, n_te_c = te_a_k.shape[1], te_c_k.shape[1]

    k_tr_a = rng.choice(4, size=n_tr_a, p=w)
    k_tr_c = rng.choice(4, size=n_tr_c, p=w)
    k_te_a = rng.choice(4, size=n_te_a, p=w)
    k_te_c = rng.choice(4, size=n_te_c, p=w)

    sim_tr_amp = tr_a_k[k_tr_a, np.arange(n_tr_a)] + rng.normal(0.0, base_dataset.train_amp_sigma)
    sim_te_amp = te_a_k[k_te_a, np.arange(n_te_a)] + rng.normal(0.0, base_dataset.test_amp_sigma)
    sim_tr_cp = _wrap_angle(
        rng.vonmises(tr_c_k[k_tr_c, np.arange(n_tr_c)], base_dataset.train_cp_kappa)
    )
    sim_te_cp = _wrap_angle(
        rng.vonmises(te_c_k[k_te_c, np.arange(n_te_c)], base_dataset.test_cp_kappa)
    )

    synth_ds = replace(
        base_dataset,
        error_budget="S1a_B_std",
        train_amp_obs=sim_tr_amp,
        test_amp_obs=sim_te_amp,
        train_cp_psi=sim_tr_cp,
        test_cp_psi=sim_te_cp,
    )
    synth_model = SgrAResolveModel(synth_ds, lam=0.25 * float(synth_ds.n_train), unit_flux=True)
    oracle_te = _exact_oracle_nll(synth_model, synth_ds, th4, w, split="test")
    oracle_tr = _exact_oracle_nll(synth_model, synth_ds, th4, w, split="train")
    meta = {
        "control_id": "S1a",
        "seed": int(seed),
        "weights": w.tolist(),
        "train_amp_state_counts": [int(np.sum(k_tr_a == k)) for k in range(4)],
        "test_amp_state_counts": [int(np.sum(k_te_a == k)) for k in range(4)],
        **oracle_te,
        **oracle_tr,
    }
    return synth_ds, meta


def build_synthetic_s1b(
    base_dataset: SgrADataset,
    base_model: SgrAResolveModel,
    thetas_4: np.ndarray,
    weights: Sequence[float] = MIXTURE_WEIGHTS_DEFAULT,
    seed: int = 4202,
) -> Tuple[SgrADataset, Dict[str, Any]]:
    """Construct S1b (scan-coherent 4-component mixture) and marginal mixture oracle NLLs (§6.3)."""
    rng = np.random.default_rng(int(seed))
    w = np.asarray(weights, dtype=np.float64)
    w = w / np.sum(w)
    th4 = np.asarray(thetas_4, dtype=np.float64)
    assert th4.shape == (4, DIM_K)

    # Draw one latent sky state k_s per scan s in 0..n_scans-1
    k_by_scan = rng.choice(4, size=base_dataset.n_scans, p=w)

    tr_amp_k, tr_cp_k = base_model.observables_batch(jnp.asarray(th4), split="train")
    te_amp_k, te_cp_k = base_model.observables_batch(jnp.asarray(th4), split="test")
    tr_a_k = np.asarray(tr_amp_k, dtype=np.float64)
    tr_c_k = np.asarray(tr_cp_k, dtype=np.float64)
    te_a_k = np.asarray(te_amp_k, dtype=np.float64)
    te_c_k = np.asarray(te_cp_k, dtype=np.float64)

    k_tr_a = k_by_scan[base_dataset.train_amp_scan]
    k_tr_c = k_by_scan[base_dataset.train_cp_scan]
    k_te_a = k_by_scan[base_dataset.test_amp_scan]
    k_te_c = k_by_scan[base_dataset.test_cp_scan]

    n_tr_a, n_tr_c = tr_a_k.shape[1], tr_c_k.shape[1]
    n_te_a, n_te_c = te_a_k.shape[1], te_c_k.shape[1]

    sim_tr_amp = tr_a_k[k_tr_a, np.arange(n_tr_a)] + rng.normal(0.0, base_dataset.train_amp_sigma)
    sim_te_amp = te_a_k[k_te_a, np.arange(n_te_a)] + rng.normal(0.0, base_dataset.test_amp_sigma)
    sim_tr_cp = _wrap_angle(
        rng.vonmises(tr_c_k[k_tr_c, np.arange(n_tr_c)], base_dataset.train_cp_kappa)
    )
    sim_te_cp = _wrap_angle(
        rng.vonmises(te_c_k[k_te_c, np.arange(n_te_c)], base_dataset.test_cp_kappa)
    )

    synth_ds = replace(
        base_dataset,
        error_budget="S1b_B_std",
        train_amp_obs=sim_tr_amp,
        test_amp_obs=sim_te_amp,
        train_cp_psi=sim_tr_cp,
        test_cp_psi=sim_te_cp,
    )
    synth_model = SgrAResolveModel(synth_ds, lam=0.25 * float(synth_ds.n_train), unit_flux=True)
    # Per-datum marginal mixture oracle (exact same formula as S1a)
    oracle_te = _exact_oracle_nll(synth_model, synth_ds, th4, w, split="test")
    oracle_tr = _exact_oracle_nll(synth_model, synth_ds, th4, w, split="train")
    test_scans = sorted(set(base_dataset.test_amp_scan.tolist()) | set(base_dataset.test_cp_scan.tolist()))
    train_scans = sorted(set(base_dataset.train_amp_scan.tolist()) | set(base_dataset.train_cp_scan.tolist()))
    meta = {
        "control_id": "S1b",
        "seed": int(seed),
        "weights": w.tolist(),
        "k_by_scan": k_by_scan.tolist(),
        "train_scan_state_counts": [int(np.sum(k_by_scan[train_scans] == k)) for k in range(4)],
        "test_scan_state_counts": [int(np.sum(k_by_scan[test_scans] == k)) for k in range(4)],
        **oracle_te,
        **oracle_tr,
    }
    return synth_ds, meta
