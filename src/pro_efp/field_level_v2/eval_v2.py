"""Evaluation metrics, paired voxelwise bootstrap, boundary checks, and streaming v2 evaluator (§7, §8).

Implements:
  - Exact S = 512 equal-weight Gaussian-mixture evaluation (`NLL_test`, `NLL_val`, per-voxel
    `nll_test_vox`, exact Grimit CRPS, PIT histogram + KS, 68%/95% HDR coverage & width,
    5-quintile true-density stratification, Fourier T(k) & R(k) vs delta_true and delta_L_true,
    global parameter mean/SD/median/68%/95% intervals, boundary proximity flag, and D_fp(s_bar)).
  - Lightweight constant-memory streaming NLL evaluator for the S = 4,096 draw-count check.
  - Exact paired difference (PrO - Bayes) with 2,000-resample paired bootstrap SE over test voxels
    (both aggregate and per true-density quintile).
  - Global-parameter draw CSV + NPZ export (§10).
"""

from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import jax
import jax.numpy as jnp
import numpy as np
from numpyro.diagnostics import effective_sample_size, split_gelman_rubin
from scipy.stats import kstest

from pro_efp.field_level.metrics import (
    compute_crps_gpu,
    compute_hdr_gpu,
    compute_nll_and_jensen_gpu,
    compute_pit_gpu,
    compute_shell_cross_power_f64,
)
from pro_efp.field_level.model import (
    GLOBAL_PARAM_NAMES,
    GLOBAL_PARAM_NAMES_B2,
    LOG_2PI,
    ell_fixed_sigma_f64,
    ell_variable_sigma_f64,
)
from pro_efp.field_level.physics import OMEGA_M_HIGH, OMEGA_M_LOW
from pro_efp.field_level_v2.model_v2 import (
    SIGMA_EPS_HIGH_V2,
    SIGMA_EPS_LOW_V2,
    V2Dataset,
    V2ModelBundle,
    V2ParamState,
    u_glob_batch_to_physical_np_v2,
    u_to_sigma_eps_v2,
)


def compute_paired_bootstrap_diff(
    nll_pro_vox: np.ndarray,
    nll_bayes_vox: np.ndarray,
    n_resamples: int = 2000,
    seed: int = 42,
) -> Dict[str, float]:
    """Compute mean paired voxelwise difference (PrO - Bayes) and paired bootstrap SE (§7.2).

    Negative values indicate PrO achieves lower (better) NLL than Bayes.
    """
    d = np.asarray(nll_pro_vox, dtype=np.float64) - np.asarray(nll_bayes_vox, dtype=np.float64)
    n = int(d.size)
    if n == 0:
        return {"mean_diff": float("nan"), "boot_se": float("nan"), "n_voxels": 0}
    mean_diff = float(np.mean(d))
    rng = np.random.default_rng(int(seed))
    # Chunked vectorized bootstrap so peak RAM stays tiny even at n = 26,214
    chunk = 200
    boot_means = np.empty(int(n_resamples), dtype=np.float64)
    for b0 in range(0, int(n_resamples), chunk):
        b1 = min(b0 + chunk, int(n_resamples))
        idx = rng.integers(0, n, size=(b1 - b0, n))
        boot_means[b0:b1] = np.mean(d[idx], axis=1)
    boot_se = float(np.std(boot_means, ddof=1))
    return {
        "mean_diff": mean_diff,
        "boot_se": boot_se,
        "ci95_lo": float(np.percentile(boot_means, 2.5)),
        "ci95_hi": float(np.percentile(boot_means, 97.5)),
        "z_score": float(mean_diff / boot_se) if boot_se > 0.0 else float("nan"),
        "n_voxels": n,
    }


def compute_quintile_paired_diffs(
    nll_pro_vox: np.ndarray,
    nll_bayes_vox: np.ndarray,
    delta_true_test: np.ndarray,
    n_resamples: int = 2000,
    seed: int = 142,
) -> List[Dict[str, Any]]:
    """Compute paired (PrO - Bayes) NLL difference and bootstrap SE within each true-density quintile."""
    dt = np.asarray(delta_true_test, dtype=np.float64)
    edges = np.quantile(dt, [0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    out: List[Dict[str, Any]] = []
    for q in range(5):
        if q < 4:
            m = (dt >= edges[q]) & (dt < edges[q + 1])
        else:
            m = (dt >= edges[q]) & (dt <= edges[q + 1])
        res = compute_paired_bootstrap_diff(
            nll_pro_vox[m], nll_bayes_vox[m], n_resamples=n_resamples, seed=seed + q * 17
        )
        out.append(
            {
                "quintile": q + 1,
                "delta_lo": float(edges[q]),
                "delta_hi": float(edges[q + 1]),
                **res,
            }
        )
    return out


def compute_global_rhat_ess_v2(
    phys_chains: np.ndarray,
    pair: int = 1,
) -> Dict[str, Any]:
    """Compute per-parameter split-Rhat and bulk ESS on (n_chains, n_draws, d_glob) physical draws."""
    arr = np.asarray(phys_chains, dtype=np.float64)
    names = GLOBAL_PARAM_NAMES_B2 if pair == 2 else GLOBAL_PARAM_NAMES
    n_chains, n_draws, d_g = arr.shape
    per_param: Dict[str, Dict[str, float]] = {}
    rhats = []
    esses = []
    for j in range(min(d_g, len(names))):
        ch = arr[:, :, j]
        if n_chains >= 2 and n_draws >= 4:
            if float(np.std(ch)) < 1e-14:
                rh = 1.0
                es = float(n_chains * n_draws)
            else:
                rh = float(split_gelman_rubin(ch))
                es = float(effective_sample_size(ch))
                if not math.isfinite(rh):
                    rh = float("nan")
                if not math.isfinite(es):
                    es = 0.0
        else:
            rh = float("nan")
            es = float("nan")
        per_param[names[j]] = {"rhat": rh, "ess": es}
        if math.isfinite(rh):
            rhats.append(rh)
        if math.isfinite(es):
            esses.append(es)
    return {
        "n_chains": int(n_chains),
        "n_draws_per_chain": int(n_draws),
        "per_param": per_param,
        "max_rhat": float(max(rhats)) if rhats else float("nan"),
        "min_ess": float(min(esses)) if esses else float("nan"),
    }


def summarize_globals_and_boundaries_v2(
    phys_draws: np.ndarray,
    pair: int = 1,
) -> Tuple[Dict[str, Dict[str, float]], bool, List[str]]:
    """Compute Section 7.6 global posterior summaries and Section 8 boundary proximity flags.

    Boundary proximity check (§8): flags whether any global parameter's 95% interval touches
    within 1% of a finite prior bound:
      - Omega_m in [0.05, 1.0] (1% margin = 0.0095)
      - sigma8 > 0 (1% lower margin = 0.01)
      - sigma_eps in [0.8, 10.0] (Pair 2 only; 1% margin = 0.092)
    """
    arr = np.asarray(phys_draws, dtype=np.float64)
    names = GLOBAL_PARAM_NAMES_B2 if pair == 2 else GLOBAL_PARAM_NAMES
    summaries: Dict[str, Dict[str, float]] = {}
    flagged: List[str] = []

    for j, name in enumerate(names):
        vals = arr[:, j]
        q025, q16, q50, q84, q975 = np.percentile(vals, [2.5, 16.0, 50.0, 84.0, 97.5])
        summaries[name] = {
            "mean": float(np.mean(vals)),
            "sd": float(np.std(vals, ddof=1)) if vals.size > 1 else 0.0,
            "median": float(q50),
            "q16": float(q16),
            "q84": float(q84),
            "q025": float(q025),
            "q975": float(q975),
        }
        if name == "Omega_m":
            margin = 0.01 * (OMEGA_M_HIGH - OMEGA_M_LOW)
            if q025 <= OMEGA_M_LOW + margin or q975 >= OMEGA_M_HIGH - margin:
                flagged.append("Omega_m")
        elif name == "sigma8":
            if q025 <= 0.01:
                flagged.append("sigma8")
        elif name == "sigma_eps":
            margin = 0.01 * (SIGMA_EPS_HIGH_V2 - SIGMA_EPS_LOW_V2)
            if q025 <= SIGMA_EPS_LOW_V2 + margin or q975 >= SIGMA_EPS_HIGH_V2 - margin:
                flagged.append("sigma_eps")

    return summaries, (len(flagged) > 0), flagged


def save_global_draws_csv_and_npz(
    phys_draws: np.ndarray,
    pair: int,
    out_stem: Path,
) -> None:
    """Save (S, n_globals) physical global draws as both CSV (with header) and NPZ (§10)."""
    out_stem.parent.mkdir(parents=True, exist_ok=True)
    names = list(GLOBAL_PARAM_NAMES_B2 if pair == 2 else GLOBAL_PARAM_NAMES)
    arr = np.asarray(phys_draws, dtype=np.float64)

    csv_path = out_stem.with_suffix(".csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(names)
        for row in arr:
            w.writerow([f"{float(v):.10g}" for v in row])

    npz_path = out_stem.with_suffix(".npz")
    np.savez(npz_path, draws=arr, columns=np.asarray(names))


class V2StreamingEvaluator:
    """Batched GPU streaming evaluator for S = 512 draws under Prototype Spec v2 (§7, §8)."""

    def __init__(
        self,
        bundle: V2ModelBundle,
        dataset: V2Dataset,
        nll_only: bool = False,
    ) -> None:
        self.bundle = bundle
        self.dataset = dataset
        self.pair = int(bundle.pair)
        self.M = bundle.M
        self.nll_only = bool(nll_only)
        self.grid = bundle.grid

        self._mask_test_flat = np.flatnonzero(dataset.mask_test.reshape(-1))
        self._mask_val_flat = np.flatnonzero(dataset.mask_val.reshape(-1))
        self._y_test_np = dataset.y_obs.reshape(-1)[self._mask_test_flat]
        self._y_val_np = dataset.y_obs.reshape(-1)[self._mask_val_flat]
        self._dt_test_np = dataset.delta_true.reshape(-1)[self._mask_test_flat].astype(np.float64)

        self._y_train_j = jnp.asarray(
            np.where(dataset.mask_train, dataset.y_obs, 0.0), dtype=jnp.float64
        )
        self._y_test_j = jnp.asarray(self._y_test_np, dtype=jnp.float64)
        self._y_val_j = jnp.asarray(self._y_val_np, dtype=jnp.float64)
        test_idx_j = jnp.asarray(self._mask_test_flat, dtype=jnp.int32)
        val_idx_j = jnp.asarray(self._mask_val_flat, dtype=jnp.int32)

        self._delta_true_j = jnp.asarray(dataset.delta_true, dtype=jnp.float32)
        self._delta_L_true_j = jnp.asarray(dataset.delta_L_true, dtype=jnp.float32)
        self._P_true_det = np.asarray(
            compute_shell_cross_power_f64(self.grid, self._delta_true_j, None), dtype=np.float64
        )
        self._P_true_L = np.asarray(
            compute_shell_cross_power_f64(self.grid, self._delta_L_true_j, None), dtype=np.float64
        )

        sigma_nom = float(dataset.sigma)
        pair = self.pair

        def _eval_one_full(u_glob: jnp.ndarray, u_field: jnp.ndarray):
            st = V2ParamState(u_glob=u_glob, u_field=u_field)
            delta_det, delta_L = bundle.forward_1lpt(st)
            flat_det = delta_det.reshape(-1)
            mu_test = flat_det[test_idx_j]
            mu_val = flat_det[val_idx_j]
            if pair == 2:
                sig_s = u_to_sigma_eps_v2(u_glob[6])
                ell_train = ell_variable_sigma_f64(self._y_train_j, delta_det, sig_s)
            else:
                sig_s = jnp.float64(sigma_nom)
                ell_train = ell_fixed_sigma_f64(self._y_train_j, delta_det, sigma=sigma_nom)

            p_det = compute_shell_cross_power_f64(self.grid, delta_det, None)
            p_det_cross = compute_shell_cross_power_f64(self.grid, delta_det, self._delta_true_j)
            p_L = compute_shell_cross_power_f64(self.grid, delta_L, None)
            p_L_cross = compute_shell_cross_power_f64(self.grid, delta_L, self._delta_L_true_j)
            return mu_test, mu_val, sig_s, ell_train, p_det, p_det_cross, p_L, p_L_cross

        def _eval_one_nll_only(u_glob: jnp.ndarray, u_field: jnp.ndarray):
            st = V2ParamState(u_glob=u_glob, u_field=u_field)
            delta_det, _ = bundle.forward_1lpt(st)
            flat_det = delta_det.reshape(-1)
            mu_test = flat_det[test_idx_j].astype(jnp.float64)
            mu_val = flat_det[val_idx_j].astype(jnp.float64)
            if pair == 2:
                sig_s = u_to_sigma_eps_v2(u_glob[6])
            else:
                sig_s = jnp.float64(sigma_nom)
            var = sig_s * sig_s
            lnorm = -0.5 * (LOG_2PI + jnp.log(var))
            lp_test = lnorm - 0.5 * ((self._y_test_j - mu_test) ** 2) / var
            lp_val = lnorm - 0.5 * ((self._y_val_j - mu_val) ** 2) / var
            return lp_test, lp_val

        @jax.jit
        def _eval_batch_full(ug_b: jnp.ndarray, uf_b: jnp.ndarray):
            mu_t, mu_v, sig_b, ell_tr_b, p_d, p_dc, p_l, p_lc = jax.vmap(_eval_one_full)(ug_b, uf_b)
            lse_tr = jax.scipy.special.logsumexp(ell_tr_b, axis=0)
            return mu_t, mu_v, sig_b, lse_tr, p_d, p_dc, p_l, p_lc

        @jax.jit
        def _eval_batch_nll(ug_b: jnp.ndarray, uf_b: jnp.ndarray):
            lp_t, lp_v = jax.vmap(_eval_one_nll_only)(ug_b, uf_b)
            return (
                jax.scipy.special.logsumexp(lp_t, axis=0),
                jax.scipy.special.logsumexp(lp_v, axis=0),
            )

        self._eval_batch_full = _eval_batch_full
        self._eval_batch_nll = _eval_batch_nll

        self.count: int = 0
        self._lse_ell_train = np.full((self.M, self.M, self.M), -np.inf, dtype=np.float64)
        self._lse_lp_test = np.full((len(self._mask_test_flat),), -np.inf, dtype=np.float64)
        self._lse_lp_val = np.full((len(self._mask_val_flat),), -np.inf, dtype=np.float64)

        self._mu_test_chunks: List[np.ndarray] = []
        self._mu_val_chunks: List[np.ndarray] = []
        self._sigma_chunks: List[np.ndarray] = []
        self._u_glob_chunks: List[np.ndarray] = []
        self._p_det_chunks: List[np.ndarray] = []
        self._p_det_cross_chunks: List[np.ndarray] = []
        self._p_L_chunks: List[np.ndarray] = []
        self._p_L_cross_chunks: List[np.ndarray] = []

    def add_batch(self, u_glob_batch: jnp.ndarray | np.ndarray, u_field_batch: jnp.ndarray | np.ndarray) -> None:
        """Process a batch of B posterior draws (shape `(B, d_g)`, `(B, k_modes)`)."""
        ug_np = np.asarray(u_glob_batch, dtype=np.float64)
        uf_np = np.asarray(u_field_batch, dtype=np.float32)
        if ug_np.ndim == 1:
            ug_np = ug_np[None, :]
            uf_np = uf_np[None, :]
        B = int(ug_np.shape[0])
        if B == 0:
            return

        # Sub-batch at size <= 8 to keep peak GPU VRAM low on 64^3
        max_bs = 8
        for i0 in range(0, B, max_bs):
            i1 = min(i0 + max_bs, B)
            ug_j = jnp.asarray(ug_np[i0:i1], dtype=jnp.float64)
            uf_j = jnp.asarray(uf_np[i0:i1], dtype=jnp.float32)
            self._u_glob_chunks.append(ug_np[i0:i1].copy())
            self.count += i1 - i0

            if self.nll_only:
                lse_t, lse_v = self._eval_batch_nll(ug_j, uf_j)
                self._lse_lp_test = np.logaddexp(self._lse_lp_test, np.asarray(lse_t, dtype=np.float64))
                self._lse_lp_val = np.logaddexp(self._lse_lp_val, np.asarray(lse_v, dtype=np.float64))
            else:
                mu_t, mu_v, sig_b, lse_tr, p_d, p_dc, p_l, p_lc = self._eval_batch_full(ug_j, uf_j)
                self._lse_ell_train = np.logaddexp(
                    self._lse_ell_train, np.asarray(lse_tr, dtype=np.float64)
                )
                self._mu_test_chunks.append(np.asarray(mu_t, dtype=np.float32))
                self._mu_val_chunks.append(np.asarray(mu_v, dtype=np.float32))
                self._sigma_chunks.append(np.asarray(sig_b, dtype=np.float64))
                self._p_det_chunks.append(np.asarray(p_d, dtype=np.float64))
                self._p_det_cross_chunks.append(np.asarray(p_dc, dtype=np.float64))
                self._p_L_chunks.append(np.asarray(p_l, dtype=np.float64))
                self._p_L_cross_chunks.append(np.asarray(p_lc, dtype=np.float64))

    def finalize_nll_only(self) -> Dict[str, Any]:
        """Finalize lightweight NLL-only evaluation (used for S = 4,096 check, §7.7)."""
        if self.count < 2:
            raise RuntimeError(f"Need >= 2 draws, got {self.count}")
        log_S = math.log(float(self.count))
        nll_test_vox = -(self._lse_lp_test - log_S)
        nll_val_vox = -(self._lse_lp_val - log_S)
        return {
            "n_draws": int(self.count),
            "nll_test": float(np.mean(nll_test_vox)),
            "nll_val": float(np.mean(nll_val_vox)),
            "nll_test_vox": nll_test_vox,
            "nll_val_vox": nll_val_vox,
        }

    def finalize(
        self,
        s_bar_for_fp: Optional[np.ndarray] = None,
        compute_crps_and_hdr: bool = True,
        hdr_n_mc: int = 1024,
        hdr_n_grid: int = 512,
        seed: int = 12345,
    ) -> Dict[str, Any]:
        """Compute all Section 7 and Section 8 metrics from the streamed S draws."""
        if self.nll_only:
            return self.finalize_nll_only()
        if self.count < 2:
            raise RuntimeError(f"Need >= 2 draws to finalize, got {self.count}.")

        S = int(self.count)
        mu_test = np.concatenate(self._mu_test_chunks, axis=0)  # (S, n_test) f32
        mu_val = np.concatenate(self._mu_val_chunks, axis=0)    # (S, n_val) f32
        sig_draws = np.concatenate(self._sigma_chunks, axis=0)   # (S,) f64
        u_glob_arr = np.concatenate(self._u_glob_chunks, axis=0) # (S, d_g) f64
        phys_arr = u_glob_batch_to_physical_np_v2(u_glob_arr)

        # 1. Held-out NLL & Jensen diversity
        nll_test_vox, dlog_test_vox = compute_nll_and_jensen_gpu(
            mu_test, self._y_test_np, sig_draws
        )
        nll_val_vox, dlog_val_vox = compute_nll_and_jensen_gpu(
            mu_val, self._y_val_np, sig_draws
        )

        # 2. PIT & KS
        pit_test = compute_pit_gpu(mu_test, self._y_test_np, sig_draws)
        pit_ks = float(kstest(pit_test, "uniform").statistic)
        pit_counts, pit_edges = np.histogram(pit_test, bins=20, range=(0.0, 1.0))

        # 3. Exact Gaussian-mixture CRPS & 68%/95% HDR
        if compute_crps_and_hdr:
            crps_vox = compute_crps_gpu(
                mu_test, self._y_test_np, sig_draws, max_draws=None, voxel_chunk=2048
            )
            hdr = compute_hdr_gpu(
                mu_test,
                self._y_test_np,
                sig_draws,
                n_mc=hdr_n_mc,
                n_grid=hdr_n_grid,
                voxel_chunk=2048,
                seed=seed,
            )
        else:
            crps_vox = np.full(len(self._y_test_np), np.nan, dtype=np.float64)
            nan_v = np.full(len(self._y_test_np), np.nan, dtype=np.float64)
            hdr = {k: nan_v for k in ("cov68", "width68", "multi68", "cov95", "width95", "multi95")}

        # 4. Density-quintile stratification across 5 quintiles of delta_true on I_test (§7.4)
        edges = np.quantile(self._dt_test_np, [0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
        quintiles_true: List[Dict[str, Any]] = []
        for q in range(5):
            if q < 4:
                m = (self._dt_test_np >= edges[q]) & (self._dt_test_np < edges[q + 1])
            else:
                m = (self._dt_test_np >= edges[q]) & (self._dt_test_np <= edges[q + 1])
            pit_q = pit_test[m]
            ks_q = float(kstest(pit_q, "uniform").statistic) if pit_q.size > 0 else float("nan")
            quintiles_true.append(
                {
                    "quintile": q + 1,
                    "n_voxels": int(np.sum(m)),
                    "delta_lo": float(edges[q]),
                    "delta_hi": float(edges[q + 1]),
                    "nll": float(np.mean(nll_test_vox[m])),
                    "delta_log": float(np.mean(dlog_test_vox[m])),
                    "crps": float(np.mean(crps_vox[m])) if compute_crps_and_hdr else float("nan"),
                    "pit_ks": ks_q,
                    "hdr68_cov": float(np.mean(hdr["cov68"][m])) if compute_crps_and_hdr else float("nan"),
                    "hdr68_width": float(np.mean(hdr["width68"][m])) if compute_crps_and_hdr else float("nan"),
                    "hdr95_cov": float(np.mean(hdr["cov95"][m])) if compute_crps_and_hdr else float("nan"),
                    "hdr95_width": float(np.mean(hdr["width95"][m])) if compute_crps_and_hdr else float("nan"),
                }
            )

        # 5. Fourier field diagnostics: T(k) and R(k) against delta_true and delta_L_true (§7.5)
        def _safe_col_pcts(mat: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
            n_b = mat.shape[1]
            med = np.full(n_b, np.nan, dtype=np.float64)
            q025 = np.full(n_b, np.nan, dtype=np.float64)
            q975 = np.full(n_b, np.nan, dtype=np.float64)
            for b in range(n_b):
                col = mat[:, b]
                ok = np.isfinite(col)
                if np.any(ok):
                    q025[b], med[b], q975[b] = np.percentile(col[ok], [2.5, 50.0, 97.5])
            return med, q025, q975

        def _tr_summary(p_auto: np.ndarray, p_cross: np.ndarray, p_true: np.ndarray) -> Dict[str, Any]:
            valid_t = p_true > 0.0
            denom_t = np.where(valid_t, p_true, 1.0)
            T_mat = np.where(valid_t[None, :], np.sqrt(np.maximum(p_auto, 0.0) / denom_t[None, :]), np.nan)
            denom_r = np.sqrt(np.maximum(p_auto * p_true[None, :], 0.0))
            R_mat = np.where(denom_r > 0.0, p_cross / np.where(denom_r > 0.0, denom_r, 1.0), np.nan)
            R_mat = np.clip(R_mat, -1.0, 1.0)
            T_med, T_q025, T_q975 = _safe_col_pcts(T_mat)
            R_med, R_q025, R_q975 = _safe_col_pcts(R_mat)
            return {
                "T_med": T_med.tolist(),
                "T_q025": T_q025.tolist(),
                "T_q975": T_q975.tolist(),
                "R_med": R_med.tolist(),
                "R_q025": R_q025.tolist(),
                "R_q975": R_q975.tolist(),
                "T_mean": float(np.mean(T_med[np.isfinite(T_med)])) if np.any(np.isfinite(T_med)) else float("nan"),
                "R_mean": float(np.mean(R_med[np.isfinite(R_med)])) if np.any(np.isfinite(R_med)) else float("nan"),
            }

        p_det_arr = np.concatenate(self._p_det_chunks, axis=0)
        p_det_c_arr = np.concatenate(self._p_det_cross_chunks, axis=0)
        p_L_arr = np.concatenate(self._p_L_chunks, axis=0)
        p_L_c_arr = np.concatenate(self._p_L_cross_chunks, axis=0)

        field_det = _tr_summary(p_det_arr, p_det_c_arr, self._P_true_det)
        field_L = _tr_summary(p_L_arr, p_L_c_arr, self._P_true_L)

        # 6. Global parameter summaries & boundary proximity flag (§7.6, §8)
        global_summaries, bnd_flag, bnd_params = summarize_globals_and_boundaries_v2(
            phys_arr, pair=self.pair
        )

        # 7. Independent-chain fixed-point residual D_fp(s_bar) on I_train (§8)
        D_fp = float("nan")
        med_abs_s_diff = float("nan")
        if s_bar_for_fp is not None:
            s_eval = self._lse_ell_train - math.log(float(S))
            mt = self.dataset.mask_train
            diff = s_eval[mt] - np.asarray(s_bar_for_fp, dtype=np.float64)[mt]
            D_fp = float(np.mean(np.expm1(np.clip(diff, -500.0, 500.0)) - diff))
            med_abs_s_diff = float(np.median(np.abs(diff)))

        nll_test = float(np.mean(nll_test_vox))
        nll_val = float(np.mean(nll_val_vox))
        return {
            "n_draws": S,
            "nll_test": nll_test,
            "nll_val": nll_val,
            "oracle_nll_test": float(self.dataset.oracle_nll_test),
            "oracle_nll_val": float(self.dataset.oracle_nll_val),
            "delta_nll_oracle": float(nll_test - self.dataset.oracle_nll_test),
            "delta_log": float(np.mean(dlog_test_vox)),
            "delta_log_val": float(np.mean(dlog_val_vox)),
            "crps": float(np.mean(crps_vox)) if compute_crps_and_hdr else float("nan"),
            "pit_ks": pit_ks,
            "pit_hist_counts": pit_counts.tolist(),
            "pit_hist_edges": pit_edges.tolist(),
            "hdr68_cov": float(np.mean(hdr["cov68"])) if compute_crps_and_hdr else float("nan"),
            "hdr68_width": float(np.mean(hdr["width68"])) if compute_crps_and_hdr else float("nan"),
            "hdr68_multimodal": float(np.mean(hdr["multi68"])) if compute_crps_and_hdr else float("nan"),
            "hdr95_cov": float(np.mean(hdr["cov95"])) if compute_crps_and_hdr else float("nan"),
            "hdr95_width": float(np.mean(hdr["width95"])) if compute_crps_and_hdr else float("nan"),
            "hdr95_multimodal": float(np.mean(hdr["multi95"])) if compute_crps_and_hdr else float("nan"),
            "quintiles_true": quintiles_true,
            "k_bin_centers": self.grid.k_bin_centers.tolist(),
            "k_bin_counts": self.grid.k_bin_counts.tolist(),
            "field_det": field_det,
            "field_L": field_L,
            "global_marginals": global_summaries,
            "boundary_proximity_flag": bnd_flag,
            "boundary_proximity_params": bnd_params,
            "D_fp": D_fp,
            "med_abs_s_diff": med_abs_s_diff,
            # Host arrays popped by callers before JSON serialization
            "nll_test_vox": nll_test_vox,
            "nll_val_vox": nll_val_vox,
            "phys_draws": phys_arr,
        }
