"""Evaluation metrics and streaming posterior field diagnostics (§6.1, §6.2, §6.3).

All held-out predictive metrics (`NLL_test`, `Delta_NLL_oracle`, `Skill_log`, `Delta_log`,
exact Grimit CRPS, PIT / `KS_PIT`, 68%/95% HDR coverage/width/multimodality, and true +
observable density-quintile stratification) and cosmological field-level summaries
(`T(k)`, `R(k)`, voxelwise `z_vox`, `eta(k)`, `P_V(k)`, Spearman `rho(V_i, delta_true_i^2)`,
global marginals, `D_fp`, split-Rhat, and ESS) are implemented with streaming memory safety
so 128^3 runs never hold 200 full 3D boxes in RAM simultaneously.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
from numpyro.diagnostics import effective_sample_size, split_gelman_rubin
from scipy.stats import kstest, skew, spearmanr

from pro_efp.field_level.model import (
    GLOBAL_PARAM_NAMES,
    GLOBAL_PARAM_NAMES_B2,
    LOG_2PI,
    ParamState,
    SyntheticDataset,
    ell_fixed_sigma_f64,
    forward_1lpt_from_param_state,
    u_glob_batch_to_physical_np,
    u_to_sigma_eps,
)
from pro_efp.field_level.physics import CosmologyTable, MeshGrid

# ---------------------------------------------------------------------------
# Shell Power Spectrum (§6.2)
# ---------------------------------------------------------------------------


def compute_shell_cross_power_f64(
    grid: MeshGrid,
    field1: jnp.ndarray,
    field2: Optional[jnp.ndarray] = None,
) -> jnp.ndarray:
    """Compute exact 20-bin shell power P_{XY}(k_b) = (V_box / (M^6 |B_b|)) sum Re(X_k Y_k*)."""
    f1_k = jnp.fft.rfftn(jnp.asarray(field1, dtype=jnp.float32)).astype(jnp.complex128)
    if field2 is None:
        prod = f1_k.real * f1_k.real + f1_k.imag * f1_k.imag
    else:
        f2_k = jnp.fft.rfftn(jnp.asarray(field2, dtype=jnp.float32)).astype(jnp.complex128)
        prod = f1_k.real * f2_k.real + f1_k.imag * f2_k.imag

    weights = (prod * grid.rfftw).reshape(-1)
    sums = jnp.bincount(grid.k_bin_idx, weights=weights, length=grid.n_k_bins + 1)[: grid.n_k_bins]
    counts = jnp.asarray(grid.k_bin_counts, dtype=jnp.float64)
    norm = grid.V_box / float(grid.M**6)
    safe_counts = jnp.where(counts > 0.0, counts, 1.0)
    return jnp.where(counts > 0.0, norm * sums / safe_counts, jnp.nan)


# ---------------------------------------------------------------------------
# Streaming Posterior Evaluator (§5.6, §6.2, §6.3)
# ---------------------------------------------------------------------------


class StreamingFieldEvaluator:
    """Streams posterior draws q^{(s)} without ever storing S full M^3 volumes in RAM."""

    def __init__(
        self,
        table: CosmologyTable,
        grid: MeshGrid,
        dataset: SyntheticDataset,
        is_b2: bool = False,
        expected_draws: Optional[int] = None,
    ) -> None:
        self.table = table
        self.grid = grid
        self.dataset = dataset
        self.is_b2 = bool(is_b2)
        self.M = grid.M
        self.n_bins = grid.n_k_bins

        self._mask_test_flat = np.flatnonzero(dataset.mask_test.reshape(-1))
        self._mask_val_flat = np.flatnonzero(dataset.mask_val.reshape(-1))
        self._mask_train_j = jnp.asarray(dataset.mask_train, dtype=jnp.bool_)
        self._y_train_j = jnp.asarray(
            np.where(dataset.mask_train, dataset.y_obs, 0.0), dtype=jnp.float64
        )
        self._delta_true_j = jnp.asarray(dataset.delta_true, dtype=jnp.float32)
        self._delta_L_true_j = jnp.asarray(dataset.delta_L_true, dtype=jnp.float32)
        self._delta_true_k = np.asarray(
            jnp.fft.rfftn(self._delta_true_j).astype(jnp.complex128)
        )
        self._delta_L_true_k = np.asarray(
            jnp.fft.rfftn(self._delta_L_true_j).astype(jnp.complex128)
        )
        self._P_true_det = np.asarray(
            compute_shell_cross_power_f64(grid, self._delta_true_j, None), dtype=np.float64
        )
        self._P_true_L = np.asarray(
            compute_shell_cross_power_f64(grid, self._delta_L_true_j, None), dtype=np.float64
        )

        # Precompile per-draw GPU evaluator returning only compact summaries + test/val voxels
        test_idx_j = jnp.asarray(self._mask_test_flat, dtype=jnp.int32)
        val_idx_j = jnp.asarray(self._mask_val_flat, dtype=jnp.int32)
        sigma = float(dataset.sigma)

        @jax.jit
        def _eval_draw(u_glob: jnp.ndarray, xi: jnp.ndarray):
            st = ParamState(u_glob=u_glob, xi=xi)
            delta_det, delta_L = forward_1lpt_from_param_state(table, grid, st)
            flat_det = delta_det.reshape(-1)
            mu_test = flat_det[test_idx_j]
            mu_val = flat_det[val_idx_j]
            ell_train = ell_fixed_sigma_f64(self._y_train_j, delta_det, sigma=sigma)

            p_det = compute_shell_cross_power_f64(grid, delta_det, None)
            p_det_cross = compute_shell_cross_power_f64(grid, delta_det, self._delta_true_j)
            p_L = compute_shell_cross_power_f64(grid, delta_L, None)
            p_L_cross = compute_shell_cross_power_f64(grid, delta_L, self._delta_L_true_j)
            det_k = jnp.fft.rfftn(delta_det).astype(jnp.complex128)
            L_k = jnp.fft.rfftn(delta_L).astype(jnp.complex128)
            return delta_det, delta_L, mu_test, mu_val, ell_train, p_det, p_det_cross, p_L, p_L_cross, det_k, L_k

        self._eval_draw_jit = _eval_draw

        # Streaming accumulators on host (float64)
        self.count: int = 0
        self._mean_det = np.zeros((self.M, self.M, self.M), dtype=np.float64)
        self._m2_det = np.zeros((self.M, self.M, self.M), dtype=np.float64)
        self._mean_L = np.zeros((self.M, self.M, self.M), dtype=np.float64)
        self._m2_L = np.zeros((self.M, self.M, self.M), dtype=np.float64)

        kshape = (self.M, self.M, self.M // 2 + 1)
        self._mean_det_k = np.zeros(kshape, dtype=np.complex128)
        self._m2_det_k = np.zeros(kshape, dtype=np.float64)
        self._mean_L_k = np.zeros(kshape, dtype=np.complex128)
        self._m2_L_k = np.zeros(kshape, dtype=np.float64)

        self._lse_ell_train = np.full((self.M, self.M, self.M), -np.inf, dtype=np.float64)

        # Compact per-draw lists
        self._mu_test_list: List[np.ndarray] = []
        self._mu_val_list: List[np.ndarray] = []
        self._sigma_list: List[float] = []
        self._u_glob_list: List[np.ndarray] = []
        self._p_det_list: List[np.ndarray] = []
        self._p_det_cross_list: List[np.ndarray] = []
        self._p_L_list: List[np.ndarray] = []
        self._p_L_cross_list: List[np.ndarray] = []

    def add_draw(self, u_glob: jnp.ndarray | np.ndarray, xi: jnp.ndarray | np.ndarray) -> None:
        """Process a single posterior draw q^{(s)} and update all online accumulators."""
        ug_j = jnp.asarray(u_glob, dtype=jnp.float64)
        xi_j = jnp.asarray(xi, dtype=jnp.float32)

        (
            delta_det_j,
            delta_L_j,
            mu_test_j,
            mu_val_j,
            ell_train_j,
            p_det_j,
            p_det_cross_j,
            p_L_j,
            p_L_cross_j,
            det_k_j,
            L_k_j,
        ) = self._eval_draw_jit(ug_j, xi_j)

        det_np = np.asarray(delta_det_j, dtype=np.float64)
        L_np = np.asarray(delta_L_j, dtype=np.float64)
        det_k_np = np.asarray(det_k_j, dtype=np.complex128)
        L_k_np = np.asarray(L_k_j, dtype=np.complex128)
        ell_np = np.asarray(ell_train_j, dtype=np.float64)

        self.count += 1
        n = float(self.count)

        # Welford online mean & variance (real space)
        d1 = det_np - self._mean_det
        self._mean_det += d1 / n
        self._m2_det += d1 * (det_np - self._mean_det)

        d1L = L_np - self._mean_L
        self._mean_L += d1L / n
        self._m2_L += d1L * (L_np - self._mean_L)

        # Welford online mean & variance (Fourier space for exact eta(k_b))
        dk1 = det_k_np - self._mean_det_k
        self._mean_det_k += dk1 / n
        dk2 = det_k_np - self._mean_det_k
        self._m2_det_k += dk1.real * dk2.real + dk1.imag * dk2.imag

        dk1L = L_k_np - self._mean_L_k
        self._mean_L_k += dk1L / n
        dk2L = L_k_np - self._mean_L_k
        self._m2_L_k += dk1L.real * dk2L.real + dk1L.imag * dk2L.imag

        # Running logsumexp of ell on training voxels for endpoint fixed-point check D_fp
        self._lse_ell_train = np.logaddexp(self._lse_ell_train, ell_np)

        self._mu_test_list.append(np.asarray(mu_test_j, dtype=np.float32))
        self._mu_val_list.append(np.asarray(mu_val_j, dtype=np.float32))
        ug_np = np.asarray(ug_j, dtype=np.float64)
        self._u_glob_list.append(ug_np)
        if self.is_b2:
            sig_s = float(u_to_sigma_eps(ug_j[6], sigma=self.dataset.sigma))
        else:
            sig_s = float(self.dataset.sigma)
        self._sigma_list.append(sig_s)

        self._p_det_list.append(np.asarray(p_det_j, dtype=np.float64))
        self._p_det_cross_list.append(np.asarray(p_det_cross_j, dtype=np.float64))
        self._p_L_list.append(np.asarray(p_L_j, dtype=np.float64))
        self._p_L_cross_list.append(np.asarray(p_L_cross_j, dtype=np.float64))

    def add_bank_snapshot(self, state_bank: ParamState) -> None:
        """Add all N particles in a ParamState bank snapshot (shape (N, ...))."""
        n_part = int(state_bank.u_glob.shape[0])
        for m in range(n_part):
            self.add_draw(state_bank.u_glob[m], state_bank.xi[m])

    def get_bandpower_5_history(self) -> np.ndarray:
        """Return (S, 5) coarse Fourier P(k) bandpowers (4 contiguous k-bins per band) for Rhat/ESS."""
        p_det = np.stack(self._p_det_list, axis=0)  # (S, 20)
        bands = []
        for b in range(5):
            sl = p_det[:, 4 * b : 4 * (b + 1)]
            bands.append(np.nanmean(sl, axis=1))
        return np.stack(bands, axis=1)  # (S, 5)

    def get_s_eval_train(self) -> np.ndarray:
        """Return hat_s_eval = logsumexp_s ell_i(q^{(s)}) - log(S) (float64, M^3)."""
        if self.count == 0:
            raise RuntimeError("No draws added to StreamingFieldEvaluator.")
        return self._lse_ell_train - math.log(float(self.count))

    def get_central_slice_bundle(self) -> Dict[str, np.ndarray]:
        """Return central z = M // 2 2D slices for fig4 visualization."""
        z_mid = self.M // 2
        denom = max(self.count - 1, 1)
        var_det = self._m2_det / float(denom)
        return {
            "delta_true_slice": self.dataset.delta_true[:, :, z_mid].astype(np.float32),
            "y_obs_slice": self.dataset.y_obs[:, :, z_mid].astype(np.float32),
            "mean_det_slice": self._mean_det[:, :, z_mid].astype(np.float32),
            "var_det_slice": var_det[:, :, z_mid].astype(np.float32),
            "sigma_draws": np.asarray(self._sigma_list, dtype=np.float64),
        }

    def finalize(
        self,
        s_bar_for_fp: Optional[np.ndarray] = None,
        compute_crps_and_hdr: bool = True,
        crps_max_draws_128: int = 64,
        hdr_n_mc: int = 1024,
        hdr_n_grid: int = 512,
        seed: int = 12345,
    ) -> Dict[str, Any]:
        """Compute all §6.1, §6.2, and §6.3 metrics from streamed draws."""
        if self.count < 2:
            raise RuntimeError(f"Need at least 2 draws to finalize, got {self.count}.")

        S = self.count
        mu_test = np.stack(self._mu_test_list, axis=0)  # (S, n_test) float32
        mu_val = np.stack(self._mu_val_list, axis=0)    # (S, n_val) float32
        sig_draws = np.asarray(self._sigma_list, dtype=np.float64)  # (S,)
        u_glob_arr = np.stack(self._u_glob_list, axis=0)  # (S, d_g)
        phys_arr = u_glob_batch_to_physical_np(u_glob_arr, sigma=self.dataset.sigma)

        y_test = self.dataset.y_obs.reshape(-1)[self._mask_test_flat]
        y_val = self.dataset.y_obs.reshape(-1)[self._mask_val_flat]
        dt_test = self.dataset.delta_true.reshape(-1)[self._mask_test_flat].astype(np.float64)
        ds_test = self.dataset.delta_smooth.reshape(-1)[self._mask_test_flat].astype(np.float64)

        # --- §6.1 Held-out predictive metrics (test & validation) ---
        nll_vox, delta_log_vox = compute_nll_and_jensen_gpu(mu_test, y_test, sig_draws)
        nll_val_vox, _ = compute_nll_and_jensen_gpu(mu_val, y_val, sig_draws)
        nll_test = float(np.mean(nll_vox))
        nll_val = float(np.mean(nll_val_vox))
        delta_nll_oracle = nll_test - float(self.dataset.oracle_nll_test)
        skill_log = float(self.dataset.trivial_nll_test) - nll_test
        delta_log_mean = float(np.mean(delta_log_vox))

        pit_vals = compute_pit_gpu(mu_test, y_test, sig_draws)
        pit_ks = float(kstest(pit_vals, "uniform").statistic)
        pit_hist_counts, pit_hist_edges = np.histogram(pit_vals, bins=20, range=(0.0, 1.0))

        crps_vox = None
        hdr_res = None
        if compute_crps_and_hdr:
            max_crps_s = crps_max_draws_128 if len(y_test) > 100_000 else None
            crps_vox = compute_crps_gpu(
                mu_test, y_test, sig_draws, max_draws=max_crps_s, voxel_chunk=2048
            )
            hdr_res = compute_hdr_gpu(
                mu_test,
                y_test,
                sig_draws,
                n_mc=hdr_n_mc,
                n_grid=hdr_n_grid,
                voxel_chunk=4096,
                seed=seed,
            )

        # Density-quintile stratification (true & observable smoothed density, §6.1.7)
        per_vox_payload: Dict[str, np.ndarray] = {
            "nll": nll_vox,
            "delta_log": delta_log_vox,
        }
        if crps_vox is not None:
            per_vox_payload["crps"] = crps_vox
        if hdr_res is not None:
            per_vox_payload["hdr68_cov"] = hdr_res["cov68"]
            per_vox_payload["hdr68_width"] = hdr_res["width68"]
            per_vox_payload["hdr68_multimodal"] = hdr_res["multi68"]
            per_vox_payload["hdr95_cov"] = hdr_res["cov95"]
            per_vox_payload["hdr95_width"] = hdr_res["width95"]
            per_vox_payload["hdr95_multimodal"] = hdr_res["multi95"]

        quintiles_true = compute_quintile_stratification(per_vox_payload, dt_test)
        quintiles_smooth = compute_quintile_stratification(per_vox_payload, ds_test)

        # --- §6.2 Cosmological field-level summary diagnostics ---
        var_det = self._m2_det / float(S - 1)
        var_L = self._m2_L / float(S - 1)

        field_det = _summarize_field_diagnostics(
            grid=self.grid,
            mean_field=self._mean_det,
            var_field=var_det,
            true_field=self.dataset.delta_true.astype(np.float64),
            mean_k=self._mean_det_k,
            m2_k=self._m2_det_k,
            true_k=self._delta_true_k,
            p_draws=np.stack(self._p_det_list, axis=0),
            p_cross_draws=np.stack(self._p_det_cross_list, axis=0),
            p_true=self._P_true_det,
            n_draws=S,
        )
        field_L = _summarize_field_diagnostics(
            grid=self.grid,
            mean_field=self._mean_L,
            var_field=var_L,
            true_field=self.dataset.delta_L_true.astype(np.float64),
            mean_k=self._mean_L_k,
            m2_k=self._m2_L_k,
            true_k=self._delta_L_true_k,
            p_draws=np.stack(self._p_L_list, axis=0),
            p_cross_draws=np.stack(self._p_L_cross_list, axis=0),
            p_true=self._P_true_L,
            n_draws=S,
        )

        # Posterior variance structure (§6.2.4)
        P_V_k = np.asarray(
            compute_shell_cross_power_f64(
                self.grid, jnp.asarray(var_det, dtype=jnp.float32), None
            ),
            dtype=np.float64,
        )
        var_test = var_det.reshape(-1)[self._mask_test_flat]
        spearman_rho = float(spearmanr(var_test, dt_test**2).statistic)

        # Global parameter marginals (§6.2.5)
        names = GLOBAL_PARAM_NAMES_B2 if self.is_b2 else GLOBAL_PARAM_NAMES
        global_marginals: Dict[str, Dict[str, float]] = {}
        for idx, name in enumerate(names):
            col = phys_arr[:, idx]
            q025, q16, q50, q84, q975 = np.percentile(col, [2.5, 16.0, 50.0, 84.0, 97.5])
            global_marginals[name] = {
                "mean": float(np.mean(col)),
                "sd": float(np.std(col, ddof=1)),
                "median": float(q50),
                "q16": float(q16),
                "q84": float(q84),
                "q025": float(q025),
                "q975": float(q975),
            }

        # Endpoint fixed-point check D_fp(s_bar) (§6.3.2)
        fp_metrics: Dict[str, float] = {"D_fp": float("nan"), "med_abs_s_diff": float("nan")}
        if s_bar_for_fp is not None:
            fp_metrics = compute_fixed_point_discrepancy(
                self.get_s_eval_train(), s_bar_for_fp, self.dataset.mask_train
            )

        out: Dict[str, Any] = {
            "n_draws": S,
            "nll_test": nll_test,
            "nll_val": nll_val,
            "oracle_nll_test": float(self.dataset.oracle_nll_test),
            "oracle_nll_val": float(self.dataset.oracle_nll_val),
            "delta_nll_oracle": delta_nll_oracle,
            "trivial_nll_test": float(self.dataset.trivial_nll_test),
            "skill_log": skill_log,
            "delta_log": delta_log_mean,
            "crps": float(np.mean(crps_vox)) if crps_vox is not None else float("nan"),
            "pit_ks": pit_ks,
            "pit_hist_counts": pit_hist_counts.tolist(),
            "pit_hist_edges": pit_hist_edges.tolist(),
            "hdr68_cov": float(np.mean(hdr_res["cov68"])) if hdr_res is not None else float("nan"),
            "hdr68_width": float(np.mean(hdr_res["width68"])) if hdr_res is not None else float("nan"),
            "hdr68_multimodal": float(np.mean(hdr_res["multi68"])) if hdr_res is not None else float("nan"),
            "hdr95_cov": float(np.mean(hdr_res["cov95"])) if hdr_res is not None else float("nan"),
            "hdr95_width": float(np.mean(hdr_res["width95"])) if hdr_res is not None else float("nan"),
            "hdr95_multimodal": float(np.mean(hdr_res["multi95"])) if hdr_res is not None else float("nan"),
            "quintiles_true": quintiles_true,
            "quintiles_smooth": quintiles_smooth,
            "field_det": field_det,
            "field_L": field_L,
            "k_bin_centers": self.grid.k_bin_centers.tolist(),
            "k_bin_counts": self.grid.k_bin_counts.tolist(),
            "P_V_k": P_V_k.tolist(),
            "spearman_var_delta2": spearman_rho,
            "global_marginals": global_marginals,
            "D_fp": fp_metrics["D_fp"],
            "med_abs_s_diff": fp_metrics["med_abs_s_diff"],
            "phys_draws": phys_arr,
            "bandpower_5_draws": self.get_bandpower_5_history(),
        }
        return out


# ---------------------------------------------------------------------------
# Held-Out Predictive Metric Kernels (§6.1)
# ---------------------------------------------------------------------------


@jax.jit
def _nll_jensen_chunk(
    mu_blk: jnp.ndarray,
    y_blk: jnp.ndarray,
    sig_s: jnp.ndarray,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Chunk kernel for NLL and Jensen diversity gain Delta_log in float64."""
    # mu_blk: (S, B), y_blk: (B,), sig_s: (S,)
    S = mu_blk.shape[0]
    mu64 = mu_blk.astype(jnp.float64)
    sig_col = sig_s[:, None]
    z = (y_blk[None, :] - mu64) / sig_col
    log_p = -0.5 * LOG_2PI - jnp.log(sig_col) - 0.5 * (z * z)
    log_mix = jax.scipy.special.logsumexp(log_p, axis=0) - math.log(float(S))
    nll = -log_mix
    mean_neg_lp = -jnp.mean(log_p, axis=0)
    delta_log = jnp.maximum(mean_neg_lp - nll, 0.0)
    return nll, delta_log


def compute_nll_and_jensen_gpu(
    mu_test: np.ndarray,
    y_test: np.ndarray,
    sigma_draws: np.ndarray,
    voxel_chunk: int = 16384,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute per-voxel NLL_test and Jensen functional diversity gain Delta_log (§6.1.1, §6.1.3)."""
    n_test = len(y_test)
    sig_j = jnp.asarray(sigma_draws, dtype=jnp.float64)
    nll_out = np.empty(n_test, dtype=np.float64)
    dlog_out = np.empty(n_test, dtype=np.float64)
    for i0 in range(0, n_test, voxel_chunk):
        i1 = min(i0 + voxel_chunk, n_test)
        nll_b, dlog_b = _nll_jensen_chunk(
            jnp.asarray(mu_test[:, i0:i1], dtype=jnp.float32),
            jnp.asarray(y_test[i0:i1], dtype=jnp.float64),
            sig_j,
        )
        nll_out[i0:i1] = np.asarray(nll_b, dtype=np.float64)
        dlog_out[i0:i1] = np.asarray(dlog_b, dtype=np.float64)
    return nll_out, dlog_out


@jax.jit
def _pit_chunk(
    mu_blk: jnp.ndarray,
    y_blk: jnp.ndarray,
    sig_s: jnp.ndarray,
) -> jnp.ndarray:
    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    z = (y_blk[None, :] - mu_blk.astype(jnp.float64)) / sig_s[:, None]
    cdf = 0.5 * (1.0 + jax.scipy.special.erf(z * inv_sqrt2))
    return jnp.mean(cdf, axis=0)


def compute_pit_gpu(
    mu_test: np.ndarray,
    y_test: np.ndarray,
    sigma_draws: np.ndarray,
    voxel_chunk: int = 16384,
) -> np.ndarray:
    """Compute exact mixture PIT u_i = (1/S) sum_s Phi((y_i - mu_{i,s}) / sigma_{i,s}) (§6.1.5)."""
    n_test = len(y_test)
    sig_j = jnp.asarray(sigma_draws, dtype=jnp.float64)
    out = np.empty(n_test, dtype=np.float64)
    for i0 in range(0, n_test, voxel_chunk):
        i1 = min(i0 + voxel_chunk, n_test)
        out[i0:i1] = np.asarray(
            _pit_chunk(
                jnp.asarray(mu_test[:, i0:i1], dtype=jnp.float32),
                jnp.asarray(y_test[i0:i1], dtype=jnp.float64),
                sig_j,
            ),
            dtype=np.float64,
        )
    return out


@jax.jit
def _grimit_A(m: jnp.ndarray, v: jnp.ndarray) -> jnp.ndarray:
    """Exact Grimit et al. (2006) A(m, v) = 2 sqrt(v) phi(m/sqrt(v)) + m (2 Phi(m/sqrt(v)) - 1)."""
    std = jnp.sqrt(jnp.maximum(v, 1.0e-30))
    z = m / std
    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    inv_sqrt2pi = 1.0 / math.sqrt(2.0 * math.pi)
    return 2.0 * std * inv_sqrt2pi * jnp.exp(-0.5 * z * z) + m * jax.scipy.special.erf(
        z * inv_sqrt2
    )


@jax.jit
def _crps_chunk_scan(
    mu_blk: jnp.ndarray,
    y_blk: jnp.ndarray,
    sig_s: jnp.ndarray,
) -> jnp.ndarray:
    """Compute exact closed-form Gaussian-mixture CRPS for a voxel chunk (S, B)."""
    S = mu_blk.shape[0]
    mu64 = mu_blk.astype(jnp.float64)
    var_s = sig_s * sig_s

    term1 = jnp.mean(_grimit_A(y_blk[None, :] - mu64, var_s[:, None]), axis=0)

    # Scan over s to compute pairwise double sum with O(S * B) memory instead of O(S^2 * B)
    def body(acc, idx):
        m_diff = mu64[idx][None, :] - mu64  # (S, B)
        v_sum = (var_s[idx] + var_s)[:, None]  # (S, 1)
        return acc + jnp.sum(_grimit_A(m_diff, v_sum), axis=0), None

    term2_sum, _ = jax.lax.scan(body, jnp.zeros_like(y_blk), jnp.arange(S))
    term2 = term2_sum / (2.0 * float(S * S))
    return term1 - term2


def compute_crps_gpu(
    mu_test: np.ndarray,
    y_test: np.ndarray,
    sigma_draws: np.ndarray,
    max_draws: Optional[int] = None,
    voxel_chunk: int = 2048,
) -> np.ndarray:
    """Exact closed-form Gaussian-mixture CRPS evaluated in voxel chunks on GPU (§6.1.4)."""
    S_orig, n_test = mu_test.shape
    if max_draws is not None and S_orig > int(max_draws):
        idx = np.linspace(0, S_orig - 1, int(max_draws), dtype=int)
        mu_use = mu_test[idx]
        sig_use = sigma_draws[idx]
    else:
        mu_use = mu_test
        sig_use = sigma_draws

    sig_j = jnp.asarray(sig_use, dtype=jnp.float64)
    out = np.empty(n_test, dtype=np.float64)
    for i0 in range(0, n_test, voxel_chunk):
        i1 = min(i0 + voxel_chunk, n_test)
        crps_b = _crps_chunk_scan(
            jnp.asarray(mu_use[:, i0:i1], dtype=jnp.float32),
            jnp.asarray(y_test[i0:i1], dtype=jnp.float64),
            sig_j,
        )
        out[i0:i1] = np.asarray(crps_b, dtype=np.float64)
    return out


def _build_hdr_chunk_jit(n_mc: int, n_grid: int, micro_batch: int = 64):
    """Build JIT-compiled GPU HDR evaluator (68% & 95% coverage, width, multimodality) (§6.1.6)."""

    def _eval_one_voxel(mu_i: jnp.ndarray, y_i: jnp.ndarray, sig_s: jnp.ndarray, key_i: jax.Array):
        S = mu_i.shape[0]
        log_S = math.log(float(S))
        log_sig = jnp.log(sig_s)
        inv_sig = 1.0 / sig_s

        def _mix_logpdf(pts: jnp.ndarray) -> jnp.ndarray:
            # pts: (P,) -> returns (P,)
            z = (pts[:, None] - mu_i[None, :]) * inv_sig[None, :]
            lp = -0.5 * LOG_2PI - log_sig[None, :] - 0.5 * (z * z)
            return jax.scipy.special.logsumexp(lp, axis=1) - log_S

        k_idx, k_norm = jr.split(key_i)
        comp_idx = jr.randint(k_idx, shape=(n_mc,), minval=0, maxval=S)
        y_mc = mu_i[comp_idx] + sig_s[comp_idx] * jr.normal(k_norm, shape=(n_mc,), dtype=jnp.float64)

        max_sig = jnp.max(sig_s)
        lo = jnp.min(mu_i) - 4.5 * max_sig
        hi = jnp.max(mu_i) + 4.5 * max_sig
        grid_pts = jnp.linspace(lo, hi, n_grid, dtype=jnp.float64)
        dy = (hi - lo) / float(n_grid - 1)

        lp_mc = _mix_logpdf(y_mc)
        lp_obs = _mix_logpdf(y_i[None])[0]
        lp_grid = _mix_logpdf(grid_pts)

        log_c68 = jnp.percentile(lp_mc, 32.0)
        log_c95 = jnp.percentile(lp_mc, 5.0)

        cov68 = (lp_obs >= log_c68).astype(jnp.float64)
        cov95 = (lp_obs >= log_c95).astype(jnp.float64)

        mask68 = lp_grid >= log_c68
        mask95 = lp_grid >= log_c95
        width68 = jnp.sum(mask68).astype(jnp.float64) * dy
        width95 = jnp.sum(mask95).astype(jnp.float64) * dy

        # Count disconnected intervals via rising edges
        def _is_multimodal(m: jnp.ndarray) -> jnp.ndarray:
            pad = jnp.concatenate([jnp.array([False]), m, jnp.array([False])])
            n_comp = jnp.sum((~pad[:-1]) & pad[1:])
            return (n_comp >= 2).astype(jnp.float64)

        multi68 = _is_multimodal(mask68)
        multi95 = _is_multimodal(mask95)
        return cov68, width68, multi68, cov95, width95, multi95

    vmapped = jax.vmap(_eval_one_voxel, in_axes=(1, 0, None, 0))

    @jax.jit
    def _eval_batch(mu_blk: jnp.ndarray, y_blk: jnp.ndarray, sig_s: jnp.ndarray, keys: jax.Array):
        # mu_blk: (S, B), where B is a multiple of micro_batch
        S, B = mu_blk.shape
        n_micro = B // micro_batch
        mu_r = mu_blk.astype(jnp.float64).reshape(S, n_micro, micro_batch)
        mu_r = jnp.swapaxes(mu_r, 0, 1)  # (n_micro, S, micro_batch)
        y_r = y_blk.reshape(n_micro, micro_batch)
        k_r = keys.reshape(n_micro, micro_batch)

        def scan_body(_, inp):
            m_mb, y_mb, k_mb = inp
            return None, vmapped(m_mb, y_mb, sig_s, k_mb)

        _, res = jax.lax.scan(scan_body, None, (mu_r, y_r, k_r))
        return tuple(x.reshape(B) for x in res)

    return _eval_batch


_HDR_JIT_CACHE: Dict[Tuple[int, int, int], Any] = {}


def compute_hdr_gpu(
    mu_test: np.ndarray,
    y_test: np.ndarray,
    sigma_draws: np.ndarray,
    n_mc: int = 1024,
    n_grid: int = 512,
    voxel_chunk: int = 4096,
    seed: int = 12345,
) -> Dict[str, np.ndarray]:
    """Compute per-voxel 68% and 95% HDR coverage, width, and multimodality on GPU (§6.1.6)."""
    n_test = len(y_test)
    micro = 64
    cache_key = (int(n_mc), int(n_grid), micro)
    if cache_key not in _HDR_JIT_CACHE:
        _HDR_JIT_CACHE[cache_key] = _build_hdr_chunk_jit(n_mc, n_grid, micro_batch=micro)
    eval_batch = _HDR_JIT_CACHE[cache_key]

    sig_j = jnp.asarray(sigma_draws, dtype=jnp.float64)
    out = {
        k: np.empty(n_test, dtype=np.float64)
        for k in ("cov68", "width68", "multi68", "cov95", "width95", "multi95")
    }
    base_key = jr.key(int(seed))

    for chunk_idx, i0 in enumerate(range(0, n_test, voxel_chunk)):
        i1 = min(i0 + voxel_chunk, n_test)
        actual = i1 - i0
        pad_len = (micro - (actual % micro)) % micro
        mu_sl = mu_test[:, i0:i1]
        y_sl = y_test[i0:i1]
        if pad_len > 0:
            mu_sl = np.concatenate([mu_sl, np.repeat(mu_sl[:, -1:], pad_len, axis=1)], axis=1)
            y_sl = np.concatenate([y_sl, np.repeat(y_sl[-1:], pad_len, axis=0)], axis=0)

        keys = jr.split(jr.fold_in(base_key, chunk_idx), actual + pad_len)
        res = eval_batch(
            jnp.asarray(mu_sl, dtype=jnp.float32),
            jnp.asarray(y_sl, dtype=jnp.float64),
            sig_j,
            keys,
        )
        for key_name, arr in zip(
            ("cov68", "width68", "multi68", "cov95", "width95", "multi95"), res
        ):
            out[key_name][i0:i1] = np.asarray(arr[:actual], dtype=np.float64)

    return out


def compute_quintile_stratification(
    per_voxel_metrics: Dict[str, np.ndarray],
    density_vals: np.ndarray,
) -> List[Dict[str, float]]:
    """Aggregate per-voxel metrics across 5 density quintiles Q1..Q5 (§6.1.7)."""
    edges = np.quantile(density_vals, [0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    rows: List[Dict[str, float]] = []
    for q in range(5):
        lo, hi = float(edges[q]), float(edges[q + 1])
        if q < 4:
            mask = (density_vals >= lo) & (density_vals < hi)
        else:
            mask = (density_vals >= lo) & (density_vals <= hi)
        cnt = int(np.sum(mask))
        row: Dict[str, float] = {
            "quintile": q + 1,
            "count": cnt,
            "density_min": lo,
            "density_max": hi,
            "density_mean": float(np.mean(density_vals[mask])) if cnt > 0 else float("nan"),
        }
        for name, arr in per_voxel_metrics.items():
            row[name] = float(np.mean(arr[mask])) if cnt > 0 else float("nan")
        rows.append(row)
    return rows


# ---------------------------------------------------------------------------
# Cosmological Field & Convergence Diagnostics (§6.2, §6.3)
# ---------------------------------------------------------------------------


def _summarize_field_diagnostics(
    grid: MeshGrid,
    mean_field: np.ndarray,
    var_field: np.ndarray,
    true_field: np.ndarray,
    mean_k: np.ndarray,
    m2_k: np.ndarray,
    true_k: np.ndarray,
    p_draws: np.ndarray,
    p_cross_draws: np.ndarray,
    p_true: np.ndarray,
    n_draws: int,
) -> Dict[str, Any]:
    """Compute T(k), R(k), voxelwise z_vox stats, and k-space calibration ratio eta(k) (§6.2)."""
    with np.errstate(divide="ignore", invalid="ignore"):
        T_draws = np.sqrt(np.maximum(p_draws, 0.0) / p_true[None, :])
        R_draws = p_cross_draws / np.sqrt(np.maximum(p_draws * p_true[None, :], 1.0e-30))
        R_draws = np.where(np.isfinite(p_true[None, :]) & (p_draws > 0.0), R_draws, np.nan)

    T_q025 = np.full(grid.n_k_bins, np.nan, dtype=np.float64)
    T_med = np.full(grid.n_k_bins, np.nan, dtype=np.float64)
    T_q975 = np.full(grid.n_k_bins, np.nan, dtype=np.float64)
    R_q025 = np.full(grid.n_k_bins, np.nan, dtype=np.float64)
    R_med = np.full(grid.n_k_bins, np.nan, dtype=np.float64)
    R_q975 = np.full(grid.n_k_bins, np.nan, dtype=np.float64)
    for b in range(grid.n_k_bins):
        tb = T_draws[:, b]
        tb = tb[np.isfinite(tb)]
        if len(tb) > 0:
            T_q025[b], T_med[b], T_q975[b] = np.percentile(tb, [2.5, 50.0, 97.5])
        rb = R_draws[:, b]
        rb = rb[np.isfinite(rb)]
        if len(rb) > 0:
            R_q025[b], R_med[b], R_q975[b] = np.percentile(rb, [2.5, 50.0, 97.5])

    # Voxelwise z-score (§6.2.3)
    sd_vox = np.sqrt(np.maximum(var_field, 1.0e-18))
    z_vox = (mean_field - true_field) / sd_vox
    z_flat = z_vox.reshape(-1)
    z_mean = float(np.mean(z_flat))
    z_sd = float(np.std(z_flat, ddof=1))
    z_skew = float(skew(z_flat))

    # k-space error-to-variance ratio eta(k_b) (§6.2.3)
    rfftw_np = np.asarray(grid.rfftw, dtype=np.float64)
    bin_idx_np = np.asarray(grid.k_bin_idx, dtype=np.int32)
    err_k2 = ((mean_k.real - true_k.real) ** 2 + (mean_k.imag - true_k.imag) ** 2) * rfftw_np
    var_k2 = (m2_k / float(max(n_draws - 1, 1))) * rfftw_np

    num_b = np.bincount(bin_idx_np, weights=err_k2.reshape(-1), minlength=grid.n_k_bins + 1)[
        : grid.n_k_bins
    ]
    den_b = np.bincount(bin_idx_np, weights=var_k2.reshape(-1), minlength=grid.n_k_bins + 1)[
        : grid.n_k_bins
    ]
    with np.errstate(divide="ignore", invalid="ignore"):
        eta_k = np.where((grid.k_bin_counts > 0.0) & (den_b > 0.0), num_b / den_b, np.nan)

    return {
        "T_med": T_med.tolist(),
        "T_q025": T_q025.tolist(),
        "T_q975": T_q975.tolist(),
        "R_med": R_med.tolist(),
        "R_q025": R_q025.tolist(),
        "R_q975": R_q975.tolist(),
        "R_mean": float(np.nanmean(R_med)),
        "T_mean": float(np.nanmean(T_med)),
        "eta_k": eta_k.tolist(),
        "eta_mean": float(np.nanmean(eta_k)),
        "z_vox_mean": z_mean,
        "z_vox_sd": z_sd,
        "z_vox_skew": z_skew,
    }


def compute_fixed_point_discrepancy(
    s_eval: np.ndarray,
    s_bar: np.ndarray,
    mask_train: np.ndarray,
) -> Dict[str, float]:
    """Compute endpoint independent-chain fixed-point discrepancy D_fp(s_bar) (§6.3.2)."""
    diff = np.asarray(s_eval, dtype=np.float64)[mask_train] - np.asarray(s_bar, dtype=np.float64)[
        mask_train
    ]
    # Clip exponent guard only for reporting if extreme overflow occurs
    safe_diff = np.clip(diff, -500.0, 500.0)
    breg = np.expm1(safe_diff) - diff
    return {
        "D_fp": float(np.mean(breg)),
        "med_abs_s_diff": float(np.median(np.abs(diff))),
    }


def compute_chain_rhat_ess(
    phys_chains: np.ndarray,
    band5_chains: np.ndarray,
    is_b2: bool = False,
) -> Dict[str, Any]:
    """Compute split-Rhat and ESS on global params and 5 Fourier P(k) bandpowers (§6.3.4).

    Inputs have shape `(n_chains, n_draws_per_chain, dim)`.
    """
    names = GLOBAL_PARAM_NAMES_B2 if is_b2 else GLOBAL_PARAM_NAMES
    p_arr = np.asarray(phys_chains, dtype=np.float64)
    b_arr = np.asarray(band5_chains, dtype=np.float64)

    rhat_global: Dict[str, float] = {}
    ess_global: Dict[str, float] = {}
    has_enough = p_arr.shape[1] >= 4
    for i, name in enumerate(names):
        ch = p_arr[:, :, i]
        rhat_global[name] = float(split_gelman_rubin(ch)) if has_enough else float("nan")
        ess_global[name] = float(effective_sample_size(ch)) if has_enough else float("nan")

    rhat_pk: List[float] = []
    ess_pk: List[float] = []
    for b in range(b_arr.shape[2]):
        ch = b_arr[:, :, b]
        valid = has_enough and bool(np.all(np.isfinite(ch)))
        rhat_pk.append(float(split_gelman_rubin(ch)) if valid else float("nan"))
        ess_pk.append(float(effective_sample_size(ch)) if valid else float("nan"))

    all_rhats = list(rhat_global.values()) + rhat_pk
    all_ess = list(ess_global.values()) + ess_pk
    return {
        "rhat_global": rhat_global,
        "ess_global": ess_global,
        "rhat_pk_band5": rhat_pk,
        "ess_pk_band5": ess_pk,
        "max_rhat": float(np.nanmax(all_rhats)),
        "min_ess": float(np.nanmin(all_ess)),
        "median_ess": float(np.nanmedian(all_ess)),
    }
