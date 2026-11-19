"""Non-neural static RESOLVE sky forward model (k = 2,304) and batched float64 likelihoods (§2, §4)."""

from __future__ import annotations

import math
from typing import Tuple

import pro_efp.config  # noqa: F401 - enforce float64 and non-preallocating GPU allocator
import jax
import jax.numpy as jnp
import numpy as np

from pro_efp.sgra.data import SgrADataset

assert jnp.zeros(1).dtype == jnp.float64, "Pure float64 precision is mandatory (§2.1)."

GRID_N = 48
DIM_K = GRID_N * GRID_N  # 2,304
LOG_2PI = math.log(2.0 * math.pi)
PRIOR_LOG_NORM = -0.5 * float(DIM_K) * LOG_2PI


class SgrAResolveModel:
    """Static 48x48 RESOLVE correlated sky model with L2-resident real-stacked Fourier matrices."""

    def __init__(
        self,
        dataset: SgrADataset,
        lam: float | None = None,
        unit_flux: bool | None = None,
    ):
        self.dataset = dataset
        self.k = DIM_K
        self.grid_n = GRID_N
        self.n_train = int(dataset.n_train)
        self.n_test = int(dataset.n_test)
        self.unit_flux = bool(dataset.unit_flux if unit_flux is None else unit_flux)
        self.F0 = 1.0 if self.unit_flux else float(dataset.F0)
        self.lam = float(0.25 * self.n_train if (lam is None and self.unit_flux) else (0.5 * self.n_train if lam is None else lam))

        # §4.1 Sky grid: 48 x 48 over FOV = 120 uas (Delta_alpha = 2.5 uas in radians)
        uas_to_rad = math.pi / (180.0 * 3600.0 * 1e6)
        self.fov_rad = 120.0 * uas_to_rad
        self.d_alpha_rad = 2.5 * uas_to_rad

        idx = np.arange(GRID_N, dtype=np.float64)
        self.alpha_p = -(idx - 23.5) * self.d_alpha_rad  # East (+RA), radians
        self.beta_q = (idx - 23.5) * self.d_alpha_rad    # North (+Dec), radians
        self.alpha_uas = -(idx - 23.5) * 2.5
        self.beta_uas = (idx - 23.5) * 2.5

        alpha_grid, beta_grid = np.meshgrid(self.alpha_p, self.beta_q, indexing="ij")
        r_grid = np.hypot(alpha_grid, beta_grid)
        log_w_fov = -0.5 * ((r_grid / (45.0 * uas_to_rad)) ** 4)
        w_fov = np.exp(log_w_fov)

        # §2.3 & §4.1 Separable 48x48 symmetric orthogonal 1D discrete Hartley transform W_1d
        pm = np.outer(idx, idx)
        w_1d = (
            np.cos(2.0 * math.pi * pm / float(GRID_N))
            + np.sin(2.0 * math.pi * pm / float(GRID_N))
        ) / math.sqrt(float(GRID_N))

        # Fixed power-law harmonic smoothing spectrum T_spec
        m_tilde = np.minimum(idx, float(GRID_N) - idx)
        mx, my = np.meshgrid(m_tilde, m_tilde, indexing="ij")
        nu_mn = np.hypot(mx, my) / self.fov_rad
        nu_0 = 1.0 / (25.0 * uas_to_rad)
        alpha_slope = 4.0
        sigma_fluct = 1.5
        self.sigma_fluct = sigma_fluct

        raw_spec = np.power(1.0 + np.square(nu_mn / nu_0), -alpha_slope / 4.0)
        raw_spec[0, 0] = 0.0
        # c_norm normalizes (1/2304) sum_{(mx,my)!=(0,0)} T_spec(mx,my)^2 = sigma_fluct^2
        c_norm = math.sqrt(float(DIM_K) / float(np.sum(np.square(raw_spec))))
        t_spec = sigma_fluct * raw_spec * c_norm
        t_spec[0, 0] = 0.6

        # Positive windowed sky image prefactor (§4.1 Eq. 101, used when unit_flux=False)
        denom_flux = float(np.sum(w_fov) * math.exp(0.5 * sigma_fluct * sigma_fluct))
        scale_w = (self.F0 / denom_flux) * w_fov

        self.W_1d = jnp.asarray(w_1d, dtype=jnp.float64)
        self.T_spec = jnp.asarray(t_spec, dtype=jnp.float64)
        self.w_fov = jnp.asarray(w_fov, dtype=jnp.float64)
        self.log_w_fov = jnp.asarray(log_w_fov, dtype=jnp.float64)
        self.scale_w = jnp.asarray(scale_w, dtype=jnp.float64)

        # §2.2 Contiguous float64 real-stacked Fourier matrices F_cat_train and F_cat_test
        alpha_flat = alpha_grid.reshape(1, DIM_K)
        beta_flat = beta_grid.reshape(1, DIM_K)

        def _make_f_cat(uv_uniq: np.ndarray) -> Tuple[jnp.ndarray, jnp.ndarray, int]:
            n_u = int(uv_uniq.shape[0])
            phase = -2.0 * math.pi * (
                uv_uniq[:, 0:1] * alpha_flat + uv_uniq[:, 1:2] * beta_flat
            )
            f_cat_np = np.ascontiguousarray(
                np.vstack([np.cos(phase), np.sin(phase)]), dtype=np.float64
            )  # (2 * n_u, 2304)
            f_cat_t_np = np.ascontiguousarray(f_cat_np.T, dtype=np.float64)  # (2304, 2 * n_u)
            return jnp.asarray(f_cat_np), jnp.asarray(f_cat_t_np), n_u

        self.F_cat_train, self.F_cat_train_T, self.n_uniq_train = _make_f_cat(
            dataset.uv_uniq_train
        )
        self.F_cat_test, self.F_cat_test_T, self.n_uniq_test = _make_f_cat(
            dataset.uv_uniq_test
        )
        self.f_cat_train_bytes = int(self.F_cat_train.nbytes)

        # Regularization floor constants (§4.2)
        self.amp_eps_sq = float((1e-8 * self.F0) ** 2)
        self.cp_eps_sq = float((1e-18 * (self.F0 ** 3)) ** 2)

        # Device arrays for train observations
        self.n_amp_train = int(dataset.train_amp_obs.shape[0])
        self.n_cp_train = int(dataset.train_cp_psi.shape[0])
        self.tr_amp_idx = jnp.asarray(dataset.train_amp_uv_idx, dtype=jnp.int32)
        self.tr_amp_obs = jnp.asarray(dataset.train_amp_obs, dtype=jnp.float64)
        self.tr_amp_inv_sig2 = jnp.asarray(
            1.0 / np.square(dataset.train_amp_sigma), dtype=jnp.float64
        )
        self.tr_amp_log_norm = jnp.asarray(
            -0.5 * np.log(2.0 * math.pi * np.square(dataset.train_amp_sigma)),
            dtype=jnp.float64,
        )

        self.tr_cp_i1 = jnp.asarray(dataset.train_cp_idx1, dtype=jnp.int32)
        self.tr_cp_s1 = jnp.asarray(dataset.train_cp_sgn1, dtype=jnp.float64)
        self.tr_cp_i2 = jnp.asarray(dataset.train_cp_idx2, dtype=jnp.int32)
        self.tr_cp_s2 = jnp.asarray(dataset.train_cp_sgn2, dtype=jnp.float64)
        self.tr_cp_i3 = jnp.asarray(dataset.train_cp_idx3, dtype=jnp.int32)
        self.tr_cp_s3 = jnp.asarray(dataset.train_cp_sgn3, dtype=jnp.float64)
        self.tr_cp_cos_psi = jnp.asarray(np.cos(dataset.train_cp_psi), dtype=jnp.float64)
        self.tr_cp_sin_psi = jnp.asarray(np.sin(dataset.train_cp_psi), dtype=jnp.float64)
        self.tr_cp_kappa = jnp.asarray(dataset.train_cp_kappa, dtype=jnp.float64)
        tr_kap_j = self.tr_cp_kappa
        self.tr_cp_norm_const = (
            tr_kap_j + jnp.log(jax.scipy.special.i0e(tr_kap_j)) + LOG_2PI
        )

        # Device arrays for test observations
        self.n_amp_test = int(dataset.test_amp_obs.shape[0])
        self.n_cp_test = int(dataset.test_cp_psi.shape[0])
        self.te_amp_idx = jnp.asarray(dataset.test_amp_uv_idx, dtype=jnp.int32)
        self.te_amp_obs = jnp.asarray(dataset.test_amp_obs, dtype=jnp.float64)
        self.te_amp_sig = jnp.asarray(dataset.test_amp_sigma, dtype=jnp.float64)
        self.te_amp_inv_sig2 = jnp.asarray(
            1.0 / np.square(dataset.test_amp_sigma), dtype=jnp.float64
        )
        self.te_amp_log_norm = jnp.asarray(
            -0.5 * np.log(2.0 * math.pi * np.square(dataset.test_amp_sigma)),
            dtype=jnp.float64,
        )

        self.te_cp_i1 = jnp.asarray(dataset.test_cp_idx1, dtype=jnp.int32)
        self.te_cp_s1 = jnp.asarray(dataset.test_cp_sgn1, dtype=jnp.float64)
        self.te_cp_i2 = jnp.asarray(dataset.test_cp_idx2, dtype=jnp.int32)
        self.te_cp_s2 = jnp.asarray(dataset.test_cp_sgn2, dtype=jnp.float64)
        self.te_cp_i3 = jnp.asarray(dataset.test_cp_idx3, dtype=jnp.int32)
        self.te_cp_s3 = jnp.asarray(dataset.test_cp_sgn3, dtype=jnp.float64)
        self.te_cp_cos_psi = jnp.asarray(np.cos(dataset.test_cp_psi), dtype=jnp.float64)
        self.te_cp_sin_psi = jnp.asarray(np.sin(dataset.test_cp_psi), dtype=jnp.float64)
        self.te_cp_kappa = jnp.asarray(dataset.test_cp_kappa, dtype=jnp.float64)
        te_kap_j = self.te_cp_kappa
        self.te_cp_norm_const = (
            te_kap_j + jnp.log(jax.scipy.special.i0e(te_kap_j)) + LOG_2PI
        )

        # Follow-Up v2 / M3 device arrays (base variances and baseline lengths in Glambda)
        self.tr_amp_base_var = jnp.asarray(np.square(dataset.train_amp_sigma), dtype=jnp.float64)
        self.te_amp_base_var = jnp.asarray(np.square(dataset.test_amp_sigma), dtype=jnp.float64)
        self.tr_cp_base_var = jnp.asarray(np.square(dataset.train_cp_sigma), dtype=jnp.float64)
        self.te_cp_base_var = jnp.asarray(np.square(dataset.test_cp_sigma), dtype=jnp.float64)

        tr_uv_amp = dataset.uv_uniq_train[dataset.train_amp_uv_idx]
        te_uv_amp = dataset.uv_uniq_test[dataset.test_amp_uv_idx]
        self.tr_amp_uvdist_gl = jnp.asarray(
            dataset.train_amp_uvdist_gl
            if dataset.train_amp_uvdist_gl is not None
            else np.hypot(tr_uv_amp[:, 0], tr_uv_amp[:, 1]) / 1e9,
            dtype=jnp.float64,
        )
        self.te_amp_uvdist_gl = jnp.asarray(
            dataset.test_amp_uvdist_gl
            if dataset.test_amp_uvdist_gl is not None
            else np.hypot(te_uv_amp[:, 0], te_uv_amp[:, 1]) / 1e9,
            dtype=jnp.float64,
        )
        self.tr_cp_leg_amp = (
            jnp.asarray(dataset.train_cp_leg_amp, dtype=jnp.float64)
            if dataset.train_cp_leg_amp is not None
            else None
        )
        self.te_cp_leg_amp = (
            jnp.asarray(dataset.test_cp_leg_amp, dtype=jnp.float64)
            if dataset.test_cp_leg_amp is not None
            else None
        )
        self.tr_cp_leg_uvdist_gl = (
            jnp.asarray(dataset.train_cp_leg_uvdist_gl, dtype=jnp.float64)
            if dataset.train_cp_leg_uvdist_gl is not None
            else None
        )
        self.te_cp_leg_uvdist_gl = (
            jnp.asarray(dataset.test_cp_leg_uvdist_gl, dtype=jnp.float64)
            if dataset.test_cp_leg_uvdist_gl is not None
            else None
        )

    def with_lambda(self, new_lam: float) -> "SgrAResolveModel":
        return SgrAResolveModel(self.dataset, lam=float(new_lam), unit_flux=self.unit_flux)

    # ------------------------------------------------------------------
    # Batched forward passes (pure real float64 cuBLAS dgemm)
    # ------------------------------------------------------------------

    def sky_images_batch(self, xi_batch: jnp.ndarray) -> jnp.ndarray:
        """Map latent batch (B, 2304) -> positive sky images (B, 48, 48).

        When `unit_flux=True`, normalizes via spatial softmax so sum_{p,q} I_{p,q} == 1.0
        (and thus zero-baseline visibility |V(0, 0)| == 1.0 to machine precision).
        """
        bsz = xi_batch.shape[0]
        xi_2d = self.T_spec[None, :, :] * xi_batch.reshape(bsz, GRID_N, GRID_N)
        # Right multiply by W_1d^T = W_1d via single (B*48, 48) @ (48, 48) dgemm
        tmp = jnp.matmul(
            xi_2d.reshape(bsz * GRID_N, GRID_N),
            self.W_1d,
            precision=jax.lax.Precision.HIGHEST,
        ).reshape(bsz, GRID_N, GRID_N)
        # Left multiply by W_1d via transpose + single (B*48, 48) @ (48, 48) dgemm
        tmp_t = jnp.swapaxes(tmp, 1, 2).reshape(bsz * GRID_N, GRID_N)
        field_t = jnp.matmul(
            tmp_t,
            self.W_1d,
            precision=jax.lax.Precision.HIGHEST,
        ).reshape(bsz, GRID_N, GRID_N)
        field = jnp.swapaxes(field_t, 1, 2)
        if self.unit_flux:
            log_raw = (self.log_w_fov[None, :, :] + field).reshape(bsz, DIM_K)
            return jax.nn.softmax(log_raw, axis=1).reshape(bsz, GRID_N, GRID_N)
        return self.scale_w[None, :, :] * jnp.exp(field)

    def zero_baseline_visibility_batch(self, xi_batch: jnp.ndarray) -> jnp.ndarray:
        """Compute V(u=0, v=0) = sum_{p,q} I_{p,q}(xi) for batch (B, 2304)."""
        return jnp.sum(self.sky_images_batch(xi_batch), axis=(1, 2))

    def _ell_from_sky_flat(
        self,
        img_flat: jnp.ndarray,
        f_cat_t: jnp.ndarray,
        n_uniq: int,
        amp_idx: jnp.ndarray,
        amp_obs: jnp.ndarray,
        amp_inv_sig2: jnp.ndarray,
        amp_log_norm: jnp.ndarray,
        cp_i1: jnp.ndarray,
        cp_s1: jnp.ndarray,
        cp_i2: jnp.ndarray,
        cp_s2: jnp.ndarray,
        cp_i3: jnp.ndarray,
        cp_s3: jnp.ndarray,
        cp_cos_psi: jnp.ndarray,
        cp_sin_psi: jnp.ndarray,
        cp_kappa: jnp.ndarray,
        cp_norm_const: jnp.ndarray,
    ) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
        """Compute per-observation log-likelihoods (B, n_obs), model amps (B, n_amp), and cos_diff (B, n_cp)."""
        vis_cat = jnp.matmul(
            img_flat, f_cat_t, precision=jax.lax.Precision.HIGHEST
        )  # (B, 2 * n_uniq)
        vr = vis_cat[:, :n_uniq]
        vi = vis_cat[:, n_uniq:]

        # 1. Visibility amplitudes
        va_r = vr[:, amp_idx]
        va_i = vi[:, amp_idx]
        mod_amp = jnp.sqrt(va_r * va_r + va_i * va_i + self.amp_eps_sq)
        diff_amp = amp_obs[None, :] - mod_amp
        ell_amp = amp_log_norm[None, :] - 0.5 * (diff_amp * diff_amp) * amp_inv_sig2[None, :]

        # 2. Closure phases (pure real float64 bispectrum algebra)
        x1 = vr[:, cp_i1]
        y1 = vi[:, cp_i1] * cp_s1[None, :]
        x2 = vr[:, cp_i2]
        y2 = vi[:, cp_i2] * cp_s2[None, :]
        x3 = vr[:, cp_i3]
        y3 = vi[:, cp_i3] * cp_s3[None, :]

        x12 = x1 * x2 - y1 * y2
        y12 = x1 * y2 + y1 * x2
        b_re = x12 * x3 - y12 * y3
        b_im = x12 * y3 + y12 * x3

        rot_re = b_re * cp_cos_psi[None, :] + b_im * cp_sin_psi[None, :]
        b_abs = jnp.sqrt(b_re * b_re + b_im * b_im + self.cp_eps_sq)
        cos_diff = rot_re / b_abs
        ell_cp = cp_kappa[None, :] * cos_diff - cp_norm_const[None, :]

        ell = jnp.concatenate([ell_amp, ell_cp], axis=1)
        return ell, mod_amp, cos_diff

    def ell_train_batch(self, xi_batch: jnp.ndarray) -> jnp.ndarray:
        """Compute training log-likelihood matrix (B, n_train) for latent batch (B, 2304)."""
        img_flat = self.sky_images_batch(xi_batch).reshape(xi_batch.shape[0], DIM_K)
        ell, _, _ = self._ell_from_sky_flat(
            img_flat,
            self.F_cat_train_T,
            self.n_uniq_train,
            self.tr_amp_idx,
            self.tr_amp_obs,
            self.tr_amp_inv_sig2,
            self.tr_amp_log_norm,
            self.tr_cp_i1,
            self.tr_cp_s1,
            self.tr_cp_i2,
            self.tr_cp_s2,
            self.tr_cp_i3,
            self.tr_cp_s3,
            self.tr_cp_cos_psi,
            self.tr_cp_sin_psi,
            self.tr_cp_kappa,
            self.tr_cp_norm_const,
        )
        return ell

    def ell_test_and_amps_batch(self, xi_batch: jnp.ndarray) -> Tuple[jnp.ndarray, jnp.ndarray]:
        """Compute held-out test log-likelihoods (B, n_test) and model test amps (B, n_amp_test)."""
        img_flat = self.sky_images_batch(xi_batch).reshape(xi_batch.shape[0], DIM_K)
        ell_te, mod_amp_te, _ = self._ell_from_sky_flat(
            img_flat,
            self.F_cat_test_T,
            self.n_uniq_test,
            self.te_amp_idx,
            self.te_amp_obs,
            self.te_amp_inv_sig2,
            self.te_amp_log_norm,
            self.te_cp_i1,
            self.te_cp_s1,
            self.te_cp_i2,
            self.te_cp_s2,
            self.te_cp_i3,
            self.te_cp_s3,
            self.te_cp_cos_psi,
            self.te_cp_sin_psi,
            self.te_cp_kappa,
            self.te_cp_norm_const,
        )
        return ell_te, mod_amp_te

    def train_chi2_single(self, xi: jnp.ndarray) -> Tuple[float, float, float]:
        """Return (reduced_chi2_total, reduced_chi2_amp, reduced_chi2_cp) on D_train for single xi (2304,)."""
        img_flat = self.sky_images_batch(xi[None, :]).reshape(1, DIM_K)
        _, mod_amp, cos_diff = self._ell_from_sky_flat(
            img_flat,
            self.F_cat_train_T,
            self.n_uniq_train,
            self.tr_amp_idx,
            self.tr_amp_obs,
            self.tr_amp_inv_sig2,
            self.tr_amp_log_norm,
            self.tr_cp_i1,
            self.tr_cp_s1,
            self.tr_cp_i2,
            self.tr_cp_s2,
            self.tr_cp_i3,
            self.tr_cp_s3,
            self.tr_cp_cos_psi,
            self.tr_cp_sin_psi,
            self.tr_cp_kappa,
            self.tr_cp_norm_const,
        )
        chi2_amp = float(
            jnp.sum(jnp.square(self.tr_amp_obs - mod_amp[0]) * self.tr_amp_inv_sig2)
        )
        chi2_cp = float(jnp.sum(2.0 * self.tr_cp_kappa * (1.0 - cos_diff[0])))
        red_total = (chi2_amp + chi2_cp) / float(self.n_train)
        return (
            red_total,
            chi2_amp / float(self.n_amp_train),
            chi2_cp / float(self.n_cp_train),
        )

    def ell_train_analytical_max(self) -> np.ndarray:
        """Return exact analytical per-observation log-likelihood maxima ell_{i,max} (n_train,)."""
        amp_max = np.asarray(self.tr_amp_log_norm, dtype=np.float64)
        cp_max = np.asarray(self.tr_cp_kappa - self.tr_cp_norm_const, dtype=np.float64)
        return np.concatenate([amp_max, cp_max], axis=0)

    def observables_and_cosdiff_batch(
        self, xi_batch: jnp.ndarray, split: str = "train"
    ) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
        """Compute model visibility amplitudes (B, n_amp), closure phases (B, n_cp),
        and softened cos(psi_model - psi_obs) (B, n_cp).
        """
        img_flat = self.sky_images_batch(xi_batch).reshape(xi_batch.shape[0], DIM_K)
        if split == "train":
            f_cat_t = self.F_cat_train_T
            n_u = self.n_uniq_train
            amp_idx = self.tr_amp_idx
            i1, s1 = self.tr_cp_i1, self.tr_cp_s1
            i2, s2 = self.tr_cp_i2, self.tr_cp_s2
            i3, s3 = self.tr_cp_i3, self.tr_cp_s3
            cos_psi, sin_psi = self.tr_cp_cos_psi, self.tr_cp_sin_psi
        elif split == "test":
            f_cat_t = self.F_cat_test_T
            n_u = self.n_uniq_test
            amp_idx = self.te_amp_idx
            i1, s1 = self.te_cp_i1, self.te_cp_s1
            i2, s2 = self.te_cp_i2, self.te_cp_s2
            i3, s3 = self.te_cp_i3, self.te_cp_s3
            cos_psi, sin_psi = self.te_cp_cos_psi, self.te_cp_sin_psi
        else:
            raise ValueError(f"Unknown split: {split}")

        vis_cat = jnp.matmul(img_flat, f_cat_t, precision=jax.lax.Precision.HIGHEST)
        vr = vis_cat[:, :n_u]
        vi = vis_cat[:, n_u:]
        va_r = vr[:, amp_idx]
        va_i = vi[:, amp_idx]
        mod_amp = jnp.sqrt(va_r * va_r + va_i * va_i + self.amp_eps_sq)

        x1, y1 = vr[:, i1], vi[:, i1] * s1[None, :]
        x2, y2 = vr[:, i2], vi[:, i2] * s2[None, :]
        x3, y3 = vr[:, i3], vi[:, i3] * s3[None, :]
        x12 = x1 * x2 - y1 * y2
        y12 = x1 * y2 + y1 * x2
        b_re = x12 * x3 - y12 * y3
        b_im = x12 * y3 + y12 * x3
        mod_cp = jnp.arctan2(b_im, b_re)
        rot_re = b_re * cos_psi[None, :] + b_im * sin_psi[None, :]
        b_abs = jnp.sqrt(b_re * b_re + b_im * b_im + self.cp_eps_sq)
        cos_diff = rot_re / b_abs
        return mod_amp, mod_cp, cos_diff

    def observables_batch(
        self, xi_batch: jnp.ndarray, split: str = "train"
    ) -> Tuple[jnp.ndarray, jnp.ndarray]:
        """Compute model visibility amplitudes (B, n_amp) and model closure phases (B, n_cp) in rad."""
        mod_amp, mod_cp, _ = self.observables_and_cosdiff_batch(xi_batch, split=split)
        return mod_amp, mod_cp

    # ------------------------------------------------------------------
    # Zero-redundant-pass tilt potential & gradient primitives (§2.4, §5.1)
    # ------------------------------------------------------------------

    def U_s_and_grad_batch(
        self, xi_batch: jnp.ndarray, s: jnp.ndarray, lam: float | jnp.ndarray | None = None
    ) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
        """Compute U_s(xi) (B,), grad_xi U_s(xi) (B, 2304), and ell_train (B, n_train) in ONE pass.

        U_s(xi) = -(lam / n_train) sum_{i=1}^{n_train} exp(ell_i(xi) - s_i).
        """
        lam_val = self.lam if lam is None else lam
        c_weight = jnp.asarray(lam_val, dtype=jnp.float64) / float(self.n_train)

        def _sum_u(x_b: jnp.ndarray):
            ell = self.ell_train_batch(x_b)
            u_vec = -c_weight * jnp.sum(jnp.exp(ell - s[None, :]), axis=1)
            return jnp.sum(u_vec), (u_vec, ell)

        (_, (u_vec, ell_mat)), grad_u = jax.value_and_grad(_sum_u, has_aux=True)(xi_batch)
        return u_vec, grad_u, ell_mat

    def U_s_minibatch_and_grad_batch(
        self,
        xi_batch: jnp.ndarray,
        s: jnp.ndarray,
        batch_idx: jnp.ndarray,
        lam: float | jnp.ndarray | None = None,
    ) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
        """Compute unbiased minibatch tilt potential U_{s,C}(xi) (B,), grad_xi U_{s,C}(xi) (B, 2304),
        and minibatch log-likelihoods ell[:, C] (B, c) for batch_idx of size c (§6.5).
        """
        lam_val = self.lam if lam is None else lam
        c_size = int(batch_idx.shape[0])
        c_weight = jnp.asarray(lam_val, dtype=jnp.float64) / float(c_size)
        s_sub = s[batch_idx]

        def _sum_u_mb(x_b: jnp.ndarray):
            ell_full = self.ell_train_batch(x_b)
            ell_sub = ell_full[:, batch_idx]
            u_vec = -c_weight * jnp.sum(jnp.exp(ell_sub - s_sub[None, :]), axis=1)
            return jnp.sum(u_vec), (u_vec, ell_sub)

        (_, (u_vec, ell_sub)), grad_u = jax.value_and_grad(_sum_u_mb, has_aux=True)(xi_batch)
        return u_vec, grad_u, ell_sub

    def bayes_data_pot_and_grad_batch(
        self, xi_batch: jnp.ndarray, beta_bayes: float | jnp.ndarray
    ) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
        """Compute Bayesian data potential U_Bayes(xi) = -beta_bayes * sum_i ell_i(xi) (B,),
        its gradient (B, 2304), and ell_train (B, n_train) in ONE pass.
        Note: beta_bayes = lam / n_train for Matched-Bayes, and beta_bayes = 1.0 for Original-Bayes.
        """
        beta_b = jnp.asarray(beta_bayes, dtype=jnp.float64)

        def _sum_u_bayes(x_b: jnp.ndarray):
            ell = self.ell_train_batch(x_b)
            u_vec = -beta_b * jnp.sum(ell, axis=1)
            return jnp.sum(u_vec), (u_vec, ell)

        (_, (u_vec, ell_mat)), grad_u = jax.value_and_grad(_sum_u_bayes, has_aux=True)(
            xi_batch
        )
        return u_vec, grad_u, ell_mat
