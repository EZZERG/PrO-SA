"""Unconstrained parameterization, priors, synthetic datasets, potentials, and Kaiser preconditioning.

Implements Sections 2.2, 3.1, 3.2, 4.1-4.3, and 5.1 of the experiment specification with:
  - Strict `float32` forward physics / `float64` duals & log-likelihood reductions (Rule 4).
  - Strict train/val/test separation (`TrainingView` never receives `y` on `mask_test`).
  - Exact Fourier--Kaiser preconditioning leaving prior Pi(q) invariant.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, NamedTuple, Optional, Tuple

import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
from scipy.special import ndtr

from pro_efp.field_level.physics import (
    A_OBS_DEFAULT,
    CosmologyTable,
    DX_MPC_H,
    MeshGrid,
    OMEGA_M_HIGH,
    OMEGA_M_LOW,
    SIGMA_NOMINAL,
    build_mesh_grid,
    build_or_load_cosmology_table,
    eval_cosmology_f32,
    forward_1lpt_f32,
    forward_pm5_f32,
    lin_power_mesh_sqrt_f32,
)

LOG_2PI: float = math.log(2.0 * math.pi)

# Prior hyperparameters (§2.2)
MU_OM: float = 0.3111
SD_OM: float = 0.5
Z_OM: float = float(ndtr((OMEGA_M_HIGH - MU_OM) / SD_OM) - ndtr((OMEGA_M_LOW - MU_OM) / SD_OM))
LOG_NORM_OM: float = math.log(math.sqrt(2.0 * math.pi) * SD_OM * Z_OM)
LOG_SPAN_OM: float = math.log(OMEGA_M_HIGH - OMEGA_M_LOW)

MU_S8: float = 0.8102
SD_S8: float = 0.5
Z_S8: float = float(1.0 - ndtr(-MU_S8 / SD_S8))
LOG_NORM_S8: float = math.log(math.sqrt(2.0 * math.pi) * SD_S8 * Z_S8)

MU_B1: float = 1.0
SD_B1: float = 0.5
SD_B_HIGHER: float = 2.0  # b2, bs2, bn2

Z_SIG_EPS: float = float(1.0 - ndtr(-0.4))

# Ground-truth & fiducial physical parameters (§2.2, §5.1)
TRUTH_PHYS: Dict[str, float] = {
    "Omega_m": 0.30,
    "sigma8": 0.80,
    "b1": 1.0,
    "b2": 0.0,
    "bs2": 0.0,
    "bn2": 0.0,
}
FIDUCIAL_PHYS: Dict[str, float] = {
    "Omega_m": 0.3111,
    "sigma8": 0.8102,
    "b1": 1.0,
    "b2": 0.0,
    "bs2": 0.0,
    "bn2": 0.0,
}
GLOBAL_PARAM_NAMES: Tuple[str, ...] = ("Omega_m", "sigma8", "b1", "b2", "bs2", "bn2")
GLOBAL_PARAM_NAMES_B2: Tuple[str, ...] = ("Omega_m", "sigma8", "b1", "b2", "bs2", "bn2", "sigma_eps")

# Initial unconstrained fiducial scales for B1/B2 warmup before empirical variance adaptation
FIDUCIAL_U_SCALES_6: np.ndarray = np.array([0.12, 0.05, 0.05, 0.05, 0.10, 0.25], dtype=np.float64)
FIDUCIAL_U_SCALES_7: np.ndarray = np.array(
    [0.12, 0.05, 0.05, 0.05, 0.10, 0.25, 0.05], dtype=np.float64
)


class ParamState(NamedTuple):
    """Unconstrained state q = (u_glob, xi) with float64 global coords and float32 field."""

    u_glob: jnp.ndarray  # (6,) for B1/P or (7,) for B2, float64
    xi: jnp.ndarray      # (M, M, M) float32


# ---------------------------------------------------------------------------
# Unconstrained Coordinate Bijections & Exact Log-Priors (§2.2)
# ---------------------------------------------------------------------------


def u_to_omega_m(u_om: jnp.ndarray) -> jnp.ndarray:
    return OMEGA_M_LOW + (OMEGA_M_HIGH - OMEGA_M_LOW) * jax.nn.sigmoid(u_om)


def omega_m_to_u(omega_m: float) -> float:
    p = (float(omega_m) - OMEGA_M_LOW) / (OMEGA_M_HIGH - OMEGA_M_LOW)
    p = min(max(p, 1e-12), 1.0 - 1e-12)
    return math.log(p / (1.0 - p))


def u_to_sigma8(u_s8: jnp.ndarray) -> jnp.ndarray:
    return jax.nn.softplus(u_s8)


def sigma8_to_u(sigma8: float) -> float:
    s8 = max(float(sigma8), 1e-12)
    if s8 > 30.0:
        return s8
    return math.log(math.expm1(s8))


def u_to_sigma_eps(u_sig: jnp.ndarray, sigma: float = SIGMA_NOMINAL) -> jnp.ndarray:
    return 0.8 * sigma + sigma * jax.nn.softplus(u_sig)


def sigma_eps_to_u(sigma_eps: float, sigma: float = SIGMA_NOMINAL) -> float:
    y = max((float(sigma_eps) - 0.8 * sigma) / sigma, 1e-12)
    if y > 30.0:
        return y
    return math.log(math.expm1(y))


def physical_to_u_glob(
    phys: Dict[str, float],
    include_sigma_eps: bool = False,
    sigma_eps: float = SIGMA_NOMINAL,
    sigma: float = SIGMA_NOMINAL,
) -> np.ndarray:
    arr = [
        omega_m_to_u(phys["Omega_m"]),
        sigma8_to_u(phys["sigma8"]),
        float(phys["b1"]),
        float(phys["b2"]),
        float(phys["bs2"]),
        float(phys["bn2"]),
    ]
    if include_sigma_eps:
        arr.append(sigma_eps_to_u(sigma_eps, sigma=sigma))
    return np.asarray(arr, dtype=np.float64)


def u_glob_to_physical_tuple(
    u_glob: jnp.ndarray,
    sigma: float = SIGMA_NOMINAL,
) -> Tuple[jnp.ndarray, ...]:
    """Convert u_glob (6,) or (7,) to physical parameters (float64)."""
    u = jnp.asarray(u_glob, dtype=jnp.float64)
    om = u_to_omega_m(u[0])
    s8 = u_to_sigma8(u[1])
    b1, b2, bs2, bn2 = u[2], u[3], u[4], u[5]
    if u.shape[-1] == 7:
        sig_eps = u_to_sigma_eps(u[6], sigma=sigma)
        return om, s8, b1, b2, bs2, bn2, sig_eps
    return om, s8, b1, b2, bs2, bn2


def u_glob_batch_to_physical_np(
    u_glob_batch: np.ndarray,
    sigma: float = SIGMA_NOMINAL,
) -> np.ndarray:
    """Vectorized numpy conversion of (..., 6|7) unconstrained global params to physical space."""
    u = np.asarray(u_glob_batch, dtype=np.float64)
    out = np.empty_like(u, dtype=np.float64)
    # sigmoid
    sig_om = 1.0 / (1.0 + np.exp(-np.clip(u[..., 0], -500.0, 500.0)))
    out[..., 0] = OMEGA_M_LOW + (OMEGA_M_HIGH - OMEGA_M_LOW) * sig_om
    # softplus
    out[..., 1] = np.logaddexp(0.0, u[..., 1])
    out[..., 2:6] = u[..., 2:6]
    if u.shape[-1] == 7:
        out[..., 6] = 0.8 * sigma + sigma * np.logaddexp(0.0, u[..., 6])
    return out


def log_prior_global_6(u_glob: jnp.ndarray) -> jnp.ndarray:
    """Exact log pi(u_Omega_m, u_sigma8, b1, b2, bs2, bn2) in float64 (§2.2)."""
    u = jnp.asarray(u_glob, dtype=jnp.float64)
    u_om, u_s8, b1, b2, bs2, bn2 = u[0], u[1], u[2], u[3], u[4], u[5]

    om = u_to_omega_m(u_om)
    lp_om = (
        -0.5 * ((om - MU_OM) / SD_OM) ** 2
        - LOG_NORM_OM
        + LOG_SPAN_OM
        + jax.nn.log_sigmoid(u_om)
        + jax.nn.log_sigmoid(-u_om)
    )

    s8 = u_to_sigma8(u_s8)
    lp_s8 = -0.5 * ((s8 - MU_S8) / SD_S8) ** 2 - LOG_NORM_S8 + jax.nn.log_sigmoid(u_s8)

    lp_b1 = -0.5 * ((b1 - MU_B1) / SD_B1) ** 2 - 0.5 * LOG_2PI - math.log(SD_B1)
    lp_bh = (
        -0.5 * ((b2 / SD_B_HIGHER) ** 2 + (bs2 / SD_B_HIGHER) ** 2 + (bn2 / SD_B_HIGHER) ** 2)
        - 1.5 * LOG_2PI
        - 3.0 * math.log(SD_B_HIGHER)
    )
    return lp_om + lp_s8 + lp_b1 + lp_bh


def log_prior_sigma_eps(u_sig: jnp.ndarray, sigma: float = SIGMA_NOMINAL) -> jnp.ndarray:
    """Exact log pi(u_sigma_eps) for B2 in float64 (§2.2)."""
    u = jnp.asarray(u_sig, dtype=jnp.float64)
    sig_eps = u_to_sigma_eps(u, sigma=sigma)
    sd = 0.5 * sigma
    log_norm = math.log(math.sqrt(2.0 * math.pi) * sd * Z_SIG_EPS)
    return (
        -0.5 * ((sig_eps - sigma) / sd) ** 2
        - log_norm
        + math.log(sigma)
        + jax.nn.log_sigmoid(u)
    )


def log_prior_field(xi: jnp.ndarray) -> jnp.ndarray:
    """Exact log pi_field(xi) = -0.5 * sum(xi^2) - 0.5 * M^3 * log(2*pi) in float64."""
    n_vox = float(xi.size)
    xi64 = xi.astype(jnp.float64)
    return -0.5 * jnp.sum(xi64 * xi64) - 0.5 * n_vox * LOG_2PI


def log_prior_b1_p(u_glob: jnp.ndarray, xi: jnp.ndarray) -> jnp.ndarray:
    return log_prior_global_6(u_glob) + log_prior_field(xi)


def log_prior_b2(u_glob7: jnp.ndarray, xi: jnp.ndarray, sigma: float = SIGMA_NOMINAL) -> jnp.ndarray:
    return (
        log_prior_global_6(u_glob7[:6])
        + log_prior_sigma_eps(u_glob7[6], sigma=sigma)
        + log_prior_field(xi)
    )


# ---------------------------------------------------------------------------
# Masks & Synthetic Data Generation (§3.1, §3.2)
# ---------------------------------------------------------------------------


def build_voxel_masks(
    M: int,
    mask_type: str,
    seed: int = 0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Partition M^3 voxels into disjoint (mask_train, mask_val, mask_test) boolean arrays (§3.2)."""
    M = int(M)
    n_total = M**3
    rng = np.random.default_rng(30_000 + int(seed) * 97 + M)

    if mask_type == "Mask-Random":
        perm = rng.permutation(n_total)
        n_train = int(round(0.75 * n_total))
        n_val = int(round(0.05 * n_total))
        mask_train = np.zeros(n_total, dtype=bool)
        mask_val = np.zeros(n_total, dtype=bool)
        mask_test = np.zeros(n_total, dtype=bool)
        mask_train[perm[:n_train]] = True
        mask_val[perm[n_train : n_train + n_val]] = True
        mask_test[perm[n_train + n_val :]] = True
        return (
            mask_train.reshape((M, M, M)),
            mask_val.reshape((M, M, M)),
            mask_test.reshape((M, M, M)),
        )

    if mask_type == "Mask-Block":
        if M < 8 or M % 8 != 0:
            raise ValueError(f"Mask-Block requires M divisible by 8, got M={M}")
        side = M // 8
        half_lo = side // 2
        half_hi = side - half_lo
        centers = (M // 4, 3 * M // 4)
        mask_test = np.zeros((M, M, M), dtype=bool)
        for cx in centers:
            for cy in centers:
                for cz in centers:
                    mask_test[
                        cx - half_lo : cx + half_hi,
                        cy - half_lo : cy + half_hi,
                        cz - half_lo : cz + half_hi,
                    ] = True
        rem_idx = np.flatnonzero(~mask_test.reshape(-1))
        perm_rem = rng.permutation(rem_idx)
        n_val = int(round(0.05 * len(rem_idx)))
        mask_val_flat = np.zeros(n_total, dtype=bool)
        mask_train_flat = np.zeros(n_total, dtype=bool)
        mask_val_flat[perm_rem[:n_val]] = True
        mask_train_flat[perm_rem[n_val:]] = True
        return (
            mask_train_flat.reshape((M, M, M)),
            mask_val_flat.reshape((M, M, M)),
            mask_test,
        )

    raise ValueError(f"Unknown mask_type={mask_type!r}; expected 'Mask-Random' or 'Mask-Block'.")


def compute_observable_smoothed_density(
    grid: MeshGrid,
    y_train_masked: np.ndarray,
    mask_train: np.ndarray,
) -> np.ndarray:
    """Compute observable smoothed density using ONLY y * mask_train and mask_train (§6.1.7)."""
    ym = jnp.asarray(y_train_masked, dtype=jnp.float32)
    mt = jnp.asarray(mask_train, dtype=jnp.float32)
    num = jnp.fft.irfftn(jnp.fft.rfftn(ym) * grid.gauss_filter_15)
    den = jnp.fft.irfftn(jnp.fft.rfftn(mt) * grid.gauss_filter_15)
    smooth = num / jnp.maximum(den, jnp.float32(1.0e-3))
    return np.asarray(smooth, dtype=np.float64)


@dataclass(frozen=True)
class TrainingView:
    """Leakage-guarded view passed to all training, warm-start, and EFP functions.

    `y` on `I_test` is strictly zeroed out and never exposed here.
    `y_train_masked` is zeroed on both `I_val` and `I_test` and is the ONLY data entering potentials.
    """

    M: int
    sigma: float
    mask_train: jnp.ndarray          # (M, M, M) bool
    mask_val: jnp.ndarray            # (M, M, M) bool
    y_train_masked: jnp.ndarray      # (M, M, M) float64, zero outside mask_train
    y_train_val_masked: jnp.ndarray  # (M, M, M) float64, zero on mask_test
    n_train: int
    n_val: int
    f_obs: float


@dataclass(frozen=True)
class SyntheticDataset:
    """Complete synthetic cosmology realization + masks + oracle ground-truth quantities."""

    M: int
    scenario: str
    mask_type: str
    seed: int
    sigma: float
    beta_d1: float
    a_obs: float
    xi_true: np.ndarray            # (M, M, M) float32
    delta_L_true: np.ndarray       # (M, M, M) float32 (linear field at a_obs)
    delta_true: np.ndarray         # (M, M, M) float32
    sigma_true: np.ndarray         # (M, M, M) float64
    y_obs: np.ndarray              # (M, M, M) float64
    mask_train: np.ndarray         # (M, M, M) bool
    mask_val: np.ndarray           # (M, M, M) bool
    mask_test: np.ndarray          # (M, M, M) bool
    delta_smooth: np.ndarray       # (M, M, M) float64 (observable smoothed density on train only)
    snr_vox: float
    oracle_nll_test: float
    oracle_nll_val: float
    trivial_nll_test: float
    y_train_mean: float
    y_train_var: float
    n_train: int
    n_val: int
    n_test: int

    def training_view(self) -> TrainingView:
        """Return strictly leakage-guarded TrainingView (test observations completely removed)."""
        y_tr = np.where(self.mask_train, self.y_obs, 0.0)
        y_tr_val = np.where(self.mask_train | self.mask_val, self.y_obs, 0.0)
        return TrainingView(
            M=self.M,
            sigma=self.sigma,
            mask_train=jnp.asarray(self.mask_train, dtype=jnp.bool_),
            mask_val=jnp.asarray(self.mask_val, dtype=jnp.bool_),
            y_train_masked=jnp.asarray(y_tr, dtype=jnp.float64),
            y_train_val_masked=jnp.asarray(y_tr_val, dtype=jnp.float64),
            n_train=self.n_train,
            n_val=self.n_val,
            f_obs=float(self.n_train) / float(self.M**3),
        )


def generate_synthetic_dataset(
    M: int,
    scenario: str,
    mask_type: str = "Mask-Random",
    seed: int = 0,
    sigma: float = SIGMA_NOMINAL,
    beta_d1: float = 1.0,
    a_obs: float = A_OBS_DEFAULT,
    dx: float = DX_MPC_H,
) -> SyntheticDataset:
    """Generate deterministic Seed-controlled synthetic dataset for D0, D1, or D2 (§3)."""
    M = int(M)
    table = build_or_load_cosmology_table(a_obs=a_obs)
    grid = build_mesh_grid(M=M, dx=dx)

    key_root = jr.key(int(seed))
    key_xi = jr.fold_in(key_root, 1001 + M)
    key_eps = jr.fold_in(key_root, 2002 + M)

    xi_true_j = jr.normal(key_xi, (M, M, M), dtype=jnp.float32)
    eps_j = jr.normal(key_eps, (M, M, M), dtype=jnp.float64)

    if scenario in ("D0", "D1"):
        delta_true_j, delta_L_true_j = jax.jit(
            lambda x: forward_1lpt_f32(
                table,
                grid,
                TRUTH_PHYS["Omega_m"],
                TRUTH_PHYS["sigma8"],
                TRUTH_PHYS["b1"],
                TRUTH_PHYS["b2"],
                TRUTH_PHYS["bs2"],
                TRUTH_PHYS["bn2"],
                x,
            )
        )(xi_true_j)
    elif scenario == "D2":
        delta_true_j, delta_L_true_j = forward_pm5_f32(
            table,
            grid,
            TRUTH_PHYS["Omega_m"],
            TRUTH_PHYS["sigma8"],
            TRUTH_PHYS["b1"],
            TRUTH_PHYS["b2"],
            TRUTH_PHYS["bs2"],
            TRUTH_PHYS["bn2"],
            xi_true_j,
            n_steps=5,
        )
    else:
        raise ValueError(f"Unknown scenario={scenario!r}; expected 'D0', 'D1', or 'D2'.")

    delta_true_np = np.asarray(delta_true_j, dtype=np.float32)
    delta_L_true_np = np.asarray(delta_L_true_j, dtype=np.float32)
    xi_true_np = np.asarray(xi_true_j, dtype=np.float32)
    eps_np = np.asarray(eps_j, dtype=np.float64)

    dt64 = delta_true_np.astype(np.float64)
    if scenario == "D1":
        sigma_true_np = float(sigma) * np.sqrt(1.0 + (float(beta_d1) ** 2) * (dt64**2))
    else:
        sigma_true_np = np.full((M, M, M), float(sigma), dtype=np.float64)

    y_obs_np = dt64 + sigma_true_np * eps_np
    mask_train, mask_val, mask_test = build_voxel_masks(M, mask_type=mask_type, seed=seed)

    # Exact oracle log-density on test and val
    log_p0 = -0.5 * np.log(2.0 * np.pi * (sigma_true_np**2)) - 0.5 * (
        (y_obs_np - dt64) / sigma_true_np
    ) ** 2
    oracle_nll_test = float(-np.mean(log_p0[mask_test]))
    oracle_nll_val = float(-np.mean(log_p0[mask_val]))

    # Trivial Gaussian baseline from training voxels only (§6.1.2)
    y_train_vals = y_obs_np[mask_train]
    y_tr_mean = float(np.mean(y_train_vals))
    y_tr_var = float(np.var(y_train_vals, ddof=1))
    y_test_vals = y_obs_np[mask_test]
    trivial_nll_test = float(
        0.5 * math.log(2.0 * math.pi * y_tr_var)
        + 0.5 * np.mean(((y_test_vals - y_tr_mean) ** 2) / y_tr_var)
    )

    snr_vox = float(np.var(dt64) / (float(sigma) ** 2))

    y_tr_masked = np.where(mask_train, y_obs_np, 0.0)
    delta_smooth = compute_observable_smoothed_density(grid, y_tr_masked, mask_train)

    return SyntheticDataset(
        M=M,
        scenario=scenario,
        mask_type=mask_type,
        seed=int(seed),
        sigma=float(sigma),
        beta_d1=float(beta_d1),
        a_obs=float(a_obs),
        xi_true=xi_true_np,
        delta_L_true=delta_L_true_np,
        delta_true=delta_true_np,
        sigma_true=sigma_true_np,
        y_obs=y_obs_np,
        mask_train=mask_train,
        mask_val=mask_val,
        mask_test=mask_test,
        delta_smooth=delta_smooth,
        snr_vox=snr_vox,
        oracle_nll_test=oracle_nll_test,
        oracle_nll_val=oracle_nll_val,
        trivial_nll_test=trivial_nll_test,
        y_train_mean=y_tr_mean,
        y_train_var=y_tr_var,
        n_train=int(np.sum(mask_train)),
        n_val=int(np.sum(mask_val)),
        n_test=int(np.sum(mask_test)),
    )


# ---------------------------------------------------------------------------
# Mixed-Precision Potentials (§4.1 - §4.3)
# ---------------------------------------------------------------------------


def ell_fixed_sigma_f64(
    y_obs_f64: jnp.ndarray,
    delta_det_f32: jnp.ndarray,
    sigma: float = SIGMA_NOMINAL,
) -> jnp.ndarray:
    """Per-voxel Gaussian log-likelihood ell_i(q) in strict float64 (§4.1)."""
    inv_var = 1.0 / (float(sigma) ** 2)
    log_norm = -0.5 * math.log(2.0 * math.pi * (float(sigma) ** 2))
    resid = y_obs_f64 - delta_det_f32.astype(jnp.float64)
    return log_norm - 0.5 * (resid * resid) * inv_var


def ell_variable_sigma_f64(
    y_obs_f64: jnp.ndarray,
    delta_det_f32: jnp.ndarray,
    sigma_eps_f64: jnp.ndarray,
) -> jnp.ndarray:
    """Per-voxel B2 Gaussian log-likelihood ell_i^{B2}(q, u_sigma_eps) in strict float64 (§4.1)."""
    var = sigma_eps_f64 * sigma_eps_f64
    log_norm = -0.5 * (LOG_2PI + jnp.log(var))
    resid = y_obs_f64 - delta_det_f32.astype(jnp.float64)
    return log_norm - 0.5 * (resid * resid) / var


def forward_1lpt_from_param_state(
    table: CosmologyTable,
    grid: MeshGrid,
    state: ParamState,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Evaluate 1LPT forward map from unconstrained ParamState (strict float32 output)."""
    om, s8, b1, b2, bs2, bn2 = u_glob_to_physical_tuple(state.u_glob[:6])
    return forward_1lpt_f32(table, grid, om, s8, b1, b2, bs2, bn2, state.xi)


class FieldLevelModelBundle:
    """Container holding static grid/table/training view and mixed-precision potential callables."""

    def __init__(
        self,
        train_view: TrainingView,
        a_obs: float = A_OBS_DEFAULT,
        dx: float = DX_MPC_H,
    ) -> None:
        self.train_view = train_view
        self.M = train_view.M
        self.sigma = train_view.sigma
        self.ell_max = -0.5 * math.log(2.0 * math.pi * (self.sigma**2))
        self.table = build_or_load_cosmology_table(a_obs=a_obs)
        self.grid = build_mesh_grid(M=self.M, dx=dx)

    def forward_1lpt(self, state: ParamState) -> Tuple[jnp.ndarray, jnp.ndarray]:
        return forward_1lpt_from_param_state(self.table, self.grid, state)

    def potential_b1_with_ell(self, state: ParamState) -> Tuple[jnp.ndarray, jnp.ndarray]:
        """Standard Bayes B1 potential E_B1(q) in float64 + aux ell_tv (float64)."""
        delta_det, _ = self.forward_1lpt(state)
        ell_tv = ell_fixed_sigma_f64(
            self.train_view.y_train_val_masked, delta_det, sigma=self.sigma
        )
        ll_train = jnp.sum(jnp.where(self.train_view.mask_train, ell_tv, 0.0))
        energy = -log_prior_b1_p(state.u_glob, state.xi) - ll_train
        return energy, ell_tv

    def potential_b2_with_ell(self, state: ParamState) -> Tuple[jnp.ndarray, jnp.ndarray]:
        """Noise-inflated Bayes B2 potential E_B2(q, u_sigma_eps) in float64 + aux ell_tv."""
        delta_det, _ = self.forward_1lpt(state)
        sig_eps = u_to_sigma_eps(state.u_glob[6], sigma=self.sigma)
        ell_tv = ell_variable_sigma_f64(
            self.train_view.y_train_val_masked, delta_det, sig_eps
        )
        ll_train = jnp.sum(jnp.where(self.train_view.mask_train, ell_tv, 0.0))
        energy = -log_prior_b2(state.u_glob, state.xi, sigma=self.sigma) - ll_train
        return energy, ell_tv

    def potential_pro_with_ell(
        self,
        state: ParamState,
        s_f64: jnp.ndarray,
        c_val: float,
    ) -> Tuple[jnp.ndarray, jnp.ndarray]:
        """Tilted PrO potential E_s(q) = -log Pi(q) - c sum_{i in train} exp(ell_i - s_i) (§4.3)."""
        delta_det, _ = self.forward_1lpt(state)
        ell_tv = ell_fixed_sigma_f64(
            self.train_view.y_train_val_masked, delta_det, sigma=self.sigma
        )
        # Double-where guard ensures exact zero value and zero gradient outside mask_train
        safe_diff = jnp.where(self.train_view.mask_train, ell_tv - s_f64, 0.0)
        exp_terms = jnp.where(self.train_view.mask_train, jnp.exp(safe_diff), 0.0)
        u_s = -jnp.float64(c_val) * jnp.sum(exp_terms)
        energy = -log_prior_b1_p(state.u_glob, state.xi) + u_s
        return energy, ell_tv

    def ell_only_tv(self, state: ParamState) -> jnp.ndarray:
        """Compute ell_i(q) on train|val without gradients (strict float64)."""
        delta_det, _ = self.forward_1lpt(state)
        return ell_fixed_sigma_f64(
            self.train_view.y_train_val_masked, delta_det, sigma=self.sigma
        )


# ---------------------------------------------------------------------------
# Fourier--Kaiser + Global Diagonal Preconditioning (§5.1)
# ---------------------------------------------------------------------------


class KaiserPrecond(NamedTuple):
    """Kinetic mass matrix M_kin = diag(M_glob, M_field(k; c)) leaving Pi(q) invariant (§5.1)."""

    m_glob: jnp.ndarray               # (d_g,) float64
    inv_m_glob: jnp.ndarray           # (d_g,) float64
    sqrt_m_glob: jnp.ndarray          # (d_g,) float64
    inv_sqrt_m_glob: jnp.ndarray      # (d_g,) float64
    lambda_field: jnp.ndarray         # (M, M, M//2+1) float32
    inv_lambda_field: jnp.ndarray     # (M, M, M//2+1) float32
    sqrt_lambda_field: jnp.ndarray    # (M, M, M//2+1) float32
    inv_sqrt_lambda_field: jnp.ndarray  # (M, M, M//2+1) float32


def build_kaiser_precond(
    bundle: FieldLevelModelBundle,
    c_val: float = 1.0,
    m_glob: np.ndarray | None = None,
    include_sigma_eps: bool = False,
) -> KaiserPrecond:
    """Construct exact Fourier--Kaiser field mass matrix Lambda_field(k; c) and global diagonal mass (§5.1)."""
    D_fid, f_fid, logP_fid = eval_cosmology_f32(
        bundle.table, jnp.float64(FIDUCIAL_PHYS["Omega_m"])
    )
    pm_sqrt_fid = lin_power_mesh_sqrt_f32(
        bundle.grid, logP_fid, jnp.float32(FIDUCIAL_PHYS["sigma8"])
    )
    pm_fid = pm_sqrt_fid * pm_sqrt_fid  # P_L(k | fid) / V_cell

    b1_fid = jnp.float32(FIDUCIAL_PHYS["b1"])
    b_k_fid = jnp.where(
        bundle.grid.k_valid,
        ((jnp.float32(1.0) + b1_fid) + f_fid * bundle.grid.mu_z_sq) * D_fid,
        jnp.float32(0.0),
    )

    c_eff = jnp.float32(min(float(c_val), 2.0))
    f_obs = jnp.float32(bundle.train_view.f_obs)
    inv_sig2 = jnp.float32(1.0 / (bundle.sigma**2))
    lam_field = (
        jnp.float32(1.0) + c_eff * f_obs * (b_k_fid * b_k_fid) * pm_fid * inv_sig2
    ).astype(jnp.float32)

    if m_glob is None:
        scales = FIDUCIAL_U_SCALES_7 if include_sigma_eps else FIDUCIAL_U_SCALES_6
        m_glob_np = 1.0 / np.maximum(scales**2, 1.0e-4)
    else:
        m_glob_np = np.asarray(m_glob, dtype=np.float64)

    m_g = jnp.asarray(m_glob_np, dtype=jnp.float64)
    return KaiserPrecond(
        m_glob=m_g,
        inv_m_glob=1.0 / m_g,
        sqrt_m_glob=jnp.sqrt(m_g),
        inv_sqrt_m_glob=1.0 / jnp.sqrt(m_g),
        lambda_field=lam_field,
        inv_lambda_field=(jnp.float32(1.0) / lam_field).astype(jnp.float32),
        sqrt_lambda_field=jnp.sqrt(lam_field).astype(jnp.float32),
        inv_sqrt_lambda_field=(jnp.float32(1.0) / jnp.sqrt(lam_field)).astype(jnp.float32),
    )


def update_precond_global_mass(
    precond: KaiserPrecond,
    emp_variances: np.ndarray,
    var_floor: float = 1.0e-4,
    min_mass_floor: Optional[np.ndarray] = None,
) -> KaiserPrecond:
    """Set global diagonal mass m_d = max(1 / max(v_hat_d, 1e-4), min_mass_floor) (§5.1.2)."""
    v = np.maximum(np.asarray(emp_variances, dtype=np.float64), float(var_floor))
    m_np = 1.0 / v
    if min_mass_floor is not None:
        m_np = np.maximum(m_np, np.asarray(min_mass_floor, dtype=np.float64))
    m_g = jnp.asarray(m_np, dtype=jnp.float64)
    return precond._replace(
        m_glob=m_g,
        inv_m_glob=1.0 / m_g,
        sqrt_m_glob=jnp.sqrt(m_g),
        inv_sqrt_m_glob=1.0 / jnp.sqrt(m_g),
    )


def estimate_conditional_global_hessian(
    bundle: FieldLevelModelBundle,
    q_ref: ParamState,
    is_b2: bool = False,
    eps_fd: float = 2.0e-3,
) -> np.ndarray:
    """Estimate diagonal conditional Hessian H_dd(u_glob | xi) strictly on TrainingView.

    Prevents global-parameter leapfrog stiffness (which scales as O(M^3)) from crushing HMC
    step size eps at 64^3 and 128^3 while leaving Pi(q) completely invariant (§5.1).
    """
    u0 = np.asarray(q_ref.u_glob, dtype=np.float64)
    xi0 = q_ref.xi
    d_g = len(u0)

    @jax.jit
    def _eval_u(u_vec: jnp.ndarray) -> jnp.ndarray:
        st = ParamState(u_glob=u_vec, xi=xi0)
        if is_b2:
            return bundle.potential_b2_with_ell(st)[0]
        return bundle.potential_b1_with_ell(st)[0]

    e0 = float(_eval_u(jnp.asarray(u0, dtype=jnp.float64)))
    h_diag = np.empty(d_g, dtype=np.float64)
    for d in range(d_g):
        ev = np.zeros(d_g, dtype=np.float64)
        ev[d] = eps_fd
        ep = float(_eval_u(jnp.asarray(u0 + ev, dtype=jnp.float64)))
        em = float(_eval_u(jnp.asarray(u0 - ev, dtype=jnp.float64)))
        h_val = (ep - 2.0 * e0 + em) / (eps_fd**2)
        h_diag[d] = max(h_val, 1.0)
    return h_diag


def sample_momentum(key: jax.Array, precond: KaiserPrecond, M: int) -> ParamState:
    """Sample p = (p_glob, p_xi) ~ N(0, M_kin) with float64 p_glob and float32 p_xi (§5.1)."""
    p, _ = sample_momentum_with_ke(key, precond, M)
    return p


def sample_momentum_with_ke(
    key: jax.Array, precond: KaiserPrecond, M: int
) -> Tuple[ParamState, jnp.ndarray]:
    """Sample p ~ N(0, M_kin) and return exact K(p) = 0.5 ||eta||^2 in float64 without extra FFTs."""
    k_g, k_f = jr.split(key)
    eta_g = jr.normal(k_g, shape=precond.m_glob.shape, dtype=jnp.float64)
    p_glob = precond.sqrt_m_glob * eta_g

    eta_f = jr.normal(k_f, shape=(M, M, M), dtype=jnp.float32)
    p_xi = jnp.fft.irfftn(precond.sqrt_lambda_field * jnp.fft.rfftn(eta_f)).astype(jnp.float32)
    ke = 0.5 * jnp.sum(eta_g * eta_g) + 0.5 * jnp.sum(eta_f.astype(jnp.float64) ** 2)
    return ParamState(u_glob=p_glob, xi=p_xi), ke


def apply_inv_mass(p: ParamState, precond: KaiserPrecond) -> ParamState:
    """Compute M_kin^{-1} p with float64 global and float32 Fourier field multiplication."""
    v_glob = precond.inv_m_glob * p.u_glob
    v_xi = jnp.fft.irfftn(precond.inv_lambda_field * jnp.fft.rfftn(p.xi)).astype(jnp.float32)
    return ParamState(u_glob=v_glob, xi=v_xi)


def kinetic_energy_f64(p: ParamState, precond: KaiserPrecond) -> jnp.ndarray:
    """Compute K(p) = 0.5 p_glob^T M_glob^{-1} p_glob + 0.5 <p_xi, M_field^{-1} p_xi> in float64."""
    v = apply_inv_mass(p, precond)
    k_glob = 0.5 * jnp.sum(p.u_glob * v.u_glob)
    k_field = 0.5 * jnp.sum(p.xi.astype(jnp.float64) * v.xi.astype(jnp.float64))
    return k_glob + k_field


def whiten_to_q(w: ParamState, precond: KaiserPrecond) -> ParamState:
    """Constant linear bijection w -> q = M_kin^{-1/2} w (for identity-metric BlackJAX samplers)."""
    u_glob = precond.inv_sqrt_m_glob * w.u_glob
    xi = jnp.fft.irfftn(precond.inv_sqrt_lambda_field * jnp.fft.rfftn(w.xi)).astype(jnp.float32)
    return ParamState(u_glob=u_glob, xi=xi)


def q_to_whiten(q: ParamState, precond: KaiserPrecond) -> ParamState:
    """Exact inverse bijection q -> w = M_kin^{1/2} q."""
    w_glob = precond.sqrt_m_glob * q.u_glob
    w_xi = jnp.fft.irfftn(precond.sqrt_lambda_field * jnp.fft.rfftn(q.xi)).astype(jnp.float32)
    return ParamState(u_glob=w_glob, xi=w_xi)


def kaiser_wiener_init_bank(
    key: jax.Array,
    bundle: FieldLevelModelBundle,
    n_particles: int,
    include_sigma_eps: bool = False,
    global_jitter_scale: float = 0.25,
) -> ParamState:
    """Leakage-free Kaiser Wiener posterior initialization using ONLY y * mask_train (§3.2, §5.1)."""
    M = bundle.M
    D_fid, f_fid, logP_fid = eval_cosmology_f32(
        bundle.table, jnp.float64(FIDUCIAL_PHYS["Omega_m"])
    )
    pm_sqrt_fid = lin_power_mesh_sqrt_f32(
        bundle.grid, logP_fid, jnp.float32(FIDUCIAL_PHYS["sigma8"])
    )
    pm_fid = pm_sqrt_fid * pm_sqrt_fid
    b1_fid = jnp.float32(FIDUCIAL_PHYS["b1"])
    b_k_fid = jnp.where(
        bundle.grid.k_valid,
        ((jnp.float32(1.0) + b1_fid) + f_fid * bundle.grid.mu_z_sq) * D_fid,
        jnp.float32(0.0),
    )

    f_obs = jnp.float32(bundle.train_view.f_obs)
    inv_sig2 = jnp.float32(1.0 / (bundle.sigma**2))
    lam_1 = jnp.float32(1.0) + f_obs * (b_k_fid * b_k_fid) * pm_fid * inv_sig2

    # Strictly uses y_train_masked (zero on I_val and I_test)
    y_tr_f32 = bundle.train_view.y_train_masked.astype(jnp.float32)
    y_tr_k = jnp.fft.rfftn(y_tr_f32)
    xi_mean_k = ((b_k_fid * pm_sqrt_fid * inv_sig2) / lam_1) * y_tr_k
    xi_mean = jnp.fft.irfftn(xi_mean_k).astype(jnp.float32)
    inv_sqrt_lam = jnp.float32(1.0) / jnp.sqrt(lam_1)

    k_g, k_f = jr.split(key)
    u_fid = jnp.asarray(
        physical_to_u_glob(
            FIDUCIAL_PHYS,
            include_sigma_eps=include_sigma_eps,
            sigma_eps=bundle.sigma,
            sigma=bundle.sigma,
        ),
        dtype=jnp.float64,
    )
    scales = jnp.asarray(
        FIDUCIAL_U_SCALES_7 if include_sigma_eps else FIDUCIAL_U_SCALES_6,
        dtype=jnp.float64,
    )
    u_bank = u_fid[None, :] + float(global_jitter_scale) * scales[None, :] * jr.normal(
        k_g, shape=(n_particles, u_fid.shape[0]), dtype=jnp.float64
    )

    def _draw_one(kf):
        eta = jr.normal(kf, shape=(M, M, M), dtype=jnp.float32)
        return (xi_mean + jnp.fft.irfftn(inv_sqrt_lam * jnp.fft.rfftn(eta))).astype(jnp.float32)

    xi_bank = jax.vmap(_draw_one)(jr.split(k_f, n_particles))
    return ParamState(u_glob=u_bank, xi=xi_bank)


def prior_dispersed_init_bank(
    key: jax.Array,
    M: int,
    n_particles: int,
    include_sigma_eps: bool = False,
    sigma: float = SIGMA_NOMINAL,
) -> ParamState:
    """Dispersed-prior random initialization for initialization invariance checks (§5.3.1, §6.3.3)."""
    k_g, k_f = jr.split(key)
    u_fid = jnp.asarray(
        physical_to_u_glob(
            FIDUCIAL_PHYS,
            include_sigma_eps=include_sigma_eps,
            sigma_eps=sigma,
            sigma=sigma,
        ),
        dtype=jnp.float64,
    )
    # Dispersed perturbation around fiducial global params + independent N(0, I) fields
    disp = jnp.asarray(
        [0.4, 0.3, 0.3, 0.5, 0.5, 0.5, 0.3] if include_sigma_eps else [0.4, 0.3, 0.3, 0.5, 0.5, 0.5],
        dtype=jnp.float64,
    )
    u_bank = u_fid[None, :] + disp[None, :] * jr.normal(
        k_g, shape=(n_particles, u_fid.shape[0]), dtype=jnp.float64
    )
    xi_bank = jr.normal(k_f, shape=(n_particles, M, M, M), dtype=jnp.float32)
    return ParamState(u_glob=u_bank, xi=xi_bank)


def truth_jittered_init_bank(
    key: jax.Array,
    xi_true: np.ndarray,
    n_particles: int,
    include_sigma_eps: bool = False,
    sigma: float = SIGMA_NOMINAL,
    xi_jitter_sd: float = 0.05,
) -> ParamState:
    """Truth-jittered initialization for initialization invariance checks (§6.3.3)."""
    k_g, k_f = jr.split(key)
    u_true = jnp.asarray(
        physical_to_u_glob(
            TRUTH_PHYS,
            include_sigma_eps=include_sigma_eps,
            sigma_eps=sigma,
            sigma=sigma,
        ),
        dtype=jnp.float64,
    )
    scales = jnp.asarray(
        FIDUCIAL_U_SCALES_7 if include_sigma_eps else FIDUCIAL_U_SCALES_6,
        dtype=jnp.float64,
    )
    u_bank = u_true[None, :] + 0.1 * scales[None, :] * jr.normal(
        k_g, shape=(n_particles, u_true.shape[0]), dtype=jnp.float64
    )
    xi_t = jnp.asarray(xi_true, dtype=jnp.float32)
    xi_bank = xi_t[None, :, :, :] + jnp.float32(xi_jitter_sd) * jr.normal(
        k_f, shape=(n_particles,) + xi_t.shape, dtype=jnp.float32
    )
    return ParamState(u_glob=u_bank, xi=xi_bank)
