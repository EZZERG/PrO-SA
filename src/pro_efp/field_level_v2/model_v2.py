"""v2 Prototype models, priors, 80/10/10 masks, datasets (A/B x D0/D1/D2), and diagonal Fourier preconditioning.

Implements Sections 1, 2, 3, 4, 6.2, and 9 of `field_level_pro_vs_bayes_prototype_spec_v2.md`.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Dict, NamedTuple, Optional, Tuple

import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np

from pro_efp.field_level.model import (
    FIDUCIAL_PHYS,
    FIDUCIAL_U_SCALES_6,
    GLOBAL_PARAM_NAMES,
    GLOBAL_PARAM_NAMES_B2,
    LOG_2PI,
    LOG_NORM_OM,
    LOG_NORM_S8,
    LOG_SPAN_OM,
    MU_B1,
    MU_OM,
    MU_S8,
    SD_B1,
    SD_B_HIGHER,
    SD_OM,
    SD_S8,
    TRUTH_PHYS,
    TrainingView,
    ell_fixed_sigma_f64,
    ell_variable_sigma_f64,
    log_prior_global_6,
    omega_m_to_u,
    sigma8_to_u,
    u_to_omega_m,
    u_to_sigma8,
)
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
    lin_power_mesh_sqrt_f32,
)
from pro_efp.field_level_v2.fourier_basis import (
    FourierBasis,
    LAMBDA_CUTOFF_DEFAULT,
    build_fourier_basis,
    forward_1lpt_from_xik_f32,
    mesh_spectrum_to_active_vec,
    u_to_xik_f32,
    xi_real_to_u_f32,
)

# Pair 2 uniform prior on sigma_eps ~ Uniform(0.8, 10.0) mapped via smooth sigmoid (§4)
SIGMA_EPS_LOW_V2: float = 0.8
SIGMA_EPS_HIGH_V2: float = 10.0
SIGMA_EPS_SPAN_V2: float = SIGMA_EPS_HIGH_V2 - SIGMA_EPS_LOW_V2  # 9.2
LOG_SIGMA_EPS_SPAN_V2: float = math.log(SIGMA_EPS_SPAN_V2)

FIDUCIAL_U_SCALES_7_V2: np.ndarray = np.array(
    [0.12, 0.05, 0.05, 0.05, 0.10, 0.25, 0.15], dtype=np.float64
)


class V2ParamState(NamedTuple):
    """Unconstrained active parameter state theta = (u_glob, u_field)."""

    u_glob: jnp.ndarray   # (6,) for Pair 1 or (7,) for Pair 2, float64
    u_field: jnp.ndarray  # (k_modes,) float32 (strictly active modes only)


# ---------------------------------------------------------------------------
# Pair 2 Uniform(0.8, 10.0) Sigmoid Bijector & Exact v2 Priors (§1, §4)
# ---------------------------------------------------------------------------


def u_to_sigma_eps_v2(u_sig: jnp.ndarray) -> jnp.ndarray:
    """Smooth sigmoid bijector R -> (0.8, 10.0) for Pair 2 sigma_eps."""
    u64 = jnp.asarray(u_sig, dtype=jnp.float64)
    return SIGMA_EPS_LOW_V2 + SIGMA_EPS_SPAN_V2 * jax.nn.sigmoid(u64)


def sigma_eps_v2_to_u(sigma_eps: float) -> float:
    p = (float(sigma_eps) - SIGMA_EPS_LOW_V2) / SIGMA_EPS_SPAN_V2
    p = min(max(p, 1e-12), 1.0 - 1e-12)
    return math.log(p / (1.0 - p))


def log_prior_sigma_eps_v2(u_sig: jnp.ndarray) -> jnp.ndarray:
    """Exact log pi(u_sig) for sigma_eps ~ U(0.8, 10.0) under sigmoid bijection in float64.

    log pi_phys(sigma_eps) = -log(9.2)
    log |d sigma_eps / d u_sig| = log(9.2) + log sigmoid(u_sig) + log sigmoid(-u_sig)
    Sum = log sigmoid(u_sig) + log sigmoid(-u_sig).
    """
    u64 = jnp.asarray(u_sig, dtype=jnp.float64)
    return (
        -LOG_SIGMA_EPS_SPAN_V2
        + LOG_SIGMA_EPS_SPAN_V2
        + jax.nn.log_sigmoid(u64)
        + jax.nn.log_sigmoid(-u64)
    )


def physical_to_u_glob_v2(
    phys: Dict[str, float],
    pair: int = 1,
    sigma_eps: float = SIGMA_NOMINAL,
) -> np.ndarray:
    arr = [
        omega_m_to_u(phys["Omega_m"]),
        sigma8_to_u(phys["sigma8"]),
        float(phys["b1"]),
        float(phys["b2"]),
        float(phys["bs2"]),
        float(phys["bn2"]),
    ]
    if pair == 2:
        arr.append(sigma_eps_v2_to_u(sigma_eps))
    return np.asarray(arr, dtype=np.float64)


def u_glob_to_physical_tuple_v2(u_glob: jnp.ndarray) -> Tuple[jnp.ndarray, ...]:
    u = jnp.asarray(u_glob, dtype=jnp.float64)
    om = u_to_omega_m(u[0])
    s8 = u_to_sigma8(u[1])
    b1, b2, bs2, bn2 = u[2], u[3], u[4], u[5]
    if u.shape[-1] == 7:
        return om, s8, b1, b2, bs2, bn2, u_to_sigma_eps_v2(u[6])
    return om, s8, b1, b2, bs2, bn2


def u_glob_batch_to_physical_np_v2(u_glob_batch: np.ndarray) -> np.ndarray:
    u = np.asarray(u_glob_batch, dtype=np.float64)
    out = np.empty_like(u, dtype=np.float64)
    sig_om = 1.0 / (1.0 + np.exp(-np.clip(u[..., 0], -500.0, 500.0)))
    out[..., 0] = OMEGA_M_LOW + (OMEGA_M_HIGH - OMEGA_M_LOW) * sig_om
    out[..., 1] = np.logaddexp(0.0, u[..., 1])
    out[..., 2:6] = u[..., 2:6]
    if u.shape[-1] == 7:
        sig_se = 1.0 / (1.0 + np.exp(-np.clip(u[..., 6], -500.0, 500.0)))
        out[..., 6] = SIGMA_EPS_LOW_V2 + SIGMA_EPS_SPAN_V2 * sig_se
    return out


def log_prior_field_active(u_field: jnp.ndarray) -> jnp.ndarray:
    """Exact log N(u_field; 0, I_{k_modes}) in float64."""
    u64 = jnp.asarray(u_field, dtype=jnp.float64)
    return -0.5 * jnp.sum(u64 * u64) - 0.5 * float(u_field.size) * LOG_2PI


def log_prior_v2(u_glob: jnp.ndarray, u_field: jnp.ndarray, pair: int) -> jnp.ndarray:
    lp = log_prior_global_6(u_glob[:6]) + log_prior_field_active(u_field)
    if pair == 2:
        lp = lp + log_prior_sigma_eps_v2(u_glob[6])
    return lp


def global_prior_precision_approx(pair: int) -> np.ndarray:
    """Approximate diagonal prior precision in unconstrained coordinates for safe floors."""
    # d^2/du^2 (-log pi(u)) at fiducial values
    p_om = (FIDUCIAL_PHYS["Omega_m"] - OMEGA_M_LOW) / (OMEGA_M_HIGH - OMEGA_M_LOW)
    jac_om = (OMEGA_M_HIGH - OMEGA_M_LOW) * p_om * (1.0 - p_om)
    prec_om = (jac_om / SD_OM) ** 2 + p_om * (1.0 - p_om)
    s8_sig = 1.0 - math.exp(-FIDUCIAL_PHYS["sigma8"])
    prec_s8 = (s8_sig / SD_S8) ** 2 + s8_sig * (1.0 - s8_sig)
    vals = [
        prec_om,
        prec_s8,
        1.0 / (SD_B1**2),
        1.0 / (SD_B_HIGHER**2),
        1.0 / (SD_B_HIGHER**2),
        1.0 / (SD_B_HIGHER**2),
    ]
    if pair == 2:
        p_se = (1.0 - SIGMA_EPS_LOW_V2) / SIGMA_EPS_SPAN_V2
        vals.append(p_se * (1.0 - p_se))
    return np.asarray(vals, dtype=np.float64)


def format_priors_and_bijectors_markdown() -> str:
    """Return exact Markdown specification of all priors and bijector Jacobians (§1)."""
    return "\n".join(
        [
            "| Parameter | Physical Prior $\\pi_{\\text{phys}}(\\theta)$ | Bijector $\\theta(u)$ | Exact Log-Jacobian $\\log\\vert d\\theta/du\\vert$ |",
            "| :--- | :--- | :--- | :--- |",
            f"| $\\Omega_m$ | $\\mathcal{{N}}_{{\\text{{trunc}}}}(\\mu={MU_OM},\\, \\sigma={SD_OM};\\, [{OMEGA_M_LOW}, {OMEGA_M_HIGH}])$ ($\\log Z = {LOG_NORM_OM:.6f}$) | $\\Omega_m = 0.05 + 0.95\\,\\sigma(u)$ | $\\log(0.95) + \\log\\sigma(u) + \\log\\sigma(-u)$ |",
            f"| $\\sigma_8$ | $\\mathcal{{N}}_{{\\text{{trunc}}}}(\\mu={MU_S8},\\, \\sigma={SD_S8};\\, (0, \\infty))$ ($\\log Z = {LOG_NORM_S8:.6f}$) | $\\sigma_8 = \\operatorname{{softplus}}(u) = \\log(1 + e^u)$ | $\\log\\sigma(u)$ |",
            f"| $b_1$ | $\\mathcal{{N}}(\\mu={MU_B1},\\, \\sigma={SD_B1})$ | Identity $b_1 = u$ | $0$ |",
            f"| $b_2, b_{{s^2}}, b_{{\\nabla^2}}$ | Independent $\\mathcal{{N}}(0,\\, \\sigma={SD_B_HIGHER})$ | Identity $\\theta = u$ | $0$ |",
            f"| $\\sigma_\\epsilon$ (Pair 2) | $\\mathcal{{U}}({SIGMA_EPS_LOW_V2},\\, {SIGMA_EPS_HIGH_V2})$ ($\\log\\pi_{{\\text{{phys}}}} = -\\log({SIGMA_EPS_SPAN_V2:.1f}) = {-LOG_SIGMA_EPS_SPAN_V2:.6f}$) | $\\sigma_\\epsilon = 0.8 + 9.2\\,\\sigma(u)$ | $\\log(9.2) + \\log\\sigma(u) + \\log\\sigma(-u)$ |",
            "| Active modes $u_{\\text{field}}$ | $\\mathcal{N}(0,\\, I_{k_{\\text{modes}}})$ ($k_{\\text{modes}}=M^3$ for A; $2\\vert\\mathcal{H}_\\Lambda\\vert$ for B) | Exact Hermitian Fourier isometry (Section 2) | $0$ (orthogonal / orthonormal embedding) |",
        ]
    )


# ---------------------------------------------------------------------------
# 80/10/10 Mask-Random Split & Master Realization Datasets (§1, §3, §9)
# ---------------------------------------------------------------------------


def build_v2_masks(M: int, seed: int = 0) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Deterministic Mask-Random 80% train / 10% val / 10% test voxel partition (§1)."""
    M = int(M)
    n_total = M**3
    rng = np.random.default_rng(50_000 + int(seed) * 131 + M)
    perm = rng.permutation(n_total)
    n_train = int(round(0.80 * n_total))
    n_val = int(round(0.10 * n_total))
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


@dataclass(frozen=True)
class MasterGridRealization:
    """One master ground-truth realization on mesh M^3 for Config A and Config B (§3)."""

    M: int
    seed: int
    xi_A_true: np.ndarray        # (M, M, M) float32
    u_A_true: np.ndarray         # (M^3,) float32
    u_B_true: np.ndarray         # (2*|H_Lambda|,) float32
    delta_det_A: np.ndarray      # (M, M, M) float32
    delta_L_A: np.ndarray        # (M, M, M) float32
    delta_det_B: np.ndarray      # (M, M, M) float32
    delta_L_B: np.ndarray        # (M, M, M) float32
    mask_train: np.ndarray       # (M, M, M) bool (80%)
    mask_val: np.ndarray         # (M, M, M) bool (10%)
    mask_test: np.ndarray        # (M, M, M) bool (10%)
    z_noise_std: np.ndarray      # (M, M, M) float64 standard normal noise draw


@dataclass(frozen=True)
class V2Dataset:
    """Complete cell dataset (`A-D0`, `A-D1`, `B-D0`, `B-D1`, or `B-D2`) with leakage-free view."""

    M: int
    config_id: str               # "A" or "B"
    scenario: str                # "D0", "D1", or "D2"
    cell_name: str               # e.g. "B-D2"
    seed: int
    sigma: float
    a_obs: float
    u_field_true: np.ndarray     # active truth vector for fit config
    delta_L_true: np.ndarray     # (M, M, M) float32 (A truth for A-* and B-D2; B truth for B-D0/D1)
    delta_true: np.ndarray       # (M, M, M) float32
    sigma_true: np.ndarray       # (M, M, M) float64
    y_obs: np.ndarray            # (M, M, M) float64
    mask_train: np.ndarray       # (M, M, M) bool
    mask_val: np.ndarray         # (M, M, M) bool
    mask_test: np.ndarray        # (M, M, M) bool
    oracle_nll_test: float
    oracle_nll_val: float
    train_view: TrainingView


def generate_master_realization(
    M: int,
    seed: int = 0,
    dx: float = DX_MPC_H,
    a_obs: float = A_OBS_DEFAULT,
    cutoff_lambda: float = LAMBDA_CUTOFF_DEFAULT,
) -> MasterGridRealization:
    """Draw one master ground-truth realization on M^3 and evaluate Model A and Model B truths (§3)."""
    M = int(M)
    table = build_or_load_cosmology_table(a_obs=a_obs)
    grid = build_mesh_grid(M=M, dx=dx)
    basis_A = build_fourier_basis(M=M, config_id="A", dx=dx)
    basis_B = build_fourier_basis(M=M, config_id="B", dx=dx, cutoff_lambda=cutoff_lambda)

    rng_field = np.random.default_rng(10_000 + int(seed) * 101 + M)
    xi_A_true = rng_field.standard_normal((M, M, M)).astype(np.float32)

    u_A_true_j = xi_real_to_u_f32(basis_A, jnp.asarray(xi_A_true, dtype=jnp.float32))
    u_B_true_j = xi_real_to_u_f32(basis_B, jnp.asarray(xi_A_true, dtype=jnp.float32))

    om = jnp.float64(TRUTH_PHYS["Omega_m"])
    s8 = jnp.float64(TRUTH_PHYS["sigma8"])
    b1 = jnp.float64(TRUTH_PHYS["b1"])
    b2 = jnp.float64(TRUTH_PHYS["b2"])
    bs2 = jnp.float64(TRUTH_PHYS["bs2"])
    bn2 = jnp.float64(TRUTH_PHYS["bn2"])

    d_A, dL_A = forward_1lpt_from_xik_f32(
        table, grid, om, s8, b1, b2, bs2, bn2, u_to_xik_f32(basis_A, u_A_true_j)
    )
    d_B, dL_B = forward_1lpt_from_xik_f32(
        table, grid, om, s8, b1, b2, bs2, bn2, u_to_xik_f32(basis_B, u_B_true_j)
    )
    jax.block_until_ready((d_A, d_B))

    mask_train, mask_val, mask_test = build_v2_masks(M=M, seed=seed)
    rng_noise = np.random.default_rng(20_000 + int(seed) * 137 + M)
    z_noise_std = rng_noise.standard_normal((M, M, M)).astype(np.float64)

    return MasterGridRealization(
        M=M,
        seed=int(seed),
        xi_A_true=xi_A_true,
        u_A_true=np.asarray(u_A_true_j, dtype=np.float32),
        u_B_true=np.asarray(u_B_true_j, dtype=np.float32),
        delta_det_A=np.asarray(d_A, dtype=np.float32),
        delta_L_A=np.asarray(dL_A, dtype=np.float32),
        delta_det_B=np.asarray(d_B, dtype=np.float32),
        delta_L_B=np.asarray(dL_B, dtype=np.float32),
        mask_train=mask_train,
        mask_val=mask_val,
        mask_test=mask_test,
        z_noise_std=z_noise_std,
    )


def build_v2_cell_dataset(
    master: MasterGridRealization,
    config_id: str,
    scenario: str,
    sigma: float = SIGMA_NOMINAL,
    a_obs: float = A_OBS_DEFAULT,
) -> V2Dataset:
    """Construct one of the 5 v2 cells: `A-D0`, `A-D1`, `B-D0`, `B-D1`, `B-D2` (§3)."""
    if config_id not in ("A", "B"):
        raise ValueError(f"Invalid config_id={config_id!r}")
    if scenario not in ("D0", "D1", "D2"):
        raise ValueError(f"Invalid scenario={scenario!r}")
    if scenario == "D2" and config_id != "B":
        raise ValueError("Scenario D2 is defined for Configuration B only (§3).")

    if config_id == "A":
        delta_true = master.delta_det_A
        delta_L_true = master.delta_L_A
        u_field_true = master.u_A_true
    else:
        u_field_true = master.u_B_true
        if scenario == "D2":
            # Generated from Model A's deterministic field, fitted with Model B
            delta_true = master.delta_det_A
            delta_L_true = master.delta_L_A
        else:
            delta_true = master.delta_det_B
            delta_L_true = master.delta_L_B

    d64 = delta_true.astype(np.float64)
    if scenario in ("D0", "D2"):
        sigma_true = np.full_like(d64, float(sigma), dtype=np.float64)
    else:  # D1: Var = 1 + delta_true^2
        sigma_true = np.sqrt((float(sigma) ** 2) * (1.0 + d64 * d64))

    y_obs = d64 + sigma_true * master.z_noise_std

    def _oracle_nll(mask: np.ndarray) -> float:
        r = y_obs[mask] - d64[mask]
        s = sigma_true[mask]
        return float(np.mean(0.5 * (LOG_2PI + 2.0 * np.log(s) + (r / s) ** 2)))

    y_train_masked = np.where(master.mask_train, y_obs, 0.0)
    y_train_val_masked = np.where(master.mask_train | master.mask_val, y_obs, 0.0)
    n_train = int(np.sum(master.mask_train))
    n_val = int(np.sum(master.mask_val))

    tv = TrainingView(
        M=master.M,
        sigma=float(sigma),
        mask_train=jnp.asarray(master.mask_train, dtype=jnp.bool_),
        mask_val=jnp.asarray(master.mask_val, dtype=jnp.bool_),
        y_train_masked=jnp.asarray(y_train_masked, dtype=jnp.float64),
        y_train_val_masked=jnp.asarray(y_train_val_masked, dtype=jnp.float64),
        n_train=n_train,
        n_val=n_val,
        f_obs=float(n_train) / float(master.M**3),
    )

    return V2Dataset(
        M=master.M,
        config_id=config_id,
        scenario=scenario,
        cell_name=f"{config_id}-{scenario}",
        seed=master.seed,
        sigma=float(sigma),
        a_obs=float(a_obs),
        u_field_true=u_field_true,
        delta_L_true=delta_L_true,
        delta_true=delta_true,
        sigma_true=sigma_true,
        y_obs=y_obs,
        mask_train=master.mask_train,
        mask_val=master.mask_val,
        mask_test=master.mask_test,
        oracle_nll_test=_oracle_nll(master.mask_test),
        oracle_nll_val=_oracle_nll(master.mask_val),
        train_view=tv,
    )


def compute_preflight_summary(
    grids: Tuple[int, ...] = (32, 64),
    seed: int = 0,
    dx: float = DX_MPC_H,
    a_obs: float = A_OBS_DEFAULT,
    cutoff_lambda: float = LAMBDA_CUTOFF_DEFAULT,
) -> Dict[str, Any]:
    """Compute exact Section 9 pre-flight measurements for Configs A and B on 32^3 and 64^3."""
    rows = []
    by_grid: Dict[str, Any] = {}
    for M in grids:
        master = generate_master_realization(
            M=M, seed=seed, dx=dx, a_obs=a_obs, cutoff_lambda=cutoff_lambda
        )
        n_train = int(np.sum(master.mask_train))
        n_val = int(np.sum(master.mask_val))
        n_test = int(np.sum(master.mask_test))
        var_A = float(np.var(master.delta_det_A.astype(np.float64)))
        var_B = float(np.var(master.delta_det_B.astype(np.float64)))
        resid_d2 = master.delta_det_A.astype(np.float64) - master.delta_det_B.astype(np.float64)
        var_d2_resid = float(np.var(resid_d2))
        rms_d2_resid = float(np.sqrt(np.mean(resid_d2 * resid_d2)))

        grid_info: Dict[str, Any] = {
            "M": M,
            "L_box": M * dx,
            "n_voxels": M**3,
            "n_train": n_train,
            "n_val": n_val,
            "n_test": n_test,
            "var_delta_det_A": var_A,
            "var_delta_det_B": var_B,
            "var_d2_high_k_residual": var_d2_resid,
            "rms_d2_high_k_residual": rms_d2_resid,
            "configs": {},
        }
        for cfg in ("A", "B"):
            basis = build_fourier_basis(M=M, config_id=cfg, dx=dx, cutoff_lambda=cutoff_lambda)
            k_p1 = 6 + basis.k_modes
            k_p2 = 7 + basis.k_modes
            entry = {
                "M": M,
                "config": cfg,
                "cutoff_lambda": None if cfg == "A" else float(cutoff_lambda),
                "n_train": n_train,
                "n_val": n_val,
                "n_test": n_test,
                "k_modes": int(basis.k_modes),
                "n_half_space_complex": int(basis.n_pos),
                "k_pair1": int(k_p1),
                "k_pair2": int(k_p2),
                "rho_pair1": float(k_p1) / float(n_train),
                "rho_pair2": float(k_p2) / float(n_train),
                "var_delta_det_truth": var_A if cfg == "A" else var_B,
                "var_d2_high_k_residual": var_d2_resid if cfg == "B" else None,
            }
            grid_info["configs"][cfg] = entry
            rows.append(entry)
        by_grid[str(M)] = grid_info
    return {"seed": int(seed), "dx": float(dx), "cutoff_lambda": float(cutoff_lambda), "rows": rows, "by_grid": by_grid}


# ---------------------------------------------------------------------------
# Mixed-Precision v2 Model Bundle (Pair 1 & Pair 2, Config A & B)
# ---------------------------------------------------------------------------


class V2ModelBundle:
    """Container holding static grid, cosmology table, active Fourier basis, and v2 potentials."""

    def __init__(
        self,
        train_view: TrainingView,
        config_id: str,
        pair: int = 1,
        a_obs: float = A_OBS_DEFAULT,
        dx: float = DX_MPC_H,
        cutoff_lambda: float = LAMBDA_CUTOFF_DEFAULT,
        frozen_u_glob: Optional[np.ndarray] = None,
    ) -> None:
        if pair not in (1, 2):
            raise ValueError(f"pair must be 1 or 2, got {pair}")
        self.train_view = train_view
        self.M = int(train_view.M)
        self.config_id = str(config_id)
        self.pair = int(pair)
        self.sigma = float(train_view.sigma)
        self.sigma_min = self.sigma if pair == 1 else SIGMA_EPS_LOW_V2
        self.ell_max = -0.5 * math.log(2.0 * math.pi * (self.sigma_min**2))
        self.table: CosmologyTable = build_or_load_cosmology_table(a_obs=a_obs)
        self.grid: MeshGrid = build_mesh_grid(M=self.M, dx=dx)
        self.basis: FourierBasis = build_fourier_basis(
            M=self.M, config_id=config_id, dx=dx, cutoff_lambda=cutoff_lambda
        )
        self.d_glob = 6 if pair == 1 else 7
        self.k_modes = self.basis.k_modes
        self.frozen_u_glob = (
            None if frozen_u_glob is None else jnp.asarray(frozen_u_glob, dtype=jnp.float64)
        )
        self.active_dim = (0 if self.frozen_u_glob is not None else self.d_glob) + self.k_modes

    def forward_1lpt(self, state: V2ParamState) -> Tuple[jnp.ndarray, jnp.ndarray]:
        u_g = self.frozen_u_glob if self.frozen_u_glob is not None else state.u_glob
        om, s8, b1, b2, bs2, bn2 = u_glob_to_physical_tuple_v2(u_g[:6])
        xi_k = u_to_xik_f32(self.basis, state.u_field)
        return forward_1lpt_from_xik_f32(self.table, self.grid, om, s8, b1, b2, bs2, bn2, xi_k)

    def _ell_tv(self, state: V2ParamState, delta_det: jnp.ndarray) -> jnp.ndarray:
        if self.pair == 1:
            return ell_fixed_sigma_f64(
                self.train_view.y_train_val_masked, delta_det, sigma=self.sigma
            )
        u_g = self.frozen_u_glob if self.frozen_u_glob is not None else state.u_glob
        sig_eps = u_to_sigma_eps_v2(u_g[6])
        return ell_variable_sigma_f64(self.train_view.y_train_val_masked, delta_det, sig_eps)

    def _log_prior(self, state: V2ParamState) -> jnp.ndarray:
        if self.frozen_u_glob is not None:
            return log_prior_field_active(state.u_field)
        return log_prior_v2(state.u_glob, state.u_field, pair=self.pair)

    def ell_only_tv(self, state: V2ParamState) -> jnp.ndarray:
        delta_det, _ = self.forward_1lpt(state)
        return self._ell_tv(state, delta_det)

    def potential_bayes_with_ell(self, state: V2ParamState) -> Tuple[jnp.ndarray, jnp.ndarray]:
        """Exact Bayes potential E_B(theta) = -log Pi(theta) - sum_{i in train} ell_i(theta)."""
        delta_det, _ = self.forward_1lpt(state)
        ell_tv = self._ell_tv(state, delta_det)
        ll_train = jnp.sum(jnp.where(self.train_view.mask_train, ell_tv, 0.0))
        energy = -self._log_prior(state) - ll_train
        return energy, ell_tv

    def potential_pro_with_ell(
        self,
        state: V2ParamState,
        s_f64: jnp.ndarray,
        c_val: float,
    ) -> Tuple[jnp.ndarray, jnp.ndarray]:
        """Exact PrO tilted potential E_s(theta) = -log Pi(theta) - c sum_{i in train} exp(ell_i - s_i)."""
        delta_det, _ = self.forward_1lpt(state)
        ell_tv = self._ell_tv(state, delta_det)
        safe_diff = jnp.where(
            self.train_view.mask_train,
            jnp.clip(ell_tv - s_f64, -500.0, 500.0),
            0.0,
        )
        exp_terms = jnp.where(self.train_view.mask_train, jnp.exp(safe_diff), 0.0)
        u_s = -jnp.float64(c_val) * jnp.sum(exp_terms)
        energy = -self._log_prior(state) + u_s
        return energy, ell_tv

    def pack_active_f64(self, state: V2ParamState) -> jnp.ndarray:
        if self.frozen_u_glob is not None:
            return state.u_field.astype(jnp.float64)
        return jnp.concatenate(
            [state.u_glob.astype(jnp.float64), state.u_field.astype(jnp.float64)], axis=0
        )

    def unpack_active(self, vec: jnp.ndarray) -> V2ParamState:
        if self.frozen_u_glob is not None:
            return V2ParamState(
                u_glob=self.frozen_u_glob,
                u_field=vec.astype(jnp.float32),
            )
        return V2ParamState(
            u_glob=vec[: self.d_glob].astype(jnp.float64),
            u_field=vec[self.d_glob :].astype(jnp.float32),
        )


# ---------------------------------------------------------------------------
# Purely Diagonal Fourier--Kaiser + Global Mass Preconditioning (§6.2)
# ---------------------------------------------------------------------------


class V2DiagPrecond(NamedTuple):
    """Purely diagonal kinetic mass matrix M_kin = diag(m_glob, m_field) in active Fourier coords.

    Zero FFTs are needed for momentum sampling, drift updates, or kinetic energy.
    """

    m_glob: jnp.ndarray           # (d_g,) float64
    inv_m_glob: jnp.ndarray       # (d_g,) float64
    sqrt_m_glob: jnp.ndarray      # (d_g,) float64
    m_field: jnp.ndarray          # (k_modes,) float32
    inv_m_field: jnp.ndarray      # (k_modes,) float32
    sqrt_m_field: jnp.ndarray     # (k_modes,) float32


def compute_kaiser_lambda_active(
    bundle: V2ModelBundle,
    c_val: float = 1.0,
) -> np.ndarray:
    """Compute exact c-scaled Fourier--Kaiser mass spectrum Lambda_field(q; c) (no cap on c, §6.2)."""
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
    f_obs = jnp.float32(bundle.train_view.f_obs)
    inv_sig2 = jnp.float32(1.0 / (bundle.sigma**2))
    lam_mesh = (
        jnp.float32(1.0) + jnp.float32(float(c_val)) * f_obs * (b_k_fid * b_k_fid) * pm_fid * inv_sig2
    )
    lam_vec = mesh_spectrum_to_active_vec(bundle.basis, lam_mesh, dtype=jnp.float64)
    return np.asarray(lam_vec, dtype=np.float64)


def build_v2_diag_precond(
    bundle: V2ModelBundle,
    c_val: float = 1.0,
    m_glob: Optional[np.ndarray] = None,
    m_field: Optional[np.ndarray] = None,
) -> V2DiagPrecond:
    """Construct purely diagonal active-coordinate kinetic mass matrix."""
    if m_field is None:
        mf_np = compute_kaiser_lambda_active(bundle, c_val=c_val)
    else:
        mf_np = np.maximum(np.asarray(m_field, dtype=np.float64), 1.0e-4)

    if m_glob is None:
        scales = FIDUCIAL_U_SCALES_7_V2 if bundle.pair == 2 else FIDUCIAL_U_SCALES_6
        base_m = 1.0 / np.maximum(scales**2, 1.0e-4)
        prior_p = global_prior_precision_approx(bundle.pair)
        mg_np = prior_p + float(c_val) * np.maximum(base_m - prior_p, 0.0)
    else:
        mg_np = np.maximum(np.asarray(m_glob, dtype=np.float64), 1.0e-4)

    mg = jnp.asarray(mg_np, dtype=jnp.float64)
    mf = jnp.asarray(mf_np, dtype=jnp.float32)
    return V2DiagPrecond(
        m_glob=mg,
        inv_m_glob=1.0 / mg,
        sqrt_m_glob=jnp.sqrt(mg),
        m_field=mf,
        inv_m_field=jnp.float32(1.0) / mf,
        sqrt_m_field=jnp.sqrt(mf),
    )


def scale_bayes_global_mass_for_c(
    var_glob_bayes: np.ndarray,
    pair: int,
    c_val: float,
) -> np.ndarray:
    """Map Bayes global posterior variance to c-scaled PrO diagonal mass m_glob(c).

    At c = 1.0 this equals 1 / max(var_glob_bayes, 1e-5) identically; for c != 1.0 it scales
    the data precision (m_bayes - m_prior) by c so global and field curvatures stay matched.
    """
    m_bayes = 1.0 / np.maximum(np.asarray(var_glob_bayes, dtype=np.float64), 1.0e-5)
    m_prior = global_prior_precision_approx(pair)
    return np.maximum(m_prior + float(c_val) * np.maximum(m_bayes - m_prior, 0.0), m_prior)


def sample_diag_momentum_with_ke(
    key: jax.Array,
    precond: V2DiagPrecond,
    frozen_globals: bool = False,
) -> Tuple[V2ParamState, jnp.ndarray]:
    """Sample p ~ N(0, M_kin) and return exact float64 kinetic energy 0.5 * p^T M^{-1} p."""
    k1, k2 = jr.split(key)
    z_f = jr.normal(k2, precond.m_field.shape, dtype=jnp.float32)
    p_f = (z_f * precond.sqrt_m_field).astype(jnp.float32)
    ke = 0.5 * jnp.sum(z_f.astype(jnp.float64) ** 2)
    if frozen_globals:
        p_g = jnp.zeros_like(precond.m_glob)
    else:
        z_g = jr.normal(k1, precond.m_glob.shape, dtype=jnp.float64)
        p_g = z_g * precond.sqrt_m_glob
        ke = ke + 0.5 * jnp.sum(z_g * z_g)
    return V2ParamState(u_glob=p_g, u_field=p_f), ke


def diag_kinetic_energy_f64(
    p: V2ParamState,
    precond: V2DiagPrecond,
    frozen_globals: bool = False,
) -> jnp.ndarray:
    pf64 = p.u_field.astype(jnp.float64)
    ke = 0.5 * jnp.sum((pf64 * pf64) * precond.inv_m_field.astype(jnp.float64))
    if not frozen_globals:
        ke = ke + 0.5 * jnp.sum((p.u_glob * p.u_glob) * precond.inv_m_glob)
    return ke


# ---------------------------------------------------------------------------
# Leakage-Free Initializations (Kaiser-Wiener & Random Prior)
# ---------------------------------------------------------------------------


def kaiser_wiener_init_v2(
    bundle: V2ModelBundle,
    n_chains: int,
    seed: int = 0,
    jitter_globals: bool = True,
) -> V2ParamState:
    """Initialize active field modes from masked linear Kaiser posterior strictly on I_train."""
    M = bundle.M
    key = jr.key(61_000 + int(seed) * 19 + M * 7 + (0 if bundle.config_id == "A" else 1))
    D_fid, f_fid, logP_fid = eval_cosmology_f32(
        bundle.table, jnp.float64(FIDUCIAL_PHYS["Omega_m"])
    )
    pm_sqrt_fid = lin_power_mesh_sqrt_f32(
        bundle.grid, logP_fid, jnp.float32(FIDUCIAL_PHYS["sigma8"])
    )
    b1_fid = jnp.float32(FIDUCIAL_PHYS["b1"])
    b_k_fid = jnp.where(
        bundle.grid.k_valid,
        ((jnp.float32(1.0) + b1_fid) + f_fid * bundle.grid.mu_z_sq) * D_fid,
        jnp.float32(0.0),
    )
    f_obs = jnp.float32(bundle.train_view.f_obs)
    inv_sig2 = jnp.float32(1.0 / (bundle.sigma**2))
    lam_mesh = jnp.float32(1.0) + f_obs * (b_k_fid * b_k_fid) * (pm_sqrt_fid * pm_sqrt_fid) * inv_sig2

    # Leakage-free: ONLY y_train_masked enters Wiener mean
    y_tr_k = jnp.fft.rfftn(bundle.train_view.y_train_masked.astype(jnp.float32))
    mu_xi_k = (b_k_fid * pm_sqrt_fid * inv_sig2 / lam_mesh) * y_tr_k
    mu_u = xi_real_to_u_f32(bundle.basis, jnp.fft.irfftn(mu_xi_k, s=(M, M, M)))
    lam_active = mesh_spectrum_to_active_vec(bundle.basis, lam_mesh, dtype=jnp.float32)

    k_f, k_g = jr.split(key)
    eps_f = jr.normal(k_f, (n_chains, bundle.k_modes), dtype=jnp.float32)
    u_field_bank = (mu_u[None, :] + eps_f / jnp.sqrt(lam_active)[None, :]).astype(jnp.float32)

    u_fid = jnp.asarray(
        physical_to_u_glob_v2(FIDUCIAL_PHYS, pair=bundle.pair, sigma_eps=bundle.sigma),
        dtype=jnp.float64,
    )
    if jitter_globals and bundle.frozen_u_glob is None:
        scales = jnp.asarray(
            FIDUCIAL_U_SCALES_7_V2 if bundle.pair == 2 else FIDUCIAL_U_SCALES_6,
            dtype=jnp.float64,
        )
        u_glob_bank = u_fid[None, :] + 0.25 * scales[None, :] * jr.normal(
            k_g, (n_chains, bundle.d_glob), dtype=jnp.float64
        )
    elif bundle.frozen_u_glob is not None:
        u_glob_bank = jnp.broadcast_to(bundle.frozen_u_glob[None, :], (n_chains, bundle.d_glob))
    else:
        u_glob_bank = jnp.broadcast_to(u_fid[None, :], (n_chains, bundle.d_glob))

    return V2ParamState(u_glob=u_glob_bank, u_field=u_field_bank)


def sample_prior_bank_v2(
    bundle: V2ModelBundle,
    n_particles: int,
    seed: int = 0,
) -> V2ParamState:
    """Draw N independent particles directly from the exact prior Pi(theta) (§6.2 random_prior)."""
    rng = np.random.default_rng(71_000 + int(seed) * 29 + bundle.M * 11 + (0 if bundle.config_id == "A" else 3))

    def _trunc_norm(mu: float, sd: float, lo: float, hi: float, n: int) -> np.ndarray:
        out = []
        while len(out) < n:
            cand = rng.normal(mu, sd, size=max(n * 4, 16))
            ok = cand[(cand > lo + 1e-6) & (cand < hi - 1e-6)]
            out.extend(ok.tolist())
        return np.asarray(out[:n], dtype=np.float64)

    om = _trunc_norm(MU_OM, SD_OM, OMEGA_M_LOW, OMEGA_M_HIGH, n_particles)
    s8 = _trunc_norm(MU_S8, SD_S8, 0.0, math.inf, n_particles)
    b1 = rng.normal(MU_B1, SD_B1, size=n_particles)
    b2 = rng.normal(0.0, SD_B_HIGHER, size=n_particles)
    bs2 = rng.normal(0.0, SD_B_HIGHER, size=n_particles)
    bn2 = rng.normal(0.0, SD_B_HIGHER, size=n_particles)
    sig_eps = rng.uniform(SIGMA_EPS_LOW_V2 + 1e-4, SIGMA_EPS_HIGH_V2 - 1e-4, size=n_particles)

    u_rows = []
    for i in range(n_particles):
        phys_i = {
            "Omega_m": float(om[i]),
            "sigma8": float(s8[i]),
            "b1": float(b1[i]),
            "b2": float(b2[i]),
            "bs2": float(bs2[i]),
            "bn2": float(bn2[i]),
        }
        u_rows.append(
            physical_to_u_glob_v2(phys_i, pair=bundle.pair, sigma_eps=float(sig_eps[i]))
        )
    u_glob_np = np.stack(u_rows, axis=0)
    u_field_np = rng.standard_normal((n_particles, bundle.k_modes)).astype(np.float32)

    if bundle.frozen_u_glob is not None:
        u_glob_j = jnp.broadcast_to(bundle.frozen_u_glob[None, :], (n_particles, bundle.d_glob))
    else:
        u_glob_j = jnp.asarray(u_glob_np, dtype=jnp.float64)
    return V2ParamState(u_glob=u_glob_j, u_field=jnp.asarray(u_field_np, dtype=jnp.float32))
