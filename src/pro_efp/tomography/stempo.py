"""STEMPO Real-Data Dynamic X-Ray Tomography Loader & Fan-Beam Forward Model (Spec §4).

Source: T. Heikkila (University of Helsinki), Zenodo DOI 10.5281/zenodo.8239013,
arXiv 2209.12471 (CC BY 4.0). 2D binning-32 files:
  - stempo_static_2d_b32.mat   (MATLAB v5, 360 x 70 static control)
  - stempo_seq8x45_2d_b32.mat  (MATLAB v7.3 HDF5, 8 rotations x 45 directions x 70 detectors)
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Literal, Optional, Sequence, Tuple

import jax.experimental.sparse as jsparse
import jax.numpy as jnp
import numpy as np
from scipy import io as sio
from scipy import sparse as sp

from pro_efp.tomography.model import (
    M_TRUE_DEFAULT,
    Q_QUAD_DEFAULT,
    TomographyDataset,
    TomographyModel,
    get_prior_eigenvalues,
)

# ---------------------------------------------------------------------------
# STEMPO Fan-Beam Geometry Constants (Verified against .mat & geometries.csv)
# ---------------------------------------------------------------------------

STEMPO_SOD_MM = 410.66
STEMPO_SDD_MM = 553.74
STEMPO_N_DET = 70
STEMPO_DELTA_DET_MM = 1.6  # 0.05 mm * binning 32
STEMPO_L_DET_MM = STEMPO_N_DET * STEMPO_DELTA_DET_MM  # 112.0 mm
STEMPO_L_OMEGA_MM = STEMPO_L_DET_MM * (STEMPO_SOD_MM / STEMPO_SDD_MM)  # ~83.0605 mm
STEMPO_N_DIRS = 45
STEMPO_N_ROTS = 8

# Spec §4.4 direction splits (out of 45 directions at 8-deg spacing: 0, 8, ..., 352 deg)
STEMPO_TEST_DIR_IDXS: Tuple[int, ...] = (2, 7, 12, 17, 22, 27, 32, 37, 42)
STEMPO_VAL_DIR_IDXS: Tuple[int, ...] = (4, 14, 24, 34, 44)
STEMPO_TRAIN_DIR_IDXS: Tuple[int, ...] = tuple(
    a
    for a in range(STEMPO_N_DIRS)
    if a not in STEMPO_TEST_DIR_IDXS and a not in STEMPO_VAL_DIR_IDXS
)


@dataclass(frozen=True)
class StempoRawData:
    """Loaded STEMPO 2D binning-32 static and dynamic sinograms."""

    sino_static_360: np.ndarray     # (360, 70) angles 0..359 deg
    sino_static_45: np.ndarray      # (1, 45, 70) projections i % 8 == 0
    sino_dyn_8x45: np.ndarray       # (8, 45, 70) 8 rotations x 45 directions
    dir_angles_deg: np.ndarray      # (45,) = [0, 8, 16, ..., 352]
    sod_mm: float
    sdd_mm: float
    delta_det_mm: float


def load_stempo_raw(data_dir: str | Path = "data/stempo") -> StempoRawData:
    """Load STEMPO static (v5 .mat) and dynamic seq8x45 (v7.3 HDF5 .mat or .npz cache)."""
    d = Path(data_dir)
    static_path = d / "stempo_static_2d_b32.mat"
    dyn_path = d / "stempo_seq8x45_2d_b32.mat"
    npz_cache = d / "stempo_seq8x45_2d_b32.npz"

    m_st = sio.loadmat(str(static_path), squeeze_me=True, struct_as_record=False)
    ct_st = m_st["CtData"]
    sino_st_360 = np.asarray(ct_st.sinogram, dtype=np.float64)
    if sino_st_360.shape != (360, STEMPO_N_DET):
        raise ValueError(f"Unexpected static sinogram shape: {sino_st_360.shape}")
    sino_st_45 = sino_st_360[0::8, :][None, :, :]  # (1, 45, 70)

    sod = float(ct_st.parameters.distanceSourceOrigin)
    sdd = float(ct_st.parameters.distanceSourceDetector)
    delta_det = float(ct_st.parameters.pixelSizePost)

    if dyn_path.exists():
        try:
            import h5py

            with h5py.File(str(dyn_path), "r") as f:
                sino_dyn = np.array(f["CtData/sinogram"], dtype=np.float64)
            if sino_dyn.shape == (STEMPO_N_DET, 360):
                sino_dyn = sino_dyn.T
        except ImportError:
            if not npz_cache.exists():
                raise ImportError(
                    "h5py is required to read MATLAB v7.3 file stempo_seq8x45_2d_b32.mat "
                    "(or provide pre-converted stempo_seq8x45_2d_b32.npz)."
                )
            sino_dyn = np.asarray(np.load(str(npz_cache))["sinogram"], dtype=np.float64)
    elif npz_cache.exists():
        sino_dyn = np.asarray(np.load(str(npz_cache))["sinogram"], dtype=np.float64)
    else:
        raise FileNotFoundError(f"Missing STEMPO dynamic data at {dyn_path}")

    if sino_dyn.shape != (360, STEMPO_N_DET):
        raise ValueError(f"Unexpected dynamic sinogram shape: {sino_dyn.shape}")
    sino_dyn_8x45 = sino_dyn.reshape((STEMPO_N_ROTS, STEMPO_N_DIRS, STEMPO_N_DET))
    dir_angles_deg = 8.0 * np.arange(STEMPO_N_DIRS, dtype=np.float64)

    return StempoRawData(
        sino_static_360=sino_st_360,
        sino_static_45=sino_st_45,
        sino_dyn_8x45=sino_dyn_8x45,
        dir_angles_deg=dir_angles_deg,
        sod_mm=sod,
        sdd_mm=sdd,
        delta_det_mm=delta_det,
    )


# ---------------------------------------------------------------------------
# Fan-Beam Ray Matrix Builder (Neumann-Clamped Bilinear Quadrature, Spec §4.2)
# ---------------------------------------------------------------------------


def get_stempo_ray_coords(
    dir_idxs: Sequence[int],
    angle_sign: float = -1.0,
    delta_det_mm: float = STEMPO_DELTA_DET_MM,
    n_det: int = STEMPO_N_DET,
    normalize_p: bool = True,
) -> np.ndarray:
    """Return (J, 2) array of (theta_rad, p) coordinates for GP-Sinogram / PrO-GP.

    If `normalize_p=True`, detector coordinate p_b is divided by total detector
    width D * delta_det (112 mm) so p_norm lies in [-0.5, 0.5], matching the
    lengthscale range of `pro_gp.fit_gp_sinogram`.
    """
    angles_deg = 8.0 * np.asarray(dir_idxs, dtype=np.float64)
    thetas = float(angle_sign) * np.deg2rad(angles_deg)
    p_mm = (np.arange(n_det, dtype=np.float64) - 0.5 * (n_det - 1)) * float(delta_det_mm)
    p_coord = p_mm / (float(n_det) * float(delta_det_mm)) if normalize_p else p_mm
    tt, pp = np.meshgrid(thetas, p_coord, indexing="ij")
    return np.stack([tt.ravel(), pp.ravel()], axis=-1)


def build_fanbeam_ray_matrix_csr(
    M: int,
    dir_idxs: Sequence[int],
    angle_sign: float = -1.0,
    q_quad: int = Q_QUAD_DEFAULT,
    sod_mm: float = STEMPO_SOD_MM,
    sdd_mm: float = STEMPO_SDD_MM,
    delta_det_mm: float = STEMPO_DELTA_DET_MM,
    n_det: int = STEMPO_N_DET,
) -> Tuple[sp.csr_matrix, np.ndarray]:
    """Build continuum-normalized fan-beam sparse CSR ray matrix W^{(M)} of shape (J, M^2).

    Implements Spec §4.2 verbatim with lengths in mm and Neumann-clamped bilinear
    interpolation on [0, 1]^2 (exact mesh-invariant chord lengths sum_k W_{j,k}
    across all M = 32..512).
    """
    L_omega = float(n_det) * float(delta_det_mm) * (float(sod_mm) / float(sdd_mm))
    odd_mm = float(sdd_mm) - float(sod_mm)
    coords_norm = get_stempo_ray_coords(
        dir_idxs, angle_sign=angle_sign, delta_det_mm=delta_det_mm, n_det=n_det, normalize_p=True
    )
    coords_mm = get_stempo_ray_coords(
        dir_idxs, angle_sign=angle_sign, delta_det_mm=delta_det_mm, n_det=n_det, normalize_p=False
    )
    J = coords_mm.shape[0]
    tq = (np.arange(q_quad, dtype=np.float64) + 0.5) / float(q_quad)  # (Q,)

    rows_list = []
    cols_list = []
    vals_list = []
    chunk_size = 128

    for start in range(0, J, chunk_size):
        end = min(J, start + chunk_size)
        sub = coords_mm[start:end]  # (C, 2): (theta_rad, p_mm)
        th = sub[:, 0:1]            # (C, 1)
        p_b = sub[:, 1:2]           # (C, 1)
        ct, st = np.cos(th), np.sin(th)

        # Source s_i = SOD * e_i, detector d_{i,b} = -ODD * e_i + p_b * e_i^perp
        sx = sod_mm * ct
        sy = sod_mm * st
        dx = -odd_mm * ct - p_b * st
        dy = -odd_mm * st + p_b * ct

        vx = dx - sx  # (C, 1)
        vy = dy - sy
        ray_len = np.sqrt(vx * vx + vy * vy)  # (C, 1) in mm
        dt_mm = ray_len / float(q_quad)       # (C, 1)

        # Segment nodes x_q = s_i + t_q (d_{i,b} - s_i), mapped to xi in [0, 1]^2
        xi_x = (sx + vx * tq[None, :]) / L_omega + 0.5  # (C, Q)
        xi_y = (sy + vy * tq[None, :]) / L_omega + 0.5  # (C, Q)

        inside = (xi_x >= 0.0) & (xi_x <= 1.0) & (xi_y >= 0.0) & (xi_y <= 1.0)
        r_idx, q_idx = np.nonzero(inside)
        if len(r_idx) == 0:
            continue
        xm = xi_x[r_idx, q_idx]
        ym = xi_y[r_idx, q_idx]
        w_node = dt_mm[r_idx, 0]
        global_r = r_idx + start

        # Cell-center coords clamped to [0, M-1] (Neumann boundary strip)
        ux = np.clip(xm * float(M) - 0.5, 0.0, float(M - 1))
        uy = np.clip(ym * float(M) - 0.5, 0.0, float(M - 1))
        i0 = np.minimum(np.floor(ux).astype(np.int32), M - 2)
        j0 = np.minimum(np.floor(uy).astype(np.int32), M - 2)
        fx = ux - i0
        fy = uy - j0
        i1 = i0 + 1
        j1 = j0 + 1

        c00 = i0 * M + j0
        c10 = i1 * M + j0
        c01 = i0 * M + j1
        c11 = i1 * M + j1

        rows_list.extend([global_r, global_r, global_r, global_r])
        cols_list.extend([c00, c10, c01, c11])
        vals_list.extend(
            [
                w_node * (1.0 - fx) * (1.0 - fy),
                w_node * fx * (1.0 - fy),
                w_node * (1.0 - fx) * fy,
                w_node * fx * fy,
            ]
        )

    rows = np.concatenate(rows_list)
    cols = np.concatenate(cols_list)
    vals = np.concatenate(vals_list)
    W = sp.coo_matrix((vals, (rows, cols)), shape=(J, M * M), dtype=np.float64).tocsr()
    W.sum_duplicates()
    return W, coords_norm


def compute_stempo_mu0(
    raw: StempoRawData,
    angle_sign: float = -1.0,
    train_dir_idxs: Sequence[int] = STEMPO_TRAIN_DIR_IDXS,
    M_ref: int = 64,
    min_chord_mm: float = 1.0,
) -> float:
    """Compute mu0 (mm^-1) as median over static training rays of y_i / chord_length_i (Spec §4.3)."""
    W_tr, _ = build_fanbeam_ray_matrix_csr(
        M_ref,
        train_dir_idxs,
        angle_sign=angle_sign,
        sod_mm=raw.sod_mm,
        sdd_mm=raw.sdd_mm,
        delta_det_mm=raw.delta_det_mm,
    )
    chords = np.asarray(W_tr.sum(axis=1)).ravel()
    y_tr = raw.sino_static_45[0, list(train_dir_idxs), :].ravel()
    valid = chords >= min_chord_mm
    ratios = y_tr[valid] / chords[valid]
    return float(np.median(ratios))


@dataclass(frozen=True)
class StempoDatasetSpec:
    """Full STEMPO split specification compatible with TomographyDataset & TomographyModel."""

    mode: Literal["dynamic", "static"]
    angle_sign: float
    train_dir_idxs: Tuple[int, ...]
    val_dir_idxs: Tuple[int, ...]
    test_dir_idxs: Tuple[int, ...]
    train_rotations: Tuple[int, ...]
    dataset: TomographyDataset
    raw: StempoRawData


def build_stempo_dataset(
    raw: StempoRawData,
    mode: Literal["dynamic", "static"] = "dynamic",
    sigma: float = 0.020,
    mu0: Optional[float] = None,
    angle_sign: float = -1.0,
    train_rotations: Optional[Sequence[int]] = None,
    train_dir_idxs: Sequence[int] = STEMPO_TRAIN_DIR_IDXS,
    val_dir_idxs: Sequence[int] = STEMPO_VAL_DIR_IDXS,
    test_dir_idxs: Sequence[int] = STEMPO_TEST_DIR_IDXS,
) -> StempoDatasetSpec:
    """Assemble a TomographyDataset for STEMPO (static control or dynamic seq8x45)."""
    tr_dirs = tuple(int(a) for a in train_dir_idxs)
    va_dirs = tuple(int(a) for a in val_dir_idxs)
    te_dirs = tuple(int(a) for a in test_dir_idxs)

    if mu0 is None:
        mu0 = compute_stempo_mu0(raw, angle_sign=angle_sign, train_dir_idxs=STEMPO_TRAIN_DIR_IDXS)

    if mode == "static":
        tr_rots = (0,)
        y_tr = raw.sino_static_45[:, list(tr_dirs), :].reshape((1, -1))
        y_va = raw.sino_static_45[:, list(va_dirs), :].reshape((1, -1))
        y_te = raw.sino_static_45[:, list(te_dirs), :].reshape((1, -1))
        u_tr = np.zeros(1, dtype=np.float64)
        u_va = np.zeros(1, dtype=np.float64)
        u_te = np.zeros(1, dtype=np.float64)
    elif mode == "dynamic":
        tr_rots = tuple(range(STEMPO_N_ROTS)) if train_rotations is None else tuple(int(k) for k in train_rotations)
        y_tr = raw.sino_dyn_8x45[list(tr_rots)][:, list(tr_dirs), :].reshape((len(tr_rots), -1))
        y_va = raw.sino_dyn_8x45[:, list(va_dirs), :].reshape((STEMPO_N_ROTS, -1))
        y_te = raw.sino_dyn_8x45[:, list(te_dirs), :].reshape((STEMPO_N_ROTS, -1))
        u_tr = np.asarray(tr_rots, dtype=np.float64)
        u_va = np.arange(STEMPO_N_ROTS, dtype=np.float64)
        u_te = np.arange(STEMPO_N_ROTS, dtype=np.float64)
    else:
        raise ValueError(f"Unknown STEMPO mode: {mode}")

    x_tr = get_stempo_ray_coords(tr_dirs, angle_sign=angle_sign, delta_det_mm=raw.delta_det_mm)
    x_va = get_stempo_ray_coords(va_dirs, angle_sign=angle_sign, delta_det_mm=raw.delta_det_mm)
    x_te = get_stempo_ray_coords(te_dirs, angle_sign=angle_sign, delta_det_mm=raw.delta_det_mm)

    ds = TomographyDataset(
        scenario=f"STEMPO-{mode}",
        motion_mode="static" if mode == "static" else "sinusoidal",
        sigma=float(sigma),
        mu0=float(mu0),
        s_train=int(y_tr.shape[0]),
        s_val=int(y_va.shape[0]),
        s_test=int(y_te.shape[0]),
        seed_data=0,
        m_true=M_TRUE_DEFAULT,
        y_train=y_tr,
        y_val=y_va,
        y_test=y_te,
        f_train_true=y_tr,
        f_val_true=y_va,
        f_test_true=y_te,
        u_train=u_tr,
        u_val=u_va,
        u_test=u_te,
        x_train=x_tr,
        x_val=x_va,
        x_test=x_te,
        oracle_f_test=np.empty((0, y_te.shape[1]), dtype=np.float64),
        oracle_f_val=np.empty((0, y_va.shape[1]), dtype=np.float64),
        oracle_u=np.empty((0,), dtype=np.float64),
    )

    return StempoDatasetSpec(
        mode=mode,
        angle_sign=float(angle_sign),
        train_dir_idxs=tr_dirs,
        val_dir_idxs=va_dirs,
        test_dir_idxs=te_dirs,
        train_rotations=tr_rots,
        dataset=ds,
        raw=raw,
    )


def build_stempo_model(
    spec: StempoDatasetSpec,
    M: int,
    q_quad: int = Q_QUAD_DEFAULT,
    use_sparse: Optional[bool] = None,
    fast_f32_ops: Optional[bool] = None,
    sigma_prior: float = 0.65,
    forward_mode: Literal["linear", "linear_signed"] = "linear",
) -> TomographyModel:
    """Build mesh-M TomographyModel for STEMPO with fan-beam ray matrix & linear-in-exp(theta) forward map."""
    if fast_f32_ops is None:
        fast_f32_ops = M >= 256
    if use_sparse is None:
        use_sparse = False

    ds = spec.dataset
    lam_np = get_prior_eigenvalues(M, m_true=ds.m_true, sigma_prior=sigma_prior)
    sqrt_lam_np = np.sqrt(lam_np)

    W_tr_csr, _ = build_fanbeam_ray_matrix_csr(
        M,
        spec.train_dir_idxs,
        angle_sign=spec.angle_sign,
        q_quad=q_quad,
        sod_mm=spec.raw.sod_mm,
        sdd_mm=spec.raw.sdd_mm,
        delta_det_mm=spec.raw.delta_det_mm,
    )
    W_va_csr, _ = build_fanbeam_ray_matrix_csr(
        M,
        spec.val_dir_idxs,
        angle_sign=spec.angle_sign,
        q_quad=q_quad,
        sod_mm=spec.raw.sod_mm,
        sdd_mm=spec.raw.sdd_mm,
        delta_det_mm=spec.raw.delta_det_mm,
    )
    W_te_csr, _ = build_fanbeam_ray_matrix_csr(
        M,
        spec.test_dir_idxs,
        angle_sign=spec.angle_sign,
        q_quad=q_quad,
        sod_mm=spec.raw.sod_mm,
        sdd_mm=spec.raw.sdd_mm,
        delta_det_mm=spec.raw.delta_det_mm,
    )

    w_dtype = jnp.float32 if fast_f32_ops else jnp.float64
    w_np_dtype = np.float32 if fast_f32_ops else np.float64

    def _to_jax_op(W_csr: sp.csr_matrix):
        if use_sparse:
            return jsparse.BCOO.from_scipy_sparse(W_csr.astype(w_np_dtype))
        return jnp.asarray(W_csr.toarray(), dtype=w_dtype)

    return TomographyModel(
        M=int(M),
        mu0=float(ds.mu0),
        sigma=float(ds.sigma),
        use_sparse=bool(use_sparse),
        fast_f32_ops=bool(fast_f32_ops),
        sqrt_lam=jnp.asarray(sqrt_lam_np, dtype=jnp.float64),
        sqrt_lam_f32=jnp.asarray(sqrt_lam_np, dtype=jnp.float32),
        lam=jnp.asarray(lam_np, dtype=jnp.float64),
        W_train=_to_jax_op(W_tr_csr),
        W_val=_to_jax_op(W_va_csr),
        W_test=_to_jax_op(W_te_csr),
        W_train_csr=W_tr_csr,
        W_val_csr=W_va_csr,
        W_test_csr=W_te_csr,
        y_train=jnp.asarray(ds.y_train, dtype=jnp.float64),
        y_val=jnp.asarray(ds.y_val, dtype=jnp.float64),
        y_test=jnp.asarray(ds.y_test, dtype=jnp.float64),
        forward_mode=forward_mode,
    )
