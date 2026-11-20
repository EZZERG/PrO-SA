"""Physical forward-model primitives matching `flbench` (`arXiv:2504.20130`) in strict `float32`.

All 3D field arrays, wavevectors, FFT inputs/outputs, and CIC painting execute strictly in
`jnp.float32` / `jnp.complex64` (Operating Rule 4), while cosmology tables are constructed
directly from `flbench`'s Planck18 `jax_cosmo` linear matter power spectrum and `jaxpm`
growth-factor ODEs.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import math
from typing import NamedTuple, Tuple

import jax
import jax.numpy as jnp
import numpy as np
from scipy.interpolate import CubicSpline

from flbench.bricks import Planck18
from jaxpm.growth import _growth_factor_ODE
import jax_cosmo as jc

from pro_efp.field_level.jax_setup import get_cache_dir

# Survey & cosmology constants (§2.1, §2.2)
DX_MPC_H: float = 10.0
V_CELL_MPC_H3: float = DX_MPC_H**3  # 1000.0 (Mpc/h)^3
N_BAR_GXY: float = 1.0e-3           # (h / Mpc)^3
N_BAR_CELL: float = N_BAR_GXY * V_CELL_MPC_H3  # 1.0 galaxy / voxel
SIGMA_NOMINAL: float = 1.0 / math.sqrt(N_BAR_CELL)  # 1.0
A_OBS_DEFAULT: float = 0.5          # flbench default a_obs = 0.5 (z_obs = 1.0)
OMEGA_B_PLANCK18: float = float(Planck18.keywords["Omega_b"])  # 0.0490
OMEGA_M_LOW: float = 0.05
OMEGA_M_HIGH: float = 1.00
N_K_INTERP: int = 256
N_OM_TABLE: int = 513


class CosmologyTable(NamedTuple):
    """Exact C^2 cubic-spline lookup of Planck18 D(a_obs), f(a_obs), and log P_L(k | Omega_m, sigma8=1)."""

    a_obs: float
    omega_b: float
    u_min: float
    u_max: float
    du: float
    n_intervals: int
    ks: jnp.ndarray          # (256,) float64
    c_D: jnp.ndarray         # (4, 512) float64
    c_f: jnp.ndarray         # (4, 512) float64
    c_logP: jnp.ndarray      # (4, 512, 256) float32


@lru_cache(maxsize=4)
def build_or_load_cosmology_table(
    a_obs: float = A_OBS_DEFAULT,
    n_om: int = N_OM_TABLE,
    n_k: int = N_K_INTERP,
) -> CosmologyTable:
    """Build (or load from disk cache) exact cubic splines from `flbench`/`jax_cosmo`/`jaxpm`."""
    cache_path = get_cache_dir() / f"cosmo_table_a{a_obs:.4f}_nom{n_om}_nk{n_k}.npz"
    u_min = math.log(OMEGA_M_LOW - OMEGA_B_PLANCK18)
    u_max = math.log(OMEGA_M_HIGH - OMEGA_B_PLANCK18)
    u_grid = np.linspace(u_min, u_max, n_om, dtype=np.float64)
    du = float(u_grid[1] - u_grid[0])
    ks_np = np.logspace(-4.0, 1.0, n_k, dtype=np.float64)

    if cache_path.exists():
        data = np.load(cache_path)
        return CosmologyTable(
            a_obs=float(a_obs),
            omega_b=OMEGA_B_PLANCK18,
            u_min=u_min,
            u_max=u_max,
            du=du,
            n_intervals=n_om - 1,
            ks=jnp.asarray(data["ks"], dtype=jnp.float64),
            c_D=jnp.asarray(data["c_D"], dtype=jnp.float64),
            c_f=jnp.asarray(data["c_f"], dtype=jnp.float64),
            c_logP=jnp.asarray(data["c_logP"], dtype=jnp.float32),
        )

    ks_j = jnp.asarray(ks_np, dtype=jnp.float64)

    @jax.jit
    def _eval_one(om: jnp.ndarray):
        cosmo = Planck18(Omega_c=om - OMEGA_B_PLANCK18, sigma8=1.0)
        cosmo._workspace = {}
        _growth_factor_ODE(cosmo, jnp.atleast_1d(jnp.float64(1.0)), log10_amin=-3, steps=128)
        cache = cosmo._workspace["background.growth_factor"]
        D_val = jnp.interp(a_obs, cache["a"], cache["g"])
        f_val = jnp.interp(a_obs, cache["a"], cache["f"])
        logP_val = jnp.log(jc.power.linear_matter_power(cosmo, ks_j, a=1.0))
        return D_val, f_val, logP_val

    om_grid = OMEGA_B_PLANCK18 + np.exp(u_grid)
    D_vals, f_vals, logP_vals = jax.vmap(_eval_one)(jnp.asarray(om_grid, dtype=jnp.float64))
    D_np = np.asarray(D_vals, dtype=np.float64)
    f_np = np.asarray(f_vals, dtype=np.float64)
    logP_np = np.asarray(logP_vals, dtype=np.float64)

    cs_D = CubicSpline(u_grid, D_np)
    cs_f = CubicSpline(u_grid, f_np)
    cs_logP = CubicSpline(u_grid, logP_np, axis=0)

    c_D_np = np.asarray(cs_D.c, dtype=np.float64)
    c_f_np = np.asarray(cs_f.c, dtype=np.float64)
    c_logP_np = np.asarray(cs_logP.c, dtype=np.float32)

    tmp_path = cache_path.with_suffix(".tmp.npz")
    np.savez(tmp_path, ks=ks_np, c_D=c_D_np, c_f=c_f_np, c_logP=c_logP_np)
    tmp_path.replace(cache_path)

    return CosmologyTable(
        a_obs=float(a_obs),
        omega_b=OMEGA_B_PLANCK18,
        u_min=u_min,
        u_max=u_max,
        du=du,
        n_intervals=n_om - 1,
        ks=jnp.asarray(ks_np, dtype=jnp.float64),
        c_D=jnp.asarray(c_D_np, dtype=jnp.float64),
        c_f=jnp.asarray(c_f_np, dtype=jnp.float64),
        c_logP=jnp.asarray(c_logP_np, dtype=jnp.float32),
    )


def eval_cosmology_f32(
    table: CosmologyTable,
    omega_m: jnp.ndarray,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Evaluate (D(a_obs), f(a_obs), log P_L(k | Omega_m, sigma8=1)) as float32 via C^2 spline."""
    om_safe = jnp.clip(
        jnp.asarray(omega_m, dtype=jnp.float64),
        OMEGA_M_LOW + 1e-8,
        OMEGA_M_HIGH - 1e-8,
    )
    u = jnp.log(om_safe - table.omega_b)
    pos = (u - table.u_min) / table.du
    idx = jnp.clip(jnp.floor(pos).astype(jnp.int32), 0, table.n_intervals - 1)
    t = u - (table.u_min + idx.astype(jnp.float64) * table.du)

    cD = table.c_D[:, idx]
    D_val = ((cD[0] * t + cD[1]) * t + cD[2]) * t + cD[3]

    cf = table.c_f[:, idx]
    f_val = ((cf[0] * t + cf[1]) * t + cf[2]) * t + cf[3]

    t32 = t.astype(jnp.float32)
    clp = table.c_logP[:, idx, :]  # (4, 256) float32
    logP_1d = ((clp[0] * t32 + clp[1]) * t32 + clp[2]) * t32 + clp[3]

    return D_val.astype(jnp.float32), f_val.astype(jnp.float32), logP_1d


def eval_growth_and_pm_sqrt_f32(
    table: CosmologyTable,
    grid: MeshGrid,
    omega_m: jnp.ndarray,
    sigma8: jnp.ndarray,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Evaluate (D(a_obs), f(a_obs), sqrt(P_L(k)/V_cell)) in float32 with scatter-free custom VJP.

    Standard autodiff through `logP_1d[grid.k_idx_lo]` produces an M^3-thread atomic `scatter_add`
    into 256 addresses; this exact custom VJP replaces it with a pure parallel sum reduction
    directly onto the two scalars `(omega_m, sigma8)` with zero approximation.
    """
    om_f64 = jnp.asarray(omega_m, dtype=jnp.float64)
    s8_f64 = jnp.asarray(sigma8, dtype=jnp.float64)

    # Smooth D(a_obs) and f(a_obs) have tiny 1D tables; normal autodiff is already instant
    om_safe = jnp.clip(om_f64, OMEGA_M_LOW + 1e-8, OMEGA_M_HIGH - 1e-8)
    u = jnp.log(om_safe - table.omega_b)
    pos = (u - table.u_min) / table.du
    idx = jnp.clip(jnp.floor(pos).astype(jnp.int32), 0, table.n_intervals - 1)
    t = u - (table.u_min + idx.astype(jnp.float64) * table.du)

    cD = table.c_D[:, idx]
    D_val = (((cD[0] * t + cD[1]) * t + cD[2]) * t + cD[3]).astype(jnp.float32)

    cf = table.c_f[:, idx]
    f_val = (((cf[0] * t + cf[1]) * t + cf[2]) * t + cf[3]).astype(jnp.float32)

    inv_sqrt_vcell = jnp.float32(1.0 / math.sqrt(grid.V_cell))

    @jax.custom_vjp
    def _pm_sqrt_op(om_in: jnp.ndarray, s8_in: jnp.ndarray) -> jnp.ndarray:
        om_s = jnp.clip(om_in, OMEGA_M_LOW + 1e-8, OMEGA_M_HIGH - 1e-8)
        u_s = jnp.log(om_s - table.omega_b)
        p_s = (u_s - table.u_min) / table.du
        i_s = jnp.clip(jnp.floor(p_s).astype(jnp.int32), 0, table.n_intervals - 1)
        t_s = (u_s - (table.u_min + i_s.astype(jnp.float64) * table.du)).astype(jnp.float32)
        clp = table.c_logP[:, i_s, :]
        lp1d = ((clp[0] * t_s + clp[1]) * t_s + clp[2]) * t_s + clp[3]
        lp_mesh = (jnp.float32(1.0) - grid.k_alpha) * lp1d[grid.k_idx_lo] + grid.k_alpha * lp1d[grid.k_idx_hi]
        return jnp.where(
            grid.k_valid,
            jnp.exp(jnp.float32(0.5) * lp_mesh) * (s8_in.astype(jnp.float32) * inv_sqrt_vcell),
            jnp.float32(0.0),
        ).astype(jnp.float32)

    def _pm_sqrt_fwd(om_in: jnp.ndarray, s8_in: jnp.ndarray):
        om_s = jnp.clip(om_in, OMEGA_M_LOW + 1e-8, OMEGA_M_HIGH - 1e-8)
        u_s = jnp.log(om_s - table.omega_b)
        p_s = (u_s - table.u_min) / table.du
        i_s = jnp.clip(jnp.floor(p_s).astype(jnp.int32), 0, table.n_intervals - 1)
        t_s = (u_s - (table.u_min + i_s.astype(jnp.float64) * table.du)).astype(jnp.float32)
        clp = table.c_logP[:, i_s, :]
        lp1d = ((clp[0] * t_s + clp[1]) * t_s + clp[2]) * t_s + clp[3]
        dlp1d = (jnp.float32(3.0) * clp[0] * t_s + jnp.float32(2.0) * clp[1]) * t_s + clp[2]
        lp_mesh = (jnp.float32(1.0) - grid.k_alpha) * lp1d[grid.k_idx_lo] + grid.k_alpha * lp1d[grid.k_idx_hi]
        out = jnp.where(
            grid.k_valid,
            jnp.exp(jnp.float32(0.5) * lp_mesh) * (s8_in.astype(jnp.float32) * inv_sqrt_vcell),
            jnp.float32(0.0),
        ).astype(jnp.float32)
        in_bounds = (om_in > OMEGA_M_LOW + 1e-8) & (om_in < OMEGA_M_HIGH - 1e-8)
        du_dom = jnp.where(in_bounds, 1.0 / (om_s - table.omega_b), 0.0)
        return out, (out, dlp1d, du_dom, s8_in)

    def _pm_sqrt_bwd(res, g_out):
        out, dlp1d, du_dom, s8_in = res
        g_prod = (g_out * out).astype(jnp.float32)
        dlp_mesh = (jnp.float32(1.0) - grid.k_alpha) * dlp1d[grid.k_idx_lo] + grid.k_alpha * dlp1d[grid.k_idx_hi]
        g_om = 0.5 * jnp.sum((g_prod * dlp_mesh).astype(jnp.float64)) * du_dom
        g_s8 = jnp.sum(g_prod.astype(jnp.float64)) / jnp.where(s8_in != 0.0, s8_in, 1.0)
        return g_om, g_s8

    _pm_sqrt_op.defvjp(_pm_sqrt_fwd, _pm_sqrt_bwd)
    pm_sqrt = _pm_sqrt_op(om_f64, s8_f64)
    return D_val, f_val, pm_sqrt


@dataclass(frozen=True)
class MeshGrid:
    """Precomputed float32 wavevectors, interpolation weights, and k-shell bins for an M^3 box."""

    M: int
    dx: float
    L_box: float
    V_cell: float
    V_box: float
    k_nyq: float
    n_k_bins: int
    # Cell-unit wavevectors (float32)
    kx: jnp.ndarray          # (M, 1, 1)
    ky: jnp.ndarray          # (1, M, 1)
    kz: jnp.ndarray          # (1, 1, M//2+1)
    kk: jnp.ndarray          # (M, M, M//2+1)
    inv_kk: jnp.ndarray      # (M, M, M//2+1)
    kk_phys: jnp.ndarray     # (M, M, M//2+1) in (h/Mpc)^2
    mu_z_sq: jnp.ndarray     # (M, M, M//2+1) = (kz^2 / kk) with 0 at k=0
    # Regular lattice coordinates (float32 broadcastable)
    g0: jnp.ndarray          # (M, 1, 1)
    g1: jnp.ndarray          # (1, M, 1)
    g2: jnp.ndarray          # (1, 1, M)
    # Precomputed linear-power k-mesh interpolation indices & weights
    k_idx_lo: jnp.ndarray    # (M, M, M//2+1) int32
    k_idx_hi: jnp.ndarray    # (M, M, M//2+1) int32
    k_alpha: jnp.ndarray     # (M, M, M//2+1) float32
    k_valid: jnp.ndarray     # (M, M, M//2+1) bool
    # Smoothing filter (R_s = 15 Mpc/h) for observable smoothed density (§6.1.7)
    gauss_filter_15: jnp.ndarray  # (M, M, M//2+1) float32
    # 20 uniform k-shell bins in (0, k_nyq] for §6.2 diagnostics
    rfftw: jnp.ndarray       # (M, M, M//2+1) float64 Hermitian weights
    k_bin_idx: jnp.ndarray   # (M * M * (M//2+1),) int32 in [0, n_k_bins] (n_k_bins = out of range)
    k_bin_edges: np.ndarray  # (n_k_bins + 1,) float64
    k_bin_centers: np.ndarray  # (n_k_bins,) float64 (mode-weighted mean k per bin)
    k_bin_counts: np.ndarray   # (n_k_bins,) float64 (Hermitian-weighted mode count |B_b|)


@lru_cache(maxsize=8)
def build_mesh_grid(
    M: int,
    dx: float = DX_MPC_H,
    n_k_bins: int = 20,
    r_smooth_mpc_h: float = 15.0,
) -> MeshGrid:
    """Build all static float32 wavevector arrays and k-binning tables for mesh M^3."""
    M = int(M)
    L_box = float(M) * float(dx)
    V_cell = float(dx) ** 3
    V_box = L_box**3
    k_nyq = math.pi / float(dx)

    kx_np = (np.fft.fftfreq(M) * 2.0 * np.pi).astype(np.float64)[:, None, None]
    ky_np = (np.fft.fftfreq(M) * 2.0 * np.pi).astype(np.float64)[None, :, None]
    kz_np = (np.fft.rfftfreq(M) * 2.0 * np.pi).astype(np.float64)[None, None, :]

    kk_np = kx_np**2 + ky_np**2 + kz_np**2
    inv_kk_np = np.where(kk_np == 0.0, 0.0, 1.0 / np.where(kk_np == 0.0, 1.0, kk_np))
    kk_phys_np = kk_np / (float(dx) ** 2)
    k_phys_np = np.sqrt(kk_phys_np)
    mu_z_sq_np = (kz_np**2) * inv_kk_np

    # Precompute interpolation onto flbench ks = logspace(-4, 1, 256)
    ks_np = np.logspace(-4.0, 1.0, N_K_INTERP, dtype=np.float64)
    k_flat = k_phys_np.reshape(-1)
    hi = np.clip(np.searchsorted(ks_np, k_flat, side="right"), 1, N_K_INTERP - 1)
    lo = hi - 1
    alpha = np.clip((k_flat - ks_np[lo]) / (ks_np[hi] - ks_np[lo]), 0.0, 1.0)
    valid = (k_flat >= ks_np[0]) & (k_flat <= ks_np[-1])

    rshape = kk_np.shape
    k_idx_lo = lo.reshape(rshape).astype(np.int32)
    k_idx_hi = hi.reshape(rshape).astype(np.int32)
    k_alpha = alpha.reshape(rshape).astype(np.float32)
    k_valid = valid.reshape(rshape)

    gauss_filter_15_np = np.exp(-0.5 * kk_phys_np * (float(r_smooth_mpc_h) ** 2)).astype(
        np.float32
    )

    # Hermitian rfftn weights
    rfftw_np = np.full(rshape, 2.0, dtype=np.float64)
    rfftw_np[..., 0] = 1.0
    if M % 2 == 0:
        rfftw_np[..., -1] = 1.0

    # 20 uniform bins partitioning (0, k_nyq]
    edges = np.linspace(0.0, k_nyq, n_k_bins + 1, dtype=np.float64)
    # Assign modes with 0 < k <= k_nyq to bins 0..n_k_bins-1; others to bin n_k_bins (discard)
    in_range = (k_phys_np > 0.0) & (k_phys_np <= k_nyq + 1e-12)
    raw_bin = np.floor((k_phys_np / k_nyq) * n_k_bins).astype(np.int32)
    raw_bin = np.clip(raw_bin, 0, n_k_bins - 1)
    bin_idx_np = np.where(in_range, raw_bin, n_k_bins).reshape(-1).astype(np.int32)

    rfftw_flat = rfftw_np.reshape(-1)
    k_counts = np.bincount(bin_idx_np, weights=rfftw_flat, minlength=n_k_bins + 1)[:n_k_bins]
    k_sum = np.bincount(
        bin_idx_np, weights=rfftw_flat * k_phys_np.reshape(-1), minlength=n_k_bins + 1
    )[:n_k_bins]
    bin_mids = 0.5 * (edges[:-1] + edges[1:])
    k_centers = np.where(k_counts > 0.0, k_sum / np.where(k_counts > 0.0, k_counts, 1.0), bin_mids)

    return MeshGrid(
        M=M,
        dx=float(dx),
        L_box=L_box,
        V_cell=V_cell,
        V_box=V_box,
        k_nyq=k_nyq,
        n_k_bins=n_k_bins,
        kx=jnp.asarray(kx_np, dtype=jnp.float32),
        ky=jnp.asarray(ky_np, dtype=jnp.float32),
        kz=jnp.asarray(kz_np, dtype=jnp.float32),
        kk=jnp.asarray(kk_np, dtype=jnp.float32),
        inv_kk=jnp.asarray(inv_kk_np, dtype=jnp.float32),
        kk_phys=jnp.asarray(kk_phys_np, dtype=jnp.float32),
        mu_z_sq=jnp.asarray(mu_z_sq_np, dtype=jnp.float32),
        g0=jnp.arange(M, dtype=jnp.float32)[:, None, None],
        g1=jnp.arange(M, dtype=jnp.float32)[None, :, None],
        g2=jnp.arange(M, dtype=jnp.float32)[None, None, :],
        k_idx_lo=jnp.asarray(k_idx_lo, dtype=jnp.int32),
        k_idx_hi=jnp.asarray(k_idx_hi, dtype=jnp.int32),
        k_alpha=jnp.asarray(k_alpha, dtype=jnp.float32),
        k_valid=jnp.asarray(k_valid, dtype=jnp.bool_),
        gauss_filter_15=jnp.asarray(gauss_filter_15_np, dtype=jnp.float32),
        rfftw=jnp.asarray(rfftw_np, dtype=jnp.float64),
        k_bin_idx=jnp.asarray(bin_idx_np, dtype=jnp.int32),
        k_bin_edges=edges,
        k_bin_centers=k_centers,
        k_bin_counts=k_counts,
    )


def lin_power_mesh_sqrt_f32(
    grid: MeshGrid,
    logP_1d_unit_s8: jnp.ndarray,
    sigma8: jnp.ndarray,
) -> jnp.ndarray:
    """Compute sqrt(P_L(k | Omega_m, sigma8) / V_cell) on rfftn mesh in strict float32."""
    logP_mesh = (
        (jnp.float32(1.0) - grid.k_alpha) * logP_1d_unit_s8[grid.k_idx_lo]
        + grid.k_alpha * logP_1d_unit_s8[grid.k_idx_hi]
    )
    inv_sqrt_vcell = jnp.float32(1.0 / math.sqrt(grid.V_cell))
    s8_f32 = jnp.asarray(sigma8, dtype=jnp.float32)
    amp = jnp.where(
        grid.k_valid,
        jnp.exp(jnp.float32(0.5) * logP_mesh) * (s8_f32 * inv_sqrt_vcell),
        jnp.float32(0.0),
    )
    return amp.astype(jnp.float32)


def cic_paint_f32(
    mesh_shape: Tuple[int, int, int],
    pos_x: jnp.ndarray,
    pos_y: jnp.ndarray,
    pos_z: jnp.ndarray,
    weight: jnp.ndarray | None = None,
) -> jnp.ndarray:
    """Memory-optimal periodic 3D Cloud-in-Cell painting in strict float32.

    Mathematically identical to `jaxpm.painting.cic_paint`, using 1D flat indices
    across the 8 trilinear corners so peak memory is O(M^3) instead of O(24 * M^3).
    """
    M0, M1, M2 = mesh_shape
    px = jnp.asarray(pos_x, dtype=jnp.float32).reshape(-1)
    py = jnp.asarray(pos_y, dtype=jnp.float32).reshape(-1)
    pz = jnp.asarray(pos_z, dtype=jnp.float32).reshape(-1)

    fx = jnp.floor(px)
    fy = jnp.floor(py)
    fz = jnp.floor(pz)

    dx1 = px - fx
    dy1 = py - fy
    dz1 = pz - fz
    dx0 = jnp.float32(1.0) - dx1
    dy0 = jnp.float32(1.0) - dy1
    dz0 = jnp.float32(1.0) - dz1

    ix0 = jnp.mod(fx.astype(jnp.int32), jnp.int32(M0))
    iy0 = jnp.mod(fy.astype(jnp.int32), jnp.int32(M1))
    iz0 = jnp.mod(fz.astype(jnp.int32), jnp.int32(M2))
    ix1 = jnp.mod(ix0 + jnp.int32(1), jnp.int32(M0))
    iy1 = jnp.mod(iy0 + jnp.int32(1), jnp.int32(M1))
    iz1 = jnp.mod(iz0 + jnp.int32(1), jnp.int32(M2))

    s0 = jnp.int32(M1 * M2)
    s1 = jnp.int32(M2)
    ix0s, ix1s = ix0 * s0, ix1 * s0
    iy0s, iy1s = iy0 * s1, iy1 * s1

    w = None if weight is None else jnp.asarray(weight, dtype=jnp.float32).reshape(-1)
    mesh = jnp.zeros((M0 * M1 * M2,), dtype=jnp.float32)

    for ixs, wx in ((ix0s, dx0), (ix1s, dx1)):
        wx_w = wx if w is None else (w * wx)
        for iys, wy in ((iy0s, dy0), (iy1s, dy1)):
            wxy = wx_w * wy
            base = ixs + iys
            mesh = mesh.at[base + iz0].add(wxy * dz0)
            mesh = mesh.at[base + iz1].add(wxy * dz1)

    return mesh.reshape(mesh_shape)


def cic_read_f32(
    mesh: jnp.ndarray,
    pos_x: jnp.ndarray,
    pos_y: jnp.ndarray,
    pos_z: jnp.ndarray,
) -> jnp.ndarray:
    """Memory-optimal periodic 3D Cloud-in-Cell interpolation read in strict float32."""
    M0, M1, M2 = mesh.shape
    flat = jnp.asarray(mesh, dtype=jnp.float32).reshape(-1)
    px = jnp.asarray(pos_x, dtype=jnp.float32).reshape(-1)
    py = jnp.asarray(pos_y, dtype=jnp.float32).reshape(-1)
    pz = jnp.asarray(pos_z, dtype=jnp.float32).reshape(-1)

    fx = jnp.floor(px)
    fy = jnp.floor(py)
    fz = jnp.floor(pz)

    dx1 = px - fx
    dy1 = py - fy
    dz1 = pz - fz
    dx0 = jnp.float32(1.0) - dx1
    dy0 = jnp.float32(1.0) - dy1
    dz0 = jnp.float32(1.0) - dz1

    ix0 = jnp.mod(fx.astype(jnp.int32), jnp.int32(M0))
    iy0 = jnp.mod(fy.astype(jnp.int32), jnp.int32(M1))
    iz0 = jnp.mod(fz.astype(jnp.int32), jnp.int32(M2))
    ix1 = jnp.mod(ix0 + jnp.int32(1), jnp.int32(M0))
    iy1 = jnp.mod(iy0 + jnp.int32(1), jnp.int32(M1))
    iz1 = jnp.mod(iz0 + jnp.int32(1), jnp.int32(M2))

    s0 = jnp.int32(M1 * M2)
    s1 = jnp.int32(M2)
    ix0s, ix1s = ix0 * s0, ix1 * s0
    iy0s, iy1s = iy0 * s1, iy1 * s1

    acc = jnp.zeros_like(px, dtype=jnp.float32)
    for ixs, wx in ((ix0s, dx0), (ix1s, dx1)):
        for iys, wy in ((iy0s, dy0), (iy1s, dy1)):
            wxy = wx * wy
            base = ixs + iys
            acc = acc + wxy * dz0 * flat[base + iz0]
            acc = acc + wxy * dz1 * flat[base + iz1]
    return acc.reshape(pos_x.shape)


def _lagrangian_bias_weights_f32(
    grid: MeshGrid,
    delta_L_obs_k: jnp.ndarray,
    delta_L_obs: jnp.ndarray,
    pot_obs_k: jnp.ndarray,
    b1: jnp.ndarray,
    b2: jnp.ndarray,
    bs2: jnp.ndarray,
    bn2: jnp.ndarray,
) -> jnp.ndarray:
    """Compute 2nd-order Lagrangian galaxy bias weights matching `flbench.bricks.lagrangian_weights`."""
    b1_f = jnp.asarray(b1, dtype=jnp.float32)
    b2_f = jnp.asarray(b2, dtype=jnp.float32)
    bs2_f = jnp.asarray(bs2, dtype=jnp.float32)
    bn2_f = jnp.asarray(bn2, dtype=jnp.float32)

    one_third = jnp.float32(1.0 / 3.0)
    s00 = jnp.fft.irfftn(-grid.kx * grid.kx * pot_obs_k - delta_L_obs_k * one_third)
    s11 = jnp.fft.irfftn(-grid.ky * grid.ky * pot_obs_k - delta_L_obs_k * one_third)
    s22 = -(s00 + s11)  # exact tracelessness s00 + s11 + s22 = 0
    s01 = jnp.fft.irfftn(-grid.kx * grid.ky * pot_obs_k)
    s02 = jnp.fft.irfftn(-grid.kx * grid.kz * pot_obs_k)
    s12 = jnp.fft.irfftn(-grid.ky * grid.kz * pot_obs_k)
    s2 = s00 * s00 + s11 * s11 + s22 * s22 + jnp.float32(2.0) * (
        s01 * s01 + s02 * s02 + s12 * s12
    )

    nabla2_delta = jnp.fft.irfftn(-grid.kk_phys * delta_L_obs_k)
    d2 = delta_L_obs * delta_L_obs

    w_g = (
        jnp.float32(1.0)
        + b1_f * delta_L_obs
        + b2_f * (d2 - jnp.mean(d2))
        + bs2_f * (s2 - jnp.mean(s2))
        + bn2_f * nabla2_delta
    )
    return w_g.astype(jnp.float32)


def forward_1lpt_f32(
    table: CosmologyTable,
    grid: MeshGrid,
    omega_m: jnp.ndarray,
    sigma8: jnp.ndarray,
    b1: jnp.ndarray,
    b2: jnp.ndarray,
    bs2: jnp.ndarray,
    bn2: jnp.ndarray,
    xi: jnp.ndarray,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """1LPT + RSD + 2nd-order Lagrangian bias + CIC painting forward map in strict float32.

    Returns:
      delta_det: (M, M, M) float32 redshift-space galaxy overdensity (cic_paint - 1.0)
      delta_L_obs: (M, M, M) float32 linear matter overdensity at a_obs
    """
    xi_f32 = jnp.asarray(xi, dtype=jnp.float32)
    D_obs, f_obs, pm_sqrt = eval_growth_and_pm_sqrt_f32(table, grid, omega_m, sigma8)

    # Linear matter field at a_obs
    delta_L_obs_k = jnp.fft.rfftn(xi_f32) * (pm_sqrt * D_obs)
    delta_L_obs = jnp.fft.irfftn(delta_L_obs_k)

    # Gravitational potential & 1LPT displacements in cell units
    pot_obs_k = -delta_L_obs_k * grid.inv_kk
    psi_x = jnp.fft.irfftn((-1j * grid.kx) * pot_obs_k)
    psi_y = jnp.fft.irfftn((-1j * grid.ky) * pot_obs_k)
    psi_z = jnp.fft.irfftn((-1j * grid.kz) * pot_obs_k)

    # Second-order Lagrangian galaxy bias weights
    w_g = _lagrangian_bias_weights_f32(
        grid, delta_L_obs_k, delta_L_obs, pot_obs_k, b1, b2, bs2, bn2
    )

    # Redshift-space positions along z-axis los = (0, 0, 1)
    pos_x = grid.g0 + psi_x
    pos_y = grid.g1 + psi_y
    pos_z = grid.g2 + (jnp.float32(1.0) + f_obs) * psi_z

    M = grid.M
    gxy_mesh = cic_paint_f32((M, M, M), pos_x, pos_y, pos_z, w_g)
    delta_det = (gxy_mesh - jnp.float32(1.0)).astype(jnp.float32)
    return delta_det, delta_L_obs.astype(jnp.float32)


def forward_pm5_f32(
    table: CosmologyTable,
    grid: MeshGrid,
    omega_m: float,
    sigma8: float,
    b1: float,
    b2: float,
    bs2: float,
    bn2: float,
    xi: jnp.ndarray,
    n_steps: int = 5,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """5-step BullFrog Particle-Mesh forward map for Scenario D2 truth generation only.

    Uses the exact growth-time BullFrog coefficients (`alpha_bf`) from `flbench.nbody`
    with memory-lean float32 CIC painting/reading so it executes cleanly up to 128^3.
    """
    xi_f32 = jnp.asarray(xi, dtype=jnp.float32)
    M = grid.M
    a_obs = table.a_obs

    # Exact flbench growth ODE cache for BullFrog integrator coefficients
    cosmo = Planck18(Omega_c=float(omega_m) - table.omega_b, sigma8=float(sigma8))
    cosmo._workspace = {}
    _growth_factor_ODE(cosmo, np.atleast_1d(1.0), log10_amin=-3, steps=128)
    cache = cosmo._workspace["background.growth_factor"]
    a_tab = np.asarray(cache["a"], dtype=np.float64)
    g_tab = np.asarray(cache["g"], dtype=np.float64)
    g2_tab = np.asarray(cache["g2"], dtype=np.float64) * (-3.0 / 7.0)
    f_tab = np.asarray(cache["f"], dtype=np.float64)
    f2_tab = np.asarray(cache["f2"], dtype=np.float64)

    def _g2gg(g_val: float) -> float:
        return float(np.interp(g_val, g_tab, g2_tab))

    def _g2dggdg(g_val: float) -> float:
        if g_val == 0.0:
            return 0.0
        gg = float(np.interp(g_val, g_tab, g2_tab))
        f1 = float(np.interp(g_val, g_tab, f_tab))
        f2 = float(np.interp(g_val, g_tab, f2_tab))
        denom = g_val * f1
        return 0.0 if denom == 0.0 else (gg * f2) / denom

    def _alpha_bf(g0: float, dg: float) -> float:
        g1 = g0 + 0.5 * dg
        g2 = g0 + dg
        dgg0 = _g2dggdg(g0)
        dgg2 = _g2dggdg(g2)
        lin_ratio = (_g2gg(g0) + dgg0 * 0.5 * dg) / g1 - g1
        return (dgg2 - lin_ratio) / (dgg0 - lin_ratio)

    D_obs = float(np.interp(a_obs, a_tab, g_tab))
    f_obs = float(np.interp(a_obs, a_tab, f_tab))
    dg = D_obs / float(n_steps)

    _, _, logP_1d = eval_cosmology_f32(table, jnp.float64(omega_m))
    pm_sqrt = lin_power_mesh_sqrt_f32(grid, logP_1d, jnp.float32(sigma8))

    delta_L_a1_k = jnp.fft.rfftn(xi_f32) * pm_sqrt
    delta_L_obs_k = delta_L_a1_k * jnp.float32(D_obs)
    delta_L_obs = jnp.fft.irfftn(delta_L_obs_k)
    pot_obs_k = -delta_L_obs_k * grid.inv_kk

    w_g = _lagrangian_bias_weights_f32(
        grid, delta_L_obs_k, delta_L_obs, pot_obs_k, b1, b2, bs2, bn2
    )

    # Initial Lagrangian positions & initial velocity v0 = force1(init_mesh at a=1)
    pot_a1_k = -delta_L_a1_k * grid.inv_kk
    vx = jnp.fft.irfftn((-1j * grid.kx) * pot_a1_k)
    vy = jnp.fft.irfftn((-1j * grid.ky) * pot_a1_k)
    vz = jnp.fft.irfftn((-1j * grid.kz) * pot_a1_k)

    px = jnp.broadcast_to(grid.g0, (M, M, M)).astype(jnp.float32)
    py = jnp.broadcast_to(grid.g1, (M, M, M)).astype(jnp.float32)
    pz = jnp.broadcast_to(grid.g2, (M, M, M)).astype(jnp.float32)

    @jax.jit
    def _bf_step(px_, py_, pz_, vx_, vy_, vz_, alpha_c, inv_g1_c, half_dg_c):
        # Half drift
        px_ = px_ + vx_ * half_dg_c
        py_ = py_ + vy_ * half_dg_c
        pz_ = pz_ + vz_ * half_dg_c
        # PM force on density contrast painted by unit-mass particles
        rho = cic_paint_f32((M, M, M), px_, py_, pz_, None)
        dk = jnp.fft.rfftn(rho)  # k=0 zeroed by inv_kk
        pot_k = -dk * grid.inv_kk
        fx_grid = jnp.fft.irfftn((-1j * grid.kx) * pot_k)
        fy_grid = jnp.fft.irfftn((-1j * grid.ky) * pot_k)
        fz_grid = jnp.fft.irfftn((-1j * grid.kz) * pot_k)
        fx_p = cic_read_f32(fx_grid, px_, py_, pz_)
        fy_p = cic_read_f32(fy_grid, px_, py_, pz_)
        fz_p = cic_read_f32(fz_grid, px_, py_, pz_)
        # BullFrog kick
        one_minus_a = jnp.float32(1.0) - alpha_c
        vx_ = alpha_c * vx_ + one_minus_a * fx_p * inv_g1_c
        vy_ = alpha_c * vy_ + one_minus_a * fy_p * inv_g1_c
        vz_ = alpha_c * vz_ + one_minus_a * fz_p * inv_g1_c
        # Half drift
        px_ = px_ + vx_ * half_dg_c
        py_ = py_ + vy_ * half_dg_c
        pz_ = pz_ + vz_ * half_dg_c
        return px_, py_, pz_, vx_, vy_, vz_

    half_dg = jnp.float32(0.5 * dg)
    for step_idx in range(n_steps):
        g0 = step_idx * dg
        g1 = g0 + 0.5 * dg
        alpha_val = jnp.float32(_alpha_bf(g0, dg))
        inv_g1 = jnp.float32(1.0 / g1)
        px, py, pz, vx, vy, vz = _bf_step(
            px, py, pz, vx, vy, vz, alpha_val, inv_g1, half_dg
        )

    # RSD displacement: dq_rsd = vel * g * f along z-axis
    pz_rsd = pz + vz * jnp.float32(D_obs * f_obs)
    gxy_mesh = cic_paint_f32((M, M, M), px, py, pz_rsd, w_g)
    delta_det = (gxy_mesh - jnp.float32(1.0)).astype(jnp.float32)
    return delta_det, delta_L_obs.astype(jnp.float32)
