"""Exact active Hermitian Fourier parameterizations (Config A uncut, Config B cutoff Lambda=0.18).

Both configurations map an unconstrained active real white-noise vector `u_field` with
prior `u_field ~ N(0, I_{k_modes})` onto the `rfftn` mesh `(M, M, M//2+1)` via an exact
isometry (Parseval-preserving orthogonal map for Config A; exact orthonormal restriction to
the open half-space H_Lambda for Config B with zero frozen modes in the MCMC state).

Also provides `forward_1lpt_from_xik_f32` using a single batched 10-channel `irfftn`
(bit-identical to `forward_1lpt_f32`, 1.3x-1.6x faster on GPU).
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import math
from typing import Tuple

import jax
import jax.numpy as jnp
import numpy as np

from pro_efp.field_level.physics import (
    CosmologyTable,
    DX_MPC_H,
    MeshGrid,
    build_mesh_grid,
    cic_paint_f32,
    eval_growth_and_pm_sqrt_f32,
)

LAMBDA_CUTOFF_DEFAULT: float = 0.18  # h / Mpc (§2)


@dataclass(frozen=True)
class FourierBasis:
    """Index tables mapping active 1D real vector `u_field` <-> `rfftn` mesh `xi_k` (complex64).

    Layout of `u_field` (length `k_modes`, float32):
      - `[0 : n_real]`: self-conjugate real corners (8 for Config A; 0 for Config B since
        0 < |q| <= 0.18 < pi/dx excludes DC and all Nyquist planes).
      - `[n_real : n_real + n_pos]`: real parts of active complex half-space modes.
      - `[n_real + n_pos : n_real + 2 * n_pos]`: imaginary parts of active complex modes.
    """

    M: int
    dx: float
    config_id: str                 # "A" or "B"
    cutoff_lambda: float           # math.inf for A, 0.18 for B
    rshape: Tuple[int, int, int]
    rsize: int
    n_real: int                    # 8 for A, 0 for B
    n_pos: int                     # number of complex half-space modes
    k_modes: int                   # n_real + 2 * n_pos (M^3 for A, 2*|H_Lambda| for B)
    scale_real: float              # sqrt(M^3)
    scale_complex: float           # sqrt(M^3 / 2)
    # Flat indices into rfftn array of shape (M * M * (M//2 + 1),)
    idx_real: jnp.ndarray          # (n_real,) int32
    idx_pos: jnp.ndarray           # (n_pos,) int32 (all complex half-space modes)
    # Subset of complex modes on boundary planes iz in {0, M//2} needing explicit conjugate scatter
    bplane_pos_offset: jnp.ndarray  # (n_bplane,) int32 indices into 0..n_pos-1
    idx_bplane_conj: jnp.ndarray    # (n_bplane,) int32 conjugate flat indices in rfftn
    # Precomputed active-mode wavenumber magnitude (h/Mpc) for diagnostics
    k_mag_active: np.ndarray        # (k_modes,) float64


@lru_cache(maxsize=16)
def build_fourier_basis(
    M: int,
    config_id: str,
    dx: float = DX_MPC_H,
    cutoff_lambda: float = LAMBDA_CUTOFF_DEFAULT,
) -> FourierBasis:
    """Build exact active Hermitian Fourier basis for Configuration A (uncut) or B (cutoff)."""
    M = int(M)
    if M % 2 != 0:
        raise ValueError(f"M must be even, got M={M}")
    half = M // 2
    rshape = (M, M, half + 1)
    rsize = M * M * (half + 1)

    kx = np.fft.fftfreq(M, d=float(dx)) * 2.0 * np.pi  # (M,)
    ky = np.fft.fftfreq(M, d=float(dx)) * 2.0 * np.pi  # (M,)
    kz = np.fft.rfftfreq(M, d=float(dx)) * 2.0 * np.pi  # (M//2 + 1,)

    KX, KY, KZ = np.meshgrid(kx, ky, kz, indexing="ij")
    kmag = np.sqrt(KX**2 + KY**2 + KZ**2)

    ix = np.arange(M)[:, None, None]
    iy = np.arange(M)[None, :, None]
    iz = np.arange(half + 1)[None, None, :]

    is_ix_sc = (ix == 0) | (ix == half)
    is_iy_sc = (iy == 0) | (iy == half)
    is_iz_sc = (iz == 0) | (iz == half)
    is_real_corner = np.broadcast_to(is_ix_sc & is_iy_sc & is_iz_sc, rshape)

    # Open half-space representatives inside rfftn (iz in 0..half):
    #   - Interior: 0 < iz < half (all ix, iy) -> conjugates lie at iz > half (implicit in irfftn)
    #   - Boundary planes iz in {0, half}:
    #       (0 < iy < half) OR (iy in {0, half} and 0 < ix < half)
    #     -> conjugates lie on the SAME plane at ((-ix)%M, (-iy)%M, iz).
    is_interior = np.broadcast_to((iz > 0) & (iz < half), rshape)
    is_bplane_half = np.broadcast_to(
        is_iz_sc & (((iy > 0) & (iy < half)) | (is_iy_sc & (ix > 0) & (ix < half))),
        rshape,
    )

    if config_id == "A":
        lam_eff = math.inf
        real_mask = is_real_corner
        pos_mask = is_interior | is_bplane_half
        bplane_mask = is_bplane_half
    elif config_id == "B":
        lam_eff = float(cutoff_lambda)
        k_nyq = math.pi / float(dx)
        if lam_eff >= k_nyq - 1e-9:
            raise ValueError(
                f"Config B cutoff Lambda={lam_eff} must be strictly below Nyquist {k_nyq:.5f}"
            )
        in_ball = (kmag > 0.0) & (kmag <= lam_eff)
        # Strictly zero real corners because DC has kmag=0 and Nyquist has kmag >= k_nyq > lam_eff
        real_mask = is_real_corner & in_ball
        if int(np.sum(real_mask)) != 0:
            raise AssertionError("Config B unexpectedly included a self-conjugate corner mode.")
        # Note: on iz=0, 0 < iy < half corresponds exactly to q_y > 0, and
        # (iy == 0, 0 < ix < half) corresponds exactly to (q_y = 0, q_x > 0),
        # while iy == half / ix == half / iz == half are all outside the Lambda ball.
        pos_mask = (is_interior | is_bplane_half) & in_ball
        bplane_mask = is_bplane_half & in_ball
    else:
        raise ValueError(f"Unknown config_id={config_id!r}; expected 'A' or 'B'.")

    idx_real_np = np.flatnonzero(real_mask.reshape(-1)).astype(np.int32)
    idx_pos_np = np.flatnonzero(pos_mask.reshape(-1)).astype(np.int32)

    # Identify which positions inside idx_pos_np belong to boundary planes iz in {0, half}
    bplane_flat = np.flatnonzero(bplane_mask.reshape(-1)).astype(np.int32)
    # Since both idx_pos_np and bplane_flat are sorted and bplane_flat is a subset of idx_pos_np:
    bplane_offsets_np = np.searchsorted(idx_pos_np, bplane_flat).astype(np.int32)
    if bplane_flat.size > 0:
        if not np.array_equal(idx_pos_np[bplane_offsets_np], bplane_flat):
            raise AssertionError("Boundary plane index alignment error.")
        bx, by, bz = np.unravel_index(bplane_flat, rshape)
        cx = (-bx) % M
        cy = (-by) % M
        cz = bz
        idx_bplane_conj_np = np.ravel_multi_index((cx, cy, cz), rshape).astype(np.int32)
    else:
        idx_bplane_conj_np = np.zeros((0,), dtype=np.int32)

    n_real = int(idx_real_np.size)
    n_pos = int(idx_pos_np.size)
    k_modes = n_real + 2 * n_pos
    if config_id == "A" and k_modes != M**3:
        raise AssertionError(f"Config A k_modes={k_modes} != M^3={M**3}")

    kmag_flat = kmag.reshape(-1)
    k_mag_active = np.concatenate(
        [kmag_flat[idx_real_np], kmag_flat[idx_pos_np], kmag_flat[idx_pos_np]]
    ).astype(np.float64)

    return FourierBasis(
        M=M,
        dx=float(dx),
        config_id=config_id,
        cutoff_lambda=lam_eff,
        rshape=rshape,
        rsize=rsize,
        n_real=n_real,
        n_pos=n_pos,
        k_modes=k_modes,
        scale_real=math.sqrt(float(M**3)),
        scale_complex=math.sqrt(0.5 * float(M**3)),
        idx_real=jnp.asarray(idx_real_np, dtype=jnp.int32),
        idx_pos=jnp.asarray(idx_pos_np, dtype=jnp.int32),
        bplane_pos_offset=jnp.asarray(bplane_offsets_np, dtype=jnp.int32),
        idx_bplane_conj=jnp.asarray(idx_bplane_conj_np, dtype=jnp.int32),
        k_mag_active=k_mag_active,
    )


def u_to_xik_f32(basis: FourierBasis, u_field: jnp.ndarray) -> jnp.ndarray:
    """Map active 1D real white-noise vector `u_field` (k_modes,) -> `rfftn` mesh (complex64).

    Uses unique-index scatters so reverse-mode VJP is a pure gather (zero atomic scatter-adds).
    """
    u32 = jnp.asarray(u_field, dtype=jnp.float32)
    nr = basis.n_real
    np_ = basis.n_pos

    u_re = u32[nr : nr + np_]
    u_im = u32[nr + np_ :]
    z_pos = jnp.float32(basis.scale_complex) * (u_re + jnp.complex64(1j) * u_im)

    flat = jnp.zeros((basis.rsize,), dtype=jnp.complex64)
    if nr > 0:
        z_real = (jnp.float32(basis.scale_real) * u32[:nr]).astype(jnp.complex64)
        flat = flat.at[basis.idx_real].set(z_real, unique_indices=True)
    flat = flat.at[basis.idx_pos].set(z_pos, unique_indices=True)
    if basis.idx_bplane_conj.size > 0:
        z_bp_conj = jnp.conj(z_pos[basis.bplane_pos_offset])
        flat = flat.at[basis.idx_bplane_conj].set(z_bp_conj, unique_indices=True)
    return flat.reshape(basis.rshape)


def xik_to_u_f32(basis: FourierBasis, xi_k: jnp.ndarray) -> jnp.ndarray:
    """Exact inverse/projection from `rfftn` mesh (M, M, M//2+1) -> active vector `u_field`."""
    flat = jnp.asarray(xi_k, dtype=jnp.complex64).reshape(-1)
    inv_sc = jnp.float32(1.0 / basis.scale_complex)
    z_pos = flat[basis.idx_pos]
    u_re = jnp.real(z_pos) * inv_sc
    u_im = jnp.imag(z_pos) * inv_sc
    if basis.n_real > 0:
        inv_sr = jnp.float32(1.0 / basis.scale_real)
        u_real = jnp.real(flat[basis.idx_real]) * inv_sr
        return jnp.concatenate([u_real, u_re, u_im], axis=0).astype(jnp.float32)
    return jnp.concatenate([u_re, u_im], axis=0).astype(jnp.float32)


def xi_real_to_u_f32(basis: FourierBasis, xi_real: jnp.ndarray) -> jnp.ndarray:
    """Convert real-space mesh (M, M, M) -> active vector `u_field` (exact restriction for B)."""
    xi_k = jnp.fft.rfftn(jnp.asarray(xi_real, dtype=jnp.float32)).astype(jnp.complex64)
    return xik_to_u_f32(basis, xi_k)


def u_to_xi_real_f32(basis: FourierBasis, u_field: jnp.ndarray) -> jnp.ndarray:
    """Convert active vector `u_field` -> real-space mesh (M, M, M) in strict float32."""
    xi_k = u_to_xik_f32(basis, u_field)
    return jnp.fft.irfftn(xi_k, s=(basis.M, basis.M, basis.M)).astype(jnp.float32)


def mesh_spectrum_to_active_vec(
    basis: FourierBasis,
    spec_rfft: jnp.ndarray,
    dtype=jnp.float64,
) -> jnp.ndarray:
    """Extract a 3D `rfftn`-shaped real Fourier spectrum (e.g. Lambda_field(q)) onto `u_field`."""
    flat = jnp.asarray(spec_rfft, dtype=dtype).reshape(-1)
    v_pos = flat[basis.idx_pos]
    if basis.n_real > 0:
        v_real = flat[basis.idx_real]
        return jnp.concatenate([v_real, v_pos, v_pos], axis=0)
    return jnp.concatenate([v_pos, v_pos], axis=0)


def forward_1lpt_from_xik_f32(
    table: CosmologyTable,
    grid: MeshGrid,
    omega_m: jnp.ndarray,
    sigma8: jnp.ndarray,
    b1: jnp.ndarray,
    b2: jnp.ndarray,
    bs2: jnp.ndarray,
    bn2: jnp.ndarray,
    xi_k: jnp.ndarray,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """1LPT + RSD + 2nd-order Lagrangian bias + CIC painting directly from `xi_k` in strict float32.

    Uses a single batched 10-channel `irfftn` (bit-identical to `forward_1lpt_f32`, faster on GPU).
    """
    D_obs, f_obs, pm_sqrt = eval_growth_and_pm_sqrt_f32(table, grid, omega_m, sigma8)

    delta_L_obs_k = (xi_k * (pm_sqrt * D_obs)).astype(jnp.complex64)
    pot_obs_k = (-delta_L_obs_k * grid.inv_kk).astype(jnp.complex64)
    one_third = jnp.float32(1.0 / 3.0)

    k_stack = jnp.stack(
        [
            delta_L_obs_k,
            (-1j * grid.kx) * pot_obs_k,
            (-1j * grid.ky) * pot_obs_k,
            (-1j * grid.kz) * pot_obs_k,
            -grid.kx * grid.kx * pot_obs_k - delta_L_obs_k * one_third,
            -grid.ky * grid.ky * pot_obs_k - delta_L_obs_k * one_third,
            -grid.kx * grid.ky * pot_obs_k,
            -grid.kx * grid.kz * pot_obs_k,
            -grid.ky * grid.kz * pot_obs_k,
            -grid.kk_phys * delta_L_obs_k,
        ],
        axis=0,
    )
    M = grid.M
    real_stack = jnp.fft.irfftn(k_stack, s=(M, M, M), axes=(-3, -2, -1))

    delta_L_obs = real_stack[0]
    psi_x, psi_y, psi_z = real_stack[1], real_stack[2], real_stack[3]
    s00, s11, s01, s02, s12, nabla2_delta = (
        real_stack[4],
        real_stack[5],
        real_stack[6],
        real_stack[7],
        real_stack[8],
        real_stack[9],
    )
    s22 = -(s00 + s11)
    s2 = s00 * s00 + s11 * s11 + s22 * s22 + jnp.float32(2.0) * (
        s01 * s01 + s02 * s02 + s12 * s12
    )
    d2 = delta_L_obs * delta_L_obs

    w_g = (
        jnp.float32(1.0)
        + jnp.asarray(b1, dtype=jnp.float32) * delta_L_obs
        + jnp.asarray(b2, dtype=jnp.float32) * (d2 - jnp.mean(d2))
        + jnp.asarray(bs2, dtype=jnp.float32) * (s2 - jnp.mean(s2))
        + jnp.asarray(bn2, dtype=jnp.float32) * nabla2_delta
    ).astype(jnp.float32)

    pos_x = grid.g0 + psi_x
    pos_y = grid.g1 + psi_y
    pos_z = grid.g2 + (jnp.float32(1.0) + f_obs) * psi_z

    gxy_mesh = cic_paint_f32((M, M, M), pos_x, pos_y, pos_z, w_g)
    delta_det = (gxy_mesh - jnp.float32(1.0)).astype(jnp.float32)
    return delta_det, delta_L_obs.astype(jnp.float32)
