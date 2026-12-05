"""Function-space Neumann Matern prior, continuum-normalized Radon operator,
continuous-motion data generator (M_true = 768), and mesh-invariant subspace
Gauss-Newton preconditioner for Experiment 2 (Continuum X-Ray Tomography).

All sampler states, dual coordinates, log-densities, and acceptance tests use
strict IEEE float64 (via `import pro_efp.config`).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, Literal, NamedTuple, Optional, Tuple

import pro_efp.config  # noqa: F401
import jax
import jax.experimental.sparse as jsparse
import jax.numpy as jnp
import numpy as np
from scipy import sparse as sp
from scipy.optimize import minimize

# ---------------------------------------------------------------------------
# Constants (Section 1 of experiment_2_spec_continuum_tomography_v2.md)
# ---------------------------------------------------------------------------

M_TRUE_DEFAULT = 768
ALPHA_PRIOR = 2.0
KAPPA0_PRIOR = 2.0 * math.pi
SIGMA_PRIOR = 0.65
MU0_BEER_LAMBERT = 1.5
N_ANGLES_TOTAL = 40
R_RAYS_PER_ANGLE = 16
Q_QUAD_DEFAULT = 1536

TEST_ANGLE_IDXS = (2, 7, 12, 17, 22, 27, 32, 37)
VAL_ANGLE_IDXS = (4, 14, 24, 34)
TRAIN_ANGLE_IDXS = tuple(
    a for a in range(N_ANGLES_TOTAL) if a not in TEST_ANGLE_IDXS and a not in VAL_ANGLE_IDXS
)

LOG_SQRT_2PI = 0.5 * math.log(2.0 * math.pi)


# ---------------------------------------------------------------------------
# Orthonormal 2D Type-II DCT / IDCT
# ---------------------------------------------------------------------------


def dct2_ortho(x: jnp.ndarray) -> jnp.ndarray:
    """Orthonormal 2D Type-II DCT along the last two axes (..., M, M)."""
    y = jax.scipy.fft.dct(x, type=2, axis=-1, norm="ortho")
    return jax.scipy.fft.dct(y, type=2, axis=-2, norm="ortho")


def idct2_ortho(x: jnp.ndarray) -> jnp.ndarray:
    """Inverse orthonormal 2D Type-II DCT (equals transpose of dct2_ortho)."""
    y = jax.scipy.fft.idct(x, type=2, axis=-1, norm="ortho")
    return jax.scipy.fft.idct(y, type=2, axis=-2, norm="ortho")


def compute_tau0_sq(
    m_true: int = M_TRUE_DEFAULT,
    alpha: float = ALPHA_PRIOR,
    kappa0: float = KAPPA0_PRIOR,
    sigma_prior: float = SIGMA_PRIOR,
) -> float:
    """Compute continuum normalization tau_0^2 once at M_true = 768."""
    k1 = np.arange(m_true, dtype=np.float64)[:, None]
    k2 = np.arange(m_true, dtype=np.float64)[None, :]
    raw = (kappa0**2 + (math.pi**2) * (k1**2 + k2**2)) ** (-alpha)
    return float((sigma_prior**2) / np.sum(raw))


_TAU0_SQ_CACHE: Dict[Tuple[int, float, float, float], float] = {}


def get_prior_eigenvalues(
    M: int,
    m_true: int = M_TRUE_DEFAULT,
    alpha: float = ALPHA_PRIOR,
    kappa0: float = KAPPA0_PRIOR,
    sigma_prior: float = SIGMA_PRIOR,
) -> np.ndarray:
    """Return (M, M) array of Neumann Matern prior eigenvalues lambda_{k1, k2}."""
    key = (m_true, alpha, kappa0, sigma_prior)
    if key not in _TAU0_SQ_CACHE:
        _TAU0_SQ_CACHE[key] = compute_tau0_sq(m_true, alpha, kappa0, sigma_prior)
    tau0_sq = _TAU0_SQ_CACHE[key]
    k1 = np.arange(M, dtype=np.float64)[:, None]
    k2 = np.arange(M, dtype=np.float64)[None, :]
    return tau0_sq * ((kappa0**2 + (math.pi**2) * (k1**2 + k2**2)) ** (-alpha))


# ---------------------------------------------------------------------------
# Parallel-Beam Ray Matrix Builder (Neumann Clamped Bilinear Quadrature)
# ---------------------------------------------------------------------------


def get_ray_coords(angle_idxs: Tuple[int, ...]) -> np.ndarray:
    """Return (J, 2) array of (alpha, r) coordinates for the given angle indices."""
    angles = math.pi * np.asarray(angle_idxs, dtype=np.float64) / float(N_ANGLES_TOTAL)
    offsets = -0.42 + 0.84 * np.arange(R_RAYS_PER_ANGLE, dtype=np.float64) / float(
        R_RAYS_PER_ANGLE - 1
    )
    aa, rr = np.meshgrid(angles, offsets, indexing="ij")
    return np.stack([aa.ravel(), rr.ravel()], axis=-1)


def build_ray_matrix_csr(
    M: int,
    angle_idxs: Tuple[int, ...],
    q_quad: int = Q_QUAD_DEFAULT,
) -> Tuple[sp.csr_matrix, np.ndarray]:
    """Build continuum-normalized sparse CSR ray matrix W^{(M)} of shape (J, M^2).

    Ray j = (alpha, r) integrates x(t) = (0.5, 0.5) + r n_alpha + t t_alpha over
    [0, 1]^2 with midpoint nodes t_q = -0.75 + 1.5 (q + 0.5) / Q_quad.
    Interior points in the half-cell boundary strip [0, 1/(2M)) or (1-1/(2M), 1]
    are clamped to cell-center range [1/(2M), 1-1/(2M)] (Neumann extension),
    ensuring exact mesh-invariant chord lengths sum_k W_{j,k} across all M.
    """
    coords = get_ray_coords(angle_idxs)
    J = coords.shape[0]
    tq = -0.75 + 1.5 * (np.arange(q_quad, dtype=np.float64) + 0.5) / float(q_quad)
    dt = 1.5 / float(q_quad)

    # Vectorized over all J rays simultaneously in chunks to bound peak RAM
    rows_list = []
    cols_list = []
    vals_list = []
    chunk_size = 64
    for start in range(0, J, chunk_size):
        end = min(J, start + chunk_size)
        sub = coords[start:end]  # (C, 2)
        alpha = sub[:, 0:1]  # (C, 1)
        r = sub[:, 1:2]  # (C, 1)
        ca, sa = np.cos(alpha), np.sin(alpha)
        x = 0.5 + r * ca - tq[None, :] * sa  # (C, Q)
        y = 0.5 + r * sa + tq[None, :] * ca  # (C, Q)
        inside = (x >= 0.0) & (x <= 1.0) & (y >= 0.0) & (y <= 1.0)
        r_idx, q_idx = np.nonzero(inside)
        xm = x[r_idx, q_idx]
        ym = y[r_idx, q_idx]
        global_r = r_idx + start

        # Cell-center coordinate u = x * M - 0.5, clamped to [0, M - 1]
        ux = np.clip(xm * float(M) - 0.5, 0.0, float(M - 1))
        uy = np.clip(ym * float(M) - 0.5, 0.0, float(M - 1))
        i0 = np.minimum(np.floor(ux).astype(np.int32), M - 2)
        j0 = np.minimum(np.floor(uy).astype(np.int32), M - 2)
        fx = ux - i0
        fy = uy - j0
        i1 = i0 + 1
        j1 = j0 + 1

        # Accumulate 4 bilinear corners
        c00 = i0 * M + j0
        c10 = i1 * M + j0
        c01 = i0 * M + j1
        c11 = i1 * M + j1

        rows_list.extend([global_r, global_r, global_r, global_r])
        cols_list.extend([c00, c10, c01, c11])
        vals_list.extend(
            [
                dt * (1.0 - fx) * (1.0 - fy),
                dt * fx * (1.0 - fy),
                dt * (1.0 - fx) * fy,
                dt * fx * fy,
            ]
        )

    rows = np.concatenate(rows_list)
    cols = np.concatenate(cols_list)
    vals = np.concatenate(vals_list)
    W = sp.coo_matrix((vals, (rows, cols)), shape=(J, M * M), dtype=np.float64).tocsr()
    W.sum_duplicates()
    return W, coords


# ---------------------------------------------------------------------------
# Continuous-Motion Ground-Truth Field & Dataset Generator (M_true = 768)
# ---------------------------------------------------------------------------


def eval_ground_truth_field(M: int, u: float) -> np.ndarray:
    """Evaluate theta^dagger(xi; u) on the M x M cell-center grid."""
    xi = (np.arange(M, dtype=np.float64) + 0.5) / float(M)
    X, Y = np.meshgrid(xi, xi, indexing="ij")
    c1x, c1y = 0.36 + 0.11 * u, 0.52 + 0.06 * u
    w1 = 0.10 + 0.02 * (u**2)
    c2x, c2y = 0.65 - 0.10 * u, 0.46 - 0.06 * u
    w2 = 0.10
    c3x, c3y = 0.50, 0.50 + 0.07 * u
    w3 = 0.09 + 0.02 * (1.0 - u**2)
    return (
        1.30 * np.exp(-((X - c1x) ** 2 + (Y - c1y) ** 2) / (2.0 * w1**2))
        + 1.20 * np.exp(-((X - c2x) ** 2 + (Y - c2y) ** 2) / (2.0 * w2**2))
        - 1.20 * np.exp(-((X - c3x) ** 2 + (Y - c3y) ** 2) / (2.0 * w3**2))
    )


def _eval_true_sinograms(
    W_csr: sp.csr_matrix,
    M_true: int,
    us: np.ndarray,
    mu0: float = MU0_BEER_LAMBERT,
) -> np.ndarray:
    """Compute F_j(theta^dagger(u)) for each u in `us`, returning shape (len(us), J)."""
    out = np.empty((len(us), W_csr.shape[0]), dtype=np.float64)
    # Deduplicate identical u values (e.g. static Scenario 2B) for speed
    uniq_u, inv_idx = np.unique(us, return_inverse=True)
    uniq_F = np.empty((len(uniq_u), W_csr.shape[0]), dtype=np.float64)
    for k, u in enumerate(uniq_u):
        th = eval_ground_truth_field(M_true, float(u))
        line_int = W_csr @ np.exp(th.ravel())
        uniq_F[k] = np.exp(-mu0 * line_int)
    out[:] = uniq_F[inv_idx]
    return out


MotionMode = Literal["sinusoidal", "uniform", "static"]


@dataclass(frozen=True)
class TomographyDataset:
    """Fixed high-resolution (M_true = 768) tomography dataset."""

    scenario: str
    motion_mode: MotionMode
    sigma: float
    mu0: float
    s_train: int
    s_val: int
    s_test: int
    seed_data: int
    m_true: int
    # Measurements: shape (S, J)
    y_train: np.ndarray
    y_val: np.ndarray
    y_test: np.ndarray
    # Noise-free ground truth sinograms
    f_train_true: np.ndarray
    f_val_true: np.ndarray
    f_test_true: np.ndarray
    # Phase samples u
    u_train: np.ndarray
    u_val: np.ndarray
    u_test: np.ndarray
    # Ray coordinates (alpha, r)
    x_train: np.ndarray
    x_val: np.ndarray
    x_test: np.ndarray
    # Oracle draws (512, J_test) and (512, J_val)
    oracle_f_test: np.ndarray
    oracle_f_val: np.ndarray
    oracle_u: np.ndarray

    @property
    def j_train(self) -> int:
        return int(self.y_train.shape[1])

    @property
    def j_val(self) -> int:
        return int(self.y_val.shape[1])

    @property
    def j_test(self) -> int:
        return int(self.y_test.shape[1])

    @property
    def n_train(self) -> int:
        return int(self.y_train.size)

    @property
    def n_val(self) -> int:
        return int(self.y_val.size)

    @property
    def n_test(self) -> int:
        return int(self.y_test.size)


_W_TRUE_CACHE: Dict[Tuple[int, int], Tuple[sp.csr_matrix, sp.csr_matrix, sp.csr_matrix, np.ndarray, np.ndarray, np.ndarray]] = {}


def _get_true_ray_matrices(m_true: int, q_quad: int):
    key = (m_true, q_quad)
    if key not in _W_TRUE_CACHE:
        W_tr, x_tr = build_ray_matrix_csr(m_true, TRAIN_ANGLE_IDXS, q_quad=q_quad)
        W_va, x_va = build_ray_matrix_csr(m_true, VAL_ANGLE_IDXS, q_quad=q_quad)
        W_te, x_te = build_ray_matrix_csr(m_true, TEST_ANGLE_IDXS, q_quad=q_quad)
        _W_TRUE_CACHE[key] = (W_tr, W_va, W_te, x_tr, x_va, x_te)
    return _W_TRUE_CACHE[key]


def build_dataset(
    scenario: Literal["2A", "2B"] = "2A",
    s_train: int = 64,
    motion_mode: Optional[MotionMode] = None,
    sigma: float = 0.020,
    mu0: float = MU0_BEER_LAMBERT,
    s_val: int = 64,
    s_test: int = 100,
    n_oracle: int = 512,
    seed_data: int = 2026,
    m_true: int = M_TRUE_DEFAULT,
    q_quad: int = Q_QUAD_DEFAULT,
) -> TomographyDataset:
    """Generate fixed ground-truth dataset at M_true = 768.

    For Scenario 2A:
      - motion_mode="sinusoidal": u_s^{train} = -cos(pi*(s - 0.5)/S_train),
        and val/test/oracle draw phi ~ Uniform(0, 2*pi), u = sin(phi) (true
        arcsine U-shaped respiratory phase on [-1, 1]).
      - motion_mode="uniform": u_s^{train} = -1 + 2*(s - 0.5)/S_train,
        and val/test/oracle draw u ~ Uniform(-1, 1).
    For Scenario 2B (static control): u = 0 across all splits.

    Note: validation, test, and oracle RNG streams are seeded independently of
    `s_train` so val/test sets are bit-identical across all training sizes `n`.
    """
    if motion_mode is None:
        motion_mode = "static" if scenario == "2B" else "sinusoidal"
    if scenario == "2B":
        motion_mode = "static"

    W_tr, W_va, W_te, x_tr, x_va, x_te = _get_true_ray_matrices(m_true, q_quad)

    # Independent deterministic RNG streams so val/test/oracle never shift with s_train
    rng_val = np.random.default_rng(seed_data + 101)
    rng_test = np.random.default_rng(seed_data + 202)
    rng_oracle = np.random.default_rng(seed_data + 303)
    rng_train_noise = np.random.default_rng(seed_data + 404 + int(s_train))

    if motion_mode == "static":
        u_train = np.zeros(s_train, dtype=np.float64)
        u_val = np.zeros(s_val, dtype=np.float64)
        u_test = np.zeros(s_test, dtype=np.float64)
        u_oracle = np.zeros(n_oracle, dtype=np.float64)
    elif motion_mode == "sinusoidal":
        # Exact quantile-stratified arcsine points on [-1, 1]
        u_train = -np.cos(math.pi * (np.arange(s_train, dtype=np.float64) + 0.5) / float(s_train))
        u_val = np.sin(rng_val.uniform(0.0, 2.0 * math.pi, size=s_val))
        u_test = np.sin(rng_test.uniform(0.0, 2.0 * math.pi, size=s_test))
        u_oracle = np.sin(rng_oracle.uniform(0.0, 2.0 * math.pi, size=n_oracle))
    elif motion_mode == "uniform":
        u_train = -1.0 + 2.0 * (np.arange(s_train, dtype=np.float64) + 0.5) / float(s_train)
        u_val = rng_val.uniform(-1.0, 1.0, size=s_val)
        u_test = rng_test.uniform(-1.0, 1.0, size=s_test)
        u_oracle = rng_oracle.uniform(-1.0, 1.0, size=n_oracle)
    else:
        raise ValueError(f"Unknown motion_mode: {motion_mode}")

    f_train_true = _eval_true_sinograms(W_tr, m_true, u_train, mu0=mu0)
    f_val_true = _eval_true_sinograms(W_va, m_true, u_val, mu0=mu0)
    f_test_true = _eval_true_sinograms(W_te, m_true, u_test, mu0=mu0)
    oracle_f_val = _eval_true_sinograms(W_va, m_true, u_oracle, mu0=mu0)
    oracle_f_test = _eval_true_sinograms(W_te, m_true, u_oracle, mu0=mu0)

    y_train = f_train_true + rng_train_noise.normal(0.0, sigma, size=f_train_true.shape)
    y_val = f_val_true + rng_val.normal(0.0, sigma, size=f_val_true.shape)
    y_test = f_test_true + rng_test.normal(0.0, sigma, size=f_test_true.shape)

    return TomographyDataset(
        scenario=scenario,
        motion_mode=motion_mode,
        sigma=float(sigma),
        mu0=float(mu0),
        s_train=int(s_train),
        s_val=int(s_val),
        s_test=int(s_test),
        seed_data=int(seed_data),
        m_true=int(m_true),
        y_train=y_train,
        y_val=y_val,
        y_test=y_test,
        f_train_true=f_train_true,
        f_val_true=f_val_true,
        f_test_true=f_test_true,
        u_train=u_train,
        u_val=u_val,
        u_test=u_test,
        x_train=x_tr,
        x_val=x_va,
        x_test=x_te,
        oracle_f_test=oracle_f_test,
        oracle_f_val=oracle_f_val,
        oracle_u=u_oracle,
    )


# ---------------------------------------------------------------------------
# Discretized Mesh-M Forward Model & Exact Analytical Gradients
# ---------------------------------------------------------------------------


class ModelDyn(NamedTuple):
    """Dynamic JAX array bundle passed as explicit JIT args (prevents XLA constant inlining)."""

    sqrt_lam: jnp.ndarray
    sqrt_lam_f32: jnp.ndarray
    W_train: object
    W_val: object
    W_test: object
    y_train: jnp.ndarray


@dataclass
class TomographyModel:
    """Mesh-M forward model & prior operators in JAX float64.

    When `fast_f32_ops=True` (Section 0 item 1 for large consumer-GPU meshes M >= 256),
    2D DCT/IDCT and skinny ray products W @ exp(theta) execute in exact IEEE float32
    (`Precision.HIGHEST`, TF32 disabled) and cast immediately to float64 prior to
    outer Beer-Lambert `exp`, likelihood `exp`, `logsumexp`, Hamiltonian H, and MH tests.
    """

    M: int
    mu0: float
    sigma: float
    use_sparse: bool
    fast_f32_ops: bool
    sqrt_lam: jnp.ndarray       # (M, M) float64
    sqrt_lam_f32: jnp.ndarray   # (M, M) float32
    lam: jnp.ndarray            # (M, M) float64
    W_train: object             # dense (J_tr, M^2) f64/f32 or BCOO sparse
    W_val: object
    W_test: object
    W_train_csr: sp.csr_matrix
    W_val_csr: sp.csr_matrix
    W_test_csr: sp.csr_matrix
    y_train: jnp.ndarray        # (S_tr, J_tr) float64
    y_val: jnp.ndarray          # (S_va, J_va) float64
    y_test: jnp.ndarray         # (S_te, J_te) float64
    forward_mode: Literal["beer_lambert", "linear", "linear_signed"] = "beer_lambert"

    @property
    def dyn(self) -> ModelDyn:
        return ModelDyn(
            sqrt_lam=self.sqrt_lam,
            sqrt_lam_f32=self.sqrt_lam_f32,
            W_train=self.W_train,
            W_val=self.W_val,
            W_test=self.W_test,
            y_train=self.y_train,
        )

    def rebind(self, dyn: ModelDyn) -> "TomographyModel":
        """Lightweight view replacing large array fields with traced JIT arguments."""
        return TomographyModel(
            M=self.M,
            mu0=self.mu0,
            sigma=self.sigma,
            use_sparse=self.use_sparse,
            fast_f32_ops=self.fast_f32_ops,
            sqrt_lam=dyn.sqrt_lam,
            sqrt_lam_f32=dyn.sqrt_lam_f32,
            lam=self.lam,
            W_train=dyn.W_train,
            W_val=dyn.W_val,
            W_test=dyn.W_test,
            W_train_csr=self.W_train_csr,
            W_val_csr=self.W_val_csr,
            W_test_csr=self.W_test_csr,
            y_train=dyn.y_train,
            y_val=self.y_val,
            y_test=self.y_test,
            forward_mode=self.forward_mode,
        )

    @property
    def p_theta(self) -> int:
        return self.M * self.M

    @property
    def s_train(self) -> int:
        return int(self.y_train.shape[0])

    @property
    def j_train(self) -> int:
        return int(self.y_train.shape[1])

    @property
    def n_train(self) -> int:
        return int(self.y_train.size)

    def zeta_to_theta(self, zeta: jnp.ndarray) -> jnp.ndarray:
        """L_M zeta = M * idct2_ortho(sqrt_lam * zeta). Supports (M,M) or (...,M,M)."""
        if self.fast_f32_ops:
            z32 = zeta.astype(jnp.float32)
            return (float(self.M) * idct2_ortho(self.sqrt_lam_f32 * z32)).astype(jnp.float64)
        return float(self.M) * idct2_ortho(self.sqrt_lam * zeta)

    def theta_grad_to_zeta_grad(self, g_theta: jnp.ndarray) -> jnp.ndarray:
        """L_M^T G_theta = M * sqrt_lam * dct2_ortho(G_theta). Supports (...,M,M)."""
        if self.fast_f32_ops:
            g32 = g_theta.astype(jnp.float32)
            return ((float(self.M) * self.sqrt_lam_f32) * dct2_ortho(g32)).astype(jnp.float64)
        return (float(self.M) * self.sqrt_lam) * dct2_ortho(g_theta)

    def _matvec_W(self, W_op, x_flat: jnp.ndarray) -> jnp.ndarray:
        """Apply W_op (J, M^2) to x_flat (..., M^2) -> (..., J) in float64."""
        if self.use_sparse:
            if x_flat.ndim == 1:
                return (W_op @ x_flat).astype(jnp.float64)
            return jax.vmap(lambda v: W_op @ v)(x_flat).astype(jnp.float64)
        if self.fast_f32_ops:
            x32 = x_flat.astype(jnp.float32)
            # For N=1, prevent XLA from fusing the rewritten matvec into adjacent IDCT/exp kLoops (3.4x speedup!)
            is_n1 = (x32.ndim == 1) or (x32.shape[0] == 1)
            if is_n1:
                x32 = jax.lax.optimization_barrier(x32)
            if x32.ndim == 1:
                out = jnp.matmul(W_op, x32, precision=jax.lax.Precision.HIGHEST)
            else:
                out = jnp.matmul(x32, W_op.T, precision=jax.lax.Precision.HIGHEST)
            if is_n1:
                out = jax.lax.optimization_barrier(out)
            return out.astype(jnp.float64)
        if x_flat.ndim == 1:
            return W_op @ x_flat
        return x_flat @ W_op.T

    def _rmatvec_W(self, W_op, u_rays: jnp.ndarray) -> jnp.ndarray:
        """Apply W_op^T (M^2, J) to u_rays (..., J) -> (..., M^2) in float64."""
        if self.use_sparse:
            WT = W_op.T
            if u_rays.ndim == 1:
                return (WT @ u_rays).astype(jnp.float64)
            return jax.vmap(lambda v: WT @ v)(u_rays).astype(jnp.float64)
        if self.fast_f32_ops:
            u32 = u_rays.astype(jnp.float32)
            is_n1 = (u32.ndim == 1) or (u32.shape[0] == 1)
            if is_n1:
                u32 = jax.lax.optimization_barrier(u32)
            out = jnp.matmul(u32, W_op, precision=jax.lax.Precision.HIGHEST)
            if is_n1:
                out = jax.lax.optimization_barrier(out)
            return out.astype(jnp.float64)
        return u_rays @ W_op

    def forward_from_theta(self, theta: jnp.ndarray, split: str = "train") -> jnp.ndarray:
        """Evaluate forward map F_j(theta) for beer_lambert, linear (exp), or linear_signed."""
        W_op = {"train": self.W_train, "val": self.W_val, "test": self.W_test}[split]
        if self.forward_mode == "linear_signed":
            flat = (1.0 + theta).reshape(theta.shape[:-2] + (self.M * self.M,))
            line_int = self._matvec_W(W_op, flat)
            return self.mu0 * line_int
        # Safe clamp on theta to avoid overflow in exp during extreme proposals
        exp_th = jnp.exp(jnp.clip(theta, -30.0, 20.0))
        flat = exp_th.reshape(theta.shape[:-2] + (self.M * self.M,))
        line_int = self._matvec_W(W_op, flat)
        if self.forward_mode == "linear":
            return self.mu0 * line_int
        return jnp.exp(-self.mu0 * line_int)

    def forward_from_zeta(self, zeta: jnp.ndarray, split: str = "train") -> jnp.ndarray:
        """Evaluate F_j(L_M zeta). Supports (M,M) or (B,M,M)."""
        return self.forward_from_theta(self.zeta_to_theta(zeta), split=split)

    def normalized_phi_from_F(self, F: jnp.ndarray, sigma: Optional[float] = None) -> jnp.ndarray:
        """Dimensionless Gaussian kernel exp(-0.5 * ((y_train - F)/sigma)^2) in (0, 1].

        Input F: (J_tr,) -> output (S_tr, J_tr)
        Input F: (B, J_tr) -> output (B, S_tr, J_tr)
        """
        sig = self.sigma if sigma is None else sigma
        inv_2s2 = 0.5 / (sig * sig)
        if F.ndim == 1:
            diff = self.y_train - F[None, :]
        else:
            diff = self.y_train[None, :, :] - F[:, None, :]
        return jnp.exp(-inv_2s2 * (diff * diff))

    def log_normalized_phi_from_F(self, F: jnp.ndarray, sigma: Optional[float] = None) -> jnp.ndarray:
        """Exact log of dimensionless Gaussian kernel -0.5 * ((y_train - F)/sigma)^2."""
        sig = self.sigma if sigma is None else sigma
        inv_2s2 = 0.5 / (sig * sig)
        if F.ndim == 1:
            diff = self.y_train - F[None, :]
        else:
            diff = self.y_train[None, :, :] - F[:, None, :]
        return -inv_2s2 * (diff * diff)

    def pullback_F_grad_to_zeta(
        self,
        theta: jnp.ndarray,
        F: jnp.ndarray,
        dL_dF: jnp.ndarray,
    ) -> jnp.ndarray:
        """Pull back ray gradient dL/dF (..., J_tr) to modal gradient dL/dzeta (..., M, M)."""
        if self.forward_mode == "linear_signed":
            ray_w = self.mu0 * dL_dF
            g_flat = self._rmatvec_W(self.W_train, ray_w)
            return self.theta_grad_to_zeta_grad(g_flat.reshape(theta.shape))
        exp_th = jnp.exp(jnp.clip(theta, -30.0, 20.0))
        if self.forward_mode == "linear":
            ray_w = self.mu0 * dL_dF
        else:
            ray_w = -self.mu0 * F * dL_dF  # (..., J_tr)
        g_flat = self._rmatvec_W(self.W_train, ray_w)  # (..., M^2)
        g_theta = g_flat.reshape(theta.shape) * exp_th
        return self.theta_grad_to_zeta_grad(g_theta)

    def bayes_potential_and_grad(
        self,
        zeta: jnp.ndarray,
        lam_scale: float = 1.0,
    ) -> Tuple[jnp.ndarray, jnp.ndarray]:
        """Log-likelihood potential psi_Bayes(zeta) and grad_zeta psi_Bayes(zeta).

        Target is exp(psi_Bayes(zeta)) * N(zeta; 0, I), where:
            psi_Bayes(zeta) = -lam_scale / (2 * sigma^2) * sum_{s,j} (y_{s,j} - F_j)^2.
        Supports single (M, M) or batched (B, M, M).
        """
        theta = self.zeta_to_theta(zeta)
        F = self.forward_from_theta(theta, split="train")
        inv_s2 = 1.0 / (self.sigma * self.sigma)
        if F.ndim == 1:
            diff = self.y_train - F[None, :]  # (S, J)
            psi = -0.5 * lam_scale * inv_s2 * jnp.sum(diff * diff)
            dpsi_dF = lam_scale * inv_s2 * jnp.sum(diff, axis=0)  # (J,)
        else:
            diff = self.y_train[None, :, :] - F[:, None, :]  # (B, S, J)
            psi = -0.5 * lam_scale * inv_s2 * jnp.sum(diff * diff, axis=(-1, -2))
            dpsi_dF = lam_scale * inv_s2 * jnp.sum(diff, axis=-2)  # (B, J)
        grad_zeta = self.pullback_F_grad_to_zeta(theta, F, dpsi_dF)
        return psi, grad_zeta

    def efp_tilt_and_grad(
        self,
        zeta: jnp.ndarray,
        z_tilde: jnp.ndarray,
        lam: float,
        z_floor: float = 1e-4,
    ) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
        """PrO tilt psi_z(zeta), grad_zeta psi_z(zeta), and phi_tilde(zeta).

        Uses dimensionless normalized features phi_tilde = exp(-0.5*((y-F)/sigma)^2)
        and z_tilde = E_Q[phi_tilde], so psi_z = (lam/n) * sum phi_tilde / max(z_tilde, z_floor)
        is mathematically identical to the unnormalized density tilt while making
        z_floor dimensionless across sigma.
        """
        theta = self.zeta_to_theta(zeta)
        F = self.forward_from_theta(theta, split="train")
        inv_s2 = 1.0 / (self.sigma * self.sigma)
        inv_z = (lam / float(self.n_train)) / jnp.maximum(z_tilde, z_floor)  # (S, J)
        if F.ndim == 1:
            diff = self.y_train - F[None, :]  # (S, J)
            phi = jnp.exp(-0.5 * inv_s2 * (diff * diff))
            weighted = phi * inv_z
            psi = jnp.sum(weighted)
            # d/dF exp(-0.5*(y-F)^2/s^2) = ((y-F)/s^2) * phi
            dpsi_dF = inv_s2 * jnp.sum(weighted * diff, axis=0)  # (J,)
        else:
            diff = self.y_train[None, :, :] - F[:, None, :]  # (B, S, J)
            phi = jnp.exp(-0.5 * inv_s2 * (diff * diff))
            weighted = phi * inv_z[None, :, :]
            psi = jnp.sum(weighted, axis=(-1, -2))
            dpsi_dF = inv_s2 * jnp.sum(weighted * diff, axis=-2)  # (B, J)
        grad_zeta = self.pullback_F_grad_to_zeta(theta, F, dpsi_dF)
        return psi, grad_zeta, phi

    def efp_tilt_only(
        self,
        zeta: jnp.ndarray,
        z_tilde: jnp.ndarray,
        lam: float,
        z_floor: float = 1e-4,
    ) -> jnp.ndarray:
        """PrO tilt psi_z(zeta) only (no gradient pullback), for fast gradient-free MH moves."""
        F = self.forward_from_zeta(zeta, split="train")
        inv_s2 = 1.0 / (self.sigma * self.sigma)
        inv_z = (lam / float(self.n_train)) / jnp.maximum(z_tilde, z_floor)
        if F.ndim == 1:
            diff = self.y_train - F[None, :]
            return jnp.sum(jnp.exp(-0.5 * inv_s2 * (diff * diff)) * inv_z)
        diff = self.y_train[None, :, :] - F[:, None, :]
        return jnp.sum(jnp.exp(-0.5 * inv_s2 * (diff * diff)) * inv_z[None, :, :], axis=(-1, -2))


def build_model(
    dataset: TomographyDataset,
    M: int,
    q_quad: int = Q_QUAD_DEFAULT,
    use_sparse: Optional[bool] = None,
    fast_f32_ops: Optional[bool] = None,
) -> TomographyModel:
    """Construct mesh-M TomographyModel bound to `dataset`.

    For M >= 256, defaults to dense IEEE float32 (`fast_f32_ops=True`, TF32 disabled)
    for 2D DCT/IDCT and ray products cast immediately to float64 (Section 0 item 1),
    which is ~33x faster than sparse BCOO on consumer GPUs while keeping all states,
    exp, logsumexp, Hamiltonians, and MH accept/reject tests strictly in float64.
    """
    if fast_f32_ops is None:
        fast_f32_ops = M >= 256
    if use_sparse is None:
        use_sparse = False

    lam_np = get_prior_eigenvalues(M, m_true=dataset.m_true)
    sqrt_lam_np = np.sqrt(lam_np)

    W_tr_csr, _ = build_ray_matrix_csr(M, TRAIN_ANGLE_IDXS, q_quad=q_quad)
    W_va_csr, _ = build_ray_matrix_csr(M, VAL_ANGLE_IDXS, q_quad=q_quad)
    W_te_csr, _ = build_ray_matrix_csr(M, TEST_ANGLE_IDXS, q_quad=q_quad)

    w_dtype = jnp.float32 if fast_f32_ops else jnp.float64
    w_np_dtype = np.float32 if fast_f32_ops else np.float64

    def _to_jax_op(W_csr: sp.csr_matrix):
        if use_sparse:
            return jsparse.BCOO.from_scipy_sparse(W_csr.astype(w_np_dtype))
        return jnp.asarray(W_csr.toarray(), dtype=w_dtype)

    return TomographyModel(
        M=int(M),
        mu0=float(dataset.mu0),
        sigma=float(dataset.sigma),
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
        y_train=jnp.asarray(dataset.y_train, dtype=jnp.float64),
        y_val=jnp.asarray(dataset.y_val, dtype=jnp.float64),
        y_test=jnp.asarray(dataset.y_test, dtype=jnp.float64),
    )


# ---------------------------------------------------------------------------
# MAP Fit & Mesh-Invariant Low-Frequency Subspace Preconditioner
# ---------------------------------------------------------------------------


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class SubspacePrecond:
    """Exact orthogonal subspace-eigen mass preconditioner for Hilbert-space inf-GHMC.

    Acts as M(c) = I + Q diag(c * eigvals) Q^T on the K x K low-frequency DCT corner
    where Q has shape (K^2, r) with orthonormal columns (Q^T Q = I_r, r <= K^2),
    and identically as I on the orthogonal complement and all high-frequency modes.
    Because K <= 28 and r <= 256 are fixed independently of M (32 -> 512), cost is
    O(1) in M and all unpreconditioned prior modes rotate with zero discretization error.
    """

    K: int                    # Static low-frequency block side (min(M, 28))
    Q: jnp.ndarray            # (K^2, r) orthonormal eigenvectors (columns)
    eigvals: jnp.ndarray      # (r,) non-negative Gauss-Newton eigenvalues (at scale=1.0)
    scale: float              # Effective multiplier c (e.g. lam/n, or tau * lam/n for NRPT)
    zeta_map: jnp.ndarray     # (M, M) Bayes MAP state in whitened coords

    def tree_flatten(self):
        return (self.Q, self.eigvals, self.zeta_map), (int(self.K), float(self.scale))

    @classmethod
    def tree_unflatten(cls, aux_data, children):
        K, scale = aux_data
        Q, eigvals, zeta_map = children
        return cls(K=K, Q=Q, eigvals=eigvals, scale=scale, zeta_map=zeta_map)

    @property
    def mass_eigs(self) -> jnp.ndarray:
        return 1.0 + self.scale * self.eigvals

    @property
    def inv_sqrt_mass_eigs(self) -> jnp.ndarray:
        return 1.0 / jnp.sqrt(self.mass_eigs)

    def with_scale(self, new_scale: float) -> "SubspacePrecond":
        return SubspacePrecond(
            K=self.K,
            Q=self.Q,
            eigvals=self.eigvals,
            scale=float(new_scale),
            zeta_map=self.zeta_map,
        )


def make_identity_precond(M: int, K: int = 1) -> SubspacePrecond:
    """Trivial identity preconditioner (M = I) for ablations."""
    return SubspacePrecond(
        K=K,
        Q=jnp.eye(K * K, dtype=jnp.float64),
        eigvals=jnp.zeros((K * K,), dtype=jnp.float64),
        scale=0.0,
        zeta_map=jnp.zeros((M, M), dtype=jnp.float64),
    )


def fit_bayes_map(model: TomographyModel, maxiter: int = 150) -> np.ndarray:
    """Fit Bayes MAP zeta_MAP via SciPy L-BFGS-B in strict float64."""
    M = model.M
    dyn = model.dyn

    @jax.jit
    def _neg_logp_and_grad(z_flat: jnp.ndarray, d: ModelDyn):
        m = model.rebind(d)
        z = z_flat.reshape((M, M))
        psi, g_psi = m.bayes_potential_and_grad(z, lam_scale=1.0)
        val = 0.5 * jnp.sum(z * z) - psi
        grad = z - g_psi
        return val, grad.ravel()

    def _obj(x_np: np.ndarray):
        v, g = _neg_logp_and_grad(jnp.asarray(x_np, dtype=jnp.float64), dyn)
        return float(v), np.asarray(g, dtype=np.float64)

    x0 = np.zeros(M * M, dtype=np.float64)
    ftol = 1e-7 if model.fast_f32_ops else 1e-12
    res = minimize(_obj, x0, jac=True, method="L-BFGS-B", options={"maxiter": maxiter, "ftol": ftol})
    return res.x.reshape((M, M))


def build_subspace_precond(
    model: TomographyModel,
    K_max: int = 28,
    max_rank: int = 256,
    eig_thresh: float = 0.25,
    scale: float = 1.0,
    damping: float = 1.0,
    precond_mode: Literal["map", "prior", "blended"] = "map",
) -> SubspacePrecond:
    """Build exact low-frequency K x K Gauss-Newton eigen-preconditioner.

    Modes:
      - "map" (default): H_GN evaluated at Bayes MAP theta_MAP.
      - "prior": H_GN evaluated at theta = 0 (uniform Radon Gram matrix across all pixels,
        avoiding zero-weight blind spots on air/moving-block regions).
      - "blended": 0.5 * H_GN(theta = 0) + 0.5 * H_GN(theta_MAP), capturing both sharp
        object curvature and uniform Radon curvature for air/moving regions.

    Retains the top r <= max_rank orthonormal eigenvectors of H_GN,low with
    eigenvalue >= eig_thresh, yielding M(c) = I + Q_r diag(c * d_r) Q_r^T.
    """
    M = model.M
    K = min(M, int(K_max))
    zeta_map_np = fit_bayes_map(model)
    zeta_map = jnp.asarray(zeta_map_np, dtype=jnp.float64)
    sqrt_lam_low = np.asarray(model.sqrt_lam[:K, :K], dtype=np.float64)
    J_tr = model.j_train

    @jax.jit
    def _rows_to_dct_low(rows_2d: jnp.ndarray) -> jnp.ndarray:
        d = dct2_ortho(rows_2d)
        return d[:, :K, :K]

    def _compute_H_at_zeta(z_ref: jnp.ndarray) -> np.ndarray:
        th_ref = model.zeta_to_theta(z_ref)
        F_ref = model.forward_from_theta(th_ref, split="train")
        exp_th = np.asarray(jnp.exp(jnp.clip(th_ref, -30.0, 20.0)), dtype=np.float64).ravel()
        F_np = np.asarray(F_ref, dtype=np.float64)
        if model.forward_mode == "linear_signed":
            W_scaled = model.W_train_csr
        else:
            W_scaled = model.W_train_csr.multiply(exp_th[None, :]).tocsr()
        J_low = np.empty((J_tr, K * K), dtype=np.float64)
        batch = 64
        for s in range(0, J_tr, batch):
            e = min(J_tr, s + batch)
            dense_rows = W_scaled[s:e].toarray().reshape((e - s, M, M))
            d_low = np.asarray(_rows_to_dct_low(jnp.asarray(dense_rows, dtype=jnp.float64)))
            if model.forward_mode == "beer_lambert":
                coeff = (-model.mu0 * float(M) / model.sigma) * F_np[s:e, None, None]
            else:
                coeff = model.mu0 * float(M) / model.sigma
            J_low[s:e] = (coeff * sqrt_lam_low[None, :, :] * d_low).reshape((e - s, K * K))
        H = (float(model.s_train) * float(damping)) * (J_low.T @ J_low)
        return 0.5 * (H + H.T)

    if precond_mode == "map":
        H_low = _compute_H_at_zeta(zeta_map)
    elif precond_mode == "prior":
        H_low = _compute_H_at_zeta(jnp.zeros((M, M), dtype=jnp.float64))
    elif precond_mode == "blended":
        H_low = 0.5 * _compute_H_at_zeta(zeta_map) + 0.5 * _compute_H_at_zeta(
            jnp.zeros((M, M), dtype=jnp.float64)
        )
    else:
        raise ValueError(f"Unknown precond_mode: {precond_mode}")

    eigvals, Q = np.linalg.eigh(H_low)
    order = np.argsort(-eigvals)
    eigvals = np.maximum(eigvals[order], 0.0)
    Q = Q[:, order]
    keep = np.nonzero(eigvals >= eig_thresh)[0]
    r = max(1, min(len(keep), int(max_rank)))
    eigvals_r = eigvals[:r]
    Q_r = Q[:, :r]

    return SubspacePrecond(
        K=K,
        Q=jnp.asarray(Q_r, dtype=jnp.float64),
        eigvals=jnp.asarray(eigvals_r, dtype=jnp.float64),
        scale=float(scale),
        zeta_map=zeta_map,
    )
