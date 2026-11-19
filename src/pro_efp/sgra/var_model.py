"""EHT Sgr A* Paper IV broken-power-law variability noise model (M3 / M3-fixed).

Implements §4.1 of `markdowns/revised_pro_eht_follow_up_specification.md`:
  - Broken-power-law variability variance sigma_var^2(|u|; phi) added to baseline visibility
    variance before propagating to closure-phase concentrations kappa_j(phi).
  - Smooth unconstrained parameterization z_phi in R^4 with exact pushforward priors
    (including log-Jacobian determinants) for:
      * log a_4 ~ N(log 0.02, 0.5^2)
      * b       ~ Uniform(2.2, 3.2)
      * log u_0 ~ Uniform(log 0.37, log 1.45)
      * c       ~ Uniform(1.5, 2.5)
  - Exact log-likelihoods including all phi-dependent log-normalizing constants
    (-0.5 log(2 pi sigma_tot^2) and -log(2 pi) - kappa - log I_0e(kappa)).
  - Joint blocked NRPT-pHMC sampler for (theta, z_phi) updating theta | z_phi with
    M_block Split-Prior HMC and z_phi | theta with 4D HMC using cached observables.
"""

from __future__ import annotations

import math
import time
from typing import TYPE_CHECKING, Any, Dict, Tuple

import pro_efp.config  # noqa: F401
import jax
import jax.numpy as jnp
import numpy as np

from pro_efp.kernels import init_dual_averaging, update_dual_averaging
from pro_efp.sgra.evaluator import (
    IDX_HIGH,
    IDX_LOW,
    INV_PERM,
    K_HIGH,
    K_LOW,
    _adapt_nrpt_betas_nonsat,
    build_symmetric_ring_ref,
    compute_rank_split_rhat_and_bulk_ess,
    estimate_log_z_bar_and_ss,
    fit_block_eigenspace_metric,
)
from pro_efp.sgra.model import DIM_K, LOG_2PI, SgrAResolveModel

if TYPE_CHECKING:
    from pro_efp.sgra.warmstart import WarmStartBundle

# Published EHT Paper IV mid-range fixed values (M3-fixed)
M3_FIXED_PHI: Dict[str, float] = {
    "a4": 0.02,
    "b": 2.7,
    "u0": 0.73,
    "c": 2.0,
}

# Prior constants
_LOG_A4_MEAN = math.log(0.02)
_LOG_A4_STD = 0.5
_B_LOW = 2.2
_B_SPAN = 3.2 - 2.2
_LOG_U0_LOW = math.log(0.37)
_LOG_U0_SPAN = math.log(1.45) - math.log(0.37)
_C_LOW = 1.5
_C_SPAN = 2.5 - 1.5
_KAPPA_MAX = 400.0

_M3_NRPT_JIT_CACHE: Dict[Tuple[Any, ...], Any] = {}


def sigma_var_sq_np(
    uvdist_gl: np.ndarray, a4: float, b: float, u0: float, c: float
) -> np.ndarray:
    """NumPy evaluation of EHT Paper IV Eq. 8 variability variance sigma_var^2(|u|; phi)."""
    u_safe = np.maximum(np.asarray(uvdist_gl, dtype=np.float64), 1e-9)
    log_u0 = math.log(float(u0))
    log_num = np.logaddexp(0.0, (b + c) * (math.log(4.0) - log_u0))
    log_den = np.logaddexp(0.0, (b + c) * (np.log(u_safe) - log_u0))
    log_svar2 = 2.0 * math.log(float(a4)) + c * (np.log(u_safe) - math.log(4.0)) + log_num - log_den
    return np.exp(log_svar2)


def unpack_phi_from_z(
    z_phi: jnp.ndarray,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Map unconstrained z_phi (..., 4) -> (a4, b, u0, c) in physical parameter space."""
    log_a4 = jnp.clip(_LOG_A4_MEAN + _LOG_A4_STD * z_phi[..., 0], -30.0, 10.0)
    a4 = jnp.exp(log_a4)
    b = _B_LOW + _B_SPAN * jax.nn.sigmoid(z_phi[..., 1])
    log_u0 = _LOG_U0_LOW + _LOG_U0_SPAN * jax.nn.sigmoid(z_phi[..., 2])
    u0 = jnp.exp(log_u0)
    c = _C_LOW + _C_SPAN * jax.nn.sigmoid(z_phi[..., 3])
    return a4, b, u0, c


def pack_phi_to_z(a4: float, b: float, u0: float, c: float) -> np.ndarray:
    """Inverse map (a4, b, u0, c) -> unconstrained z_phi (4,)."""
    z0 = (math.log(float(a4)) - _LOG_A4_MEAN) / _LOG_A4_STD

    def _logit(p: float) -> float:
        p_c = min(max(p, 1e-12), 1.0 - 1e-12)
        return math.log(p_c / (1.0 - p_c))

    z1 = _logit((float(b) - _B_LOW) / _B_SPAN)
    z2 = _logit((math.log(float(u0)) - _LOG_U0_LOW) / _LOG_U0_SPAN)
    z3 = _logit((float(c) - _C_LOW) / _C_SPAN)
    return np.array([z0, z1, z2, z3], dtype=np.float64)


def log_prior_z_phi(z_phi: jnp.ndarray) -> jnp.ndarray:
    """Exact log prior density in unconstrained z_phi space (includes sigmoid log-Jacobians).

    z_0 ~ N(0, 1), z_1, z_2, z_3 ~ Logistic(0, 1) independently:
      log p(z_phi) = -0.5 z_0^2 - 0.5 log(2 pi) - sum_{m=1}^3 [softplus(z_m) + softplus(-z_m)].
    """
    lp_0 = -0.5 * jnp.square(z_phi[..., 0]) - 0.5 * LOG_2PI
    z_u = z_phi[..., 1:]
    lp_u = -jnp.sum(jax.nn.softplus(z_u) + jax.nn.softplus(-z_u), axis=-1)
    return lp_0 + lp_u


def sample_prior_z_phi(key: jax.Array, shape: Tuple[int, ...]) -> jnp.ndarray:
    """Draw exact i.i.d. samples from p(z_phi) with shape (*shape, 4)."""
    k0, ku = jax.random.split(key)
    z0 = jax.random.normal(k0, shape=shape + (1,), dtype=jnp.float64)
    u = jax.random.uniform(ku, shape=shape + (3,), dtype=jnp.float64, minval=1e-12, maxval=1.0 - 1e-12)
    zu = jnp.log(u) - jnp.log1p(-u)
    return jnp.concatenate([z0, zu], axis=-1)


def sigma_var_sq_jax(
    uvdist_gl: jnp.ndarray,
    a4: jnp.ndarray,
    b: jnp.ndarray,
    u0: jnp.ndarray,
    c: jnp.ndarray,
) -> jnp.ndarray:
    """Differentiable JAX evaluation of EHT Paper IV Eq. 8 sigma_var^2(|u|; phi).

    uvdist_gl has shape (..._data,) and a4, b, u0, c have shape (*batch_shape,).
    Returns shape (*batch_shape, ..._data).
    """
    u_safe = jnp.maximum(uvdist_gl, 1e-9)
    ndim_data = u_safe.ndim
    expand = (...,) + (None,) * ndim_data

    log_a4 = jnp.log(jnp.maximum(a4, 1e-30))[expand]
    b_e = b[expand]
    log_u0 = jnp.log(jnp.maximum(u0, 1e-30))[expand]
    c_e = c[expand]
    log_u = jnp.log(u_safe)
    log_4 = math.log(4.0)

    bp_c = b_e + c_e
    log_num = jnp.logaddexp(0.0, bp_c * (log_4 - log_u0))
    log_den = jnp.logaddexp(0.0, bp_c * (log_u - log_u0))
    log_svar2 = 2.0 * log_a4 + c_e * (log_u - log_4) + log_num - log_den
    return jnp.exp(jnp.clip(log_svar2, -80.0, 20.0))


def eval_m3_sigma_and_kappa_from_z(
    model: SgrAResolveModel,
    z_phi: jnp.ndarray,
    split: str = "train",
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Compute differentiable (sigma_tot_amp, kappa_cp) for batch of z_phi (*B, 4).

    Uses the exact same variance-addition and closure-phase propagation formula as Phase 1.2:
      sigma_tot_i^2(phi) = sigma_base_i^2 + sigma_var^2(|u_i|; phi)
      sigma_psi_j^2(phi) = sigma_psi_base_j^2 + sum_{k=1}^3 sigma_var^2(|u_{j,k}|; phi) / A_{j,k}^2
      kappa_j(phi)       = min(1 / sigma_psi_j^2(phi), 400.0).
    """
    a4, b, u0, c = unpack_phi_from_z(z_phi)
    if split == "train":
        amp_base_var = model.tr_amp_base_var
        amp_u_gl = model.tr_amp_uvdist_gl
        cp_base_var = model.tr_cp_base_var
        cp_leg_amp = model.tr_cp_leg_amp
        cp_leg_u_gl = model.tr_cp_leg_uvdist_gl
    elif split == "test":
        amp_base_var = model.te_amp_base_var
        amp_u_gl = model.te_amp_uvdist_gl
        cp_base_var = model.te_cp_base_var
        cp_leg_amp = model.te_cp_leg_amp
        cp_leg_u_gl = model.te_cp_leg_uvdist_gl
    else:
        raise ValueError(f"Unknown split: {split}")

    svar2_amp = sigma_var_sq_jax(amp_u_gl, a4, b, u0, c)
    sig_tot_amp = jnp.sqrt(amp_base_var + svar2_amp)

    svar2_legs = sigma_var_sq_jax(cp_leg_u_gl, a4, b, u0, c)  # (*B, n_cp, 3)
    leg_amp_sq = jnp.maximum(jnp.square(cp_leg_amp), 1e-12)
    cp_var_tot = cp_base_var + jnp.sum(svar2_legs / leg_amp_sq, axis=-1)
    kappa_cp = jnp.minimum(1.0 / jnp.maximum(cp_var_tot, 1e-12), _KAPPA_MAX)
    return sig_tot_amp, kappa_cp


def m3_ell_from_observables(
    model: SgrAResolveModel,
    mod_amp: jnp.ndarray,
    cos_diff: jnp.ndarray,
    z_phi: jnp.ndarray,
    split: str = "train",
) -> jnp.ndarray:
    """Compute exact per-observation M3 log-likelihoods (*B, n_obs) with all normalizing constants."""
    sig_tot_amp, kappa_cp = eval_m3_sigma_and_kappa_from_z(model, z_phi, split=split)
    obs_amp = model.tr_amp_obs if split == "train" else model.te_amp_obs

    var_amp = jnp.square(sig_tot_amp)
    diff_amp = obs_amp - mod_amp
    ell_amp = -0.5 * jnp.log(2.0 * math.pi * var_amp) - 0.5 * jnp.square(diff_amp) / var_amp

    # Exact von Mises log-likelihood: kappa*(cos(dpsi) - 1) - log(2*pi) - log(i0e(kappa))
    # Algebraically identical to kappa*cos(dpsi) - log(2*pi) - log(I_0(kappa)), overflow-free.
    ell_cp = kappa_cp * (cos_diff - 1.0) - LOG_2PI - jnp.log(jax.scipy.special.i0e(kappa_cp))
    return jnp.concatenate([ell_amp, ell_cp], axis=-1)


def m3_data_pot_and_grad_xi_batch(
    model: SgrAResolveModel,
    xi_batch: jnp.ndarray,
    z_phi_batch: jnp.ndarray,
    lik_scale: float = 1.0,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Compute U_M3(xi, z_phi) = -lik_scale * sum_i ell_i(xi, z_phi), grad_xi U_M3,
    and cached (mod_amp, cos_diff) in ONE forward+backward pass.
    """
    scale_j = jnp.asarray(lik_scale, dtype=jnp.float64)

    def _sum_u(x_b: jnp.ndarray):
        mod_amp, _, cos_diff = model.observables_and_cosdiff_batch(x_b, split="train")
        ell = m3_ell_from_observables(model, mod_amp, cos_diff, z_phi_batch, split="train")
        u_vec = -scale_j * jnp.sum(ell, axis=-1)
        return jnp.sum(u_vec), (u_vec, mod_amp, cos_diff)

    (_, (u_vec, mod_amp, cos_diff)), grad_xi = jax.value_and_grad(_sum_u, has_aux=True)(xi_batch)
    return u_vec, grad_xi, mod_amp, cos_diff


def _get_compiled_m3_nrpt_kernels(
    model: SgrAResolveModel,
    n_ladders: int,
    m_rep: int,
    l_eval: int,
    n_phi_steps: int,
    l_phi: int,
    lik_scale: float = 1.0,
):
    """Build and cache JIT-compiled joint (theta, z_phi) NRPT-pHMC kernels for M3."""
    cache_key = (
        id(model),
        int(n_ladders),
        int(m_rep),
        int(l_eval),
        int(n_phi_steps),
        int(l_phi),
        float(lik_scale),
    )
    if cache_key in _M3_NRPT_JIT_CACHE:
        return _M3_NRPT_JIT_CACHE[cache_key]

    n_mcmc = n_ladders * m_rep
    k_dim = model.k
    idx_low_j = jnp.asarray(IDX_LOW)
    idx_high_j = jnp.asarray(IDX_HIGH)
    inv_perm_j = jnp.asarray(INV_PERM)
    eps_cap = 1.50 / float(l_eval)
    eps_phi_cap = 0.80
    scale_j = jnp.float64(lik_scale)

    @jax.jit
    def init_state_fn(xi_all: jnp.ndarray, zphi_all: jnp.ndarray):
        n_tot = n_ladders * (m_rep + 1)
        u_f, g_f, ma_f, cd_f = m3_data_pot_and_grad_xi_batch(
            model,
            xi_all.reshape(n_tot, k_dim),
            zphi_all.reshape(n_tot, 4),
            lik_scale=lik_scale,
        )
        return (
            u_f.reshape(n_ladders, m_rep + 1),
            g_f.reshape(n_ladders, m_rep + 1, k_dim),
            ma_f.reshape(n_ladders, m_rep + 1, model.n_amp_train),
            cd_f.reshape(n_ladders, m_rep + 1, model.n_cp_train),
        )

    def _phi_pot_and_grad(
        zphi_b: jnp.ndarray,
        mod_amp_b: jnp.ndarray,
        cos_diff_b: jnp.ndarray,
        b_flat: jnp.ndarray,
    ) -> Tuple[jnp.ndarray, jnp.ndarray]:
        """Target potential for z_phi | theta: -log p(z_phi) + beta * U_M3(theta, z_phi)."""

        def _sum_v(zp: jnp.ndarray):
            ell = m3_ell_from_observables(model, mod_amp_b, cos_diff_b, zp, split="train")
            u_data = -scale_j * jnp.sum(ell, axis=-1)
            v_vec = -log_prior_z_phi(zp) + b_flat * u_data
            return jnp.sum(v_vec), v_vec

        (_, v_vec), g_zp = jax.value_and_grad(_sum_v, has_aux=True)(zphi_b)
        return v_vec, g_zp

    def _one_m3_nrpt_round(
        round_idx: jnp.ndarray,
        base_key: jax.Array,
        xi_all: jnp.ndarray,
        zphi_all: jnp.ndarray,
        u_all: jnp.ndarray,
        g_all: jnp.ndarray,
        ma_all: jnp.ndarray,
        cd_all: jnp.ndarray,
        dir_tag: jnp.ndarray,
        betas: jnp.ndarray,
        eps_xi: jnp.ndarray,
        eps_phi: jnp.ndarray,
        xi_ref: jnp.ndarray,
        q_low: jnp.ndarray,
        lam_low: jnp.ndarray,
        var_high: jnp.ndarray,
    ):
        rk = jax.random.fold_in(base_key, round_idx)
        k_ref_xi, k_ref_phi, k_vel, k_mh, k_phi, k_sw = jax.random.split(rk, 6)

        # 1. Exact i.i.d. regeneration at beta_0 = 0 from Pi_ref(xi) x p(z_phi)
        xi_0 = xi_ref[None, :] + jax.random.normal(k_ref_xi, (n_ladders, k_dim), dtype=jnp.float64)
        zphi_0 = sample_prior_z_phi(k_ref_phi, (n_ladders,))
        u_0, g_0, ma_0, cd_0 = m3_data_pot_and_grad_xi_batch(
            model, xi_0, zphi_0, lik_scale=lik_scale
        )
        bad_0 = (~jnp.isfinite(u_0)) | jnp.any(~jnp.isfinite(g_0), axis=1)
        u_0 = jnp.where(bad_0, jnp.float64(1e12), u_0)
        g_0 = jnp.where(bad_0[:, None], jnp.zeros_like(g_0), g_0)
        dir_0 = jnp.ones((n_ladders,), dtype=jnp.int32)

        # 2. Move A: Update xi | z_phi via M_block Split-Prior HMC (L = l_eval)
        b_pos = betas[1:]  # (M,)
        b_flat = jnp.broadcast_to(b_pos[None, :], (n_ladders, m_rep)).reshape(n_mcmc)
        c_bm = (1.0 - b_pos)[:, None] * xi_ref[None, :]
        c_low_f = jnp.broadcast_to(
            c_bm[:, idx_low_j][None, :, :], (n_ladders, m_rep, K_LOW)
        ).reshape(n_mcmc, K_LOW)
        c_high_f = jnp.broadcast_to(
            c_bm[:, idx_high_j][None, :, :], (n_ladders, m_rep, K_HIGH)
        ).reshape(n_mcmc, K_HIGH)

        om_low_m = jax.lax.rsqrt(1.0 + b_pos[:, None] * lam_low[None, :])
        om_high_m = jax.lax.rsqrt(1.0 + b_pos[:, None] * var_high[None, :])

        ang_low_f = jnp.broadcast_to(
            (eps_xi[:, None] * om_low_m)[None, :, :], (n_ladders, m_rep, K_LOW)
        ).reshape(n_mcmc, K_LOW)
        ang_high_f = jnp.broadcast_to(
            (eps_xi[:, None] * om_high_m)[None, :, :], (n_ladders, m_rep, K_HIGH)
        ).reshape(n_mcmc, K_HIGH)
        cos_l, sin_l = jnp.cos(ang_low_f), jnp.sin(ang_low_f)
        cos_h, sin_h = jnp.cos(ang_high_f), jnp.sin(ang_high_f)

        kick_l = jnp.broadcast_to(
            (0.5 * eps_xi[:, None] * b_pos[:, None] * om_low_m)[None, :, :],
            (n_ladders, m_rep, K_LOW),
        ).reshape(n_mcmc, K_LOW)
        kick_h = jnp.broadcast_to(
            (0.5 * eps_xi[:, None] * b_pos[:, None] * om_high_m)[None, :, :],
            (n_ladders, m_rep, K_HIGH),
        ).reshape(n_mcmc, K_HIGH)

        xi_m_c = xi_all[:, 1:, :].reshape(n_mcmc, k_dim)
        zphi_m_c = zphi_all[:, 1:, :].reshape(n_mcmc, 4)
        u_m_c = u_all[:, 1:].reshape(n_mcmc)
        g_m_c = g_all[:, 1:, :].reshape(n_mcmc, k_dim)
        ma_m_c = ma_all[:, 1:, :].reshape(n_mcmc, model.n_amp_train)
        cd_m_c = cd_all[:, 1:, :].reshape(n_mcmc, model.n_cp_train)

        y_eig_0 = (xi_m_c[:, idx_low_j] - c_low_f) @ q_low
        y_high_0 = xi_m_c[:, idx_high_j] - c_high_f
        vu_0 = jax.random.normal(k_vel, (n_mcmc, k_dim), dtype=jnp.float64)
        u_eig_0 = vu_0[:, :K_LOW]
        u_high_0 = vu_0[:, K_LOW:]

        def lf_xi_body(carry, _):
            ye, ue, yh, uh, g_c, _, _, _ = carry
            ge = g_c[:, idx_low_j] @ q_low
            gh = g_c[:, idx_high_j]
            ue_h = ue - kick_l * ge
            uh_h = uh - kick_h * gh

            ye_n = cos_l * ye + sin_l * ue_h
            ue_r = -sin_l * ye + cos_l * ue_h
            yh_n = cos_h * yh + sin_h * uh_h
            uh_r = -sin_h * yh + cos_h * uh_h

            xl_n = c_low_f + ye_n @ q_low.T
            xh_n = c_high_f + yh_n
            x_n = jnp.concatenate([xl_n, xh_n], axis=1)[:, inv_perm_j]
            u_n, g_n, ma_n, cd_n = m3_data_pot_and_grad_xi_batch(
                model, x_n, zphi_m_c, lik_scale=lik_scale
            )
            ge_n = g_n[:, idx_low_j] @ q_low
            gh_n = g_n[:, idx_high_j]
            ue_n = ue_r - kick_l * ge_n
            uh_n = uh_r - kick_h * gh_n
            return (ye_n, ue_n, yh_n, uh_n, g_n, u_n, ma_n, cd_n), None

        (ye_p, ue_p, yh_p, uh_p, g_m_p, u_m_p, ma_m_p, cd_m_p), _ = jax.lax.scan(
            lf_xi_body,
            (y_eig_0, u_eig_0, y_high_0, u_high_0, g_m_c, u_m_c, ma_m_c, cd_m_c),
            None,
            length=l_eval,
        )
        xi_m_p = jnp.concatenate([c_low_f + ye_p @ q_low.T, c_high_f + yh_p], axis=1)[:, inv_perm_j]

        h_c = (
            b_flat * u_m_c
            + 0.5 * (jnp.sum(y_eig_0 * y_eig_0, axis=1) + jnp.sum(y_high_0 * y_high_0, axis=1))
            + 0.5 * (jnp.sum(u_eig_0 * u_eig_0, axis=1) + jnp.sum(u_high_0 * u_high_0, axis=1))
        )
        h_p = (
            b_flat * u_m_p
            + 0.5 * (jnp.sum(ye_p * ye_p, axis=1) + jnp.sum(yh_p * yh_p, axis=1))
            + 0.5 * (jnp.sum(ue_p * ue_p, axis=1) + jnp.sum(uh_p * uh_p, axis=1))
        )
        log_a = h_c - h_p
        acc_xi = jnp.where(jnp.isnan(log_a), 0.0, jnp.minimum(1.0, jnp.exp(jnp.minimum(log_a, 0.0))))
        acc_mask = jax.random.uniform(k_mh, (n_mcmc,), dtype=jnp.float64) < acc_xi

        xi_m_mid = jnp.where(acc_mask[:, None], xi_m_p, xi_m_c)
        ma_m_mid = jnp.where(acc_mask[:, None], ma_m_p, ma_m_c)
        cd_m_mid = jnp.where(acc_mask[:, None], cd_m_p, cd_m_c)
        hmc_acc_xi_m = jnp.mean(acc_xi.reshape(n_ladders, m_rep), axis=0)

        # 3. Move B: Update z_phi | xi via n_phi_steps of 4D HMC using cached (ma_m_mid, cd_m_mid)
        eps_phi_flat = jnp.broadcast_to(eps_phi[None, :], (n_ladders, m_rep)).reshape(n_mcmc, 1)
        v_p0, gp_0 = _phi_pot_and_grad(zphi_m_c, ma_m_mid, cd_m_mid, b_flat)

        def phi_step_body(carry, p_idx):
            zp_c, vp_c, gzp_c, acc_sum = carry
            pk = jax.random.fold_in(k_phi, p_idx)
            kp_v, kp_u = jax.random.split(pk)
            p_mom0 = jax.random.normal(kp_v, (n_mcmc, 4), dtype=jnp.float64)

            def lf_phi_body(lc, _):
                q_k, p_k, g_k, _ = lc
                p_h = p_k - 0.5 * eps_phi_flat * g_k
                q_n = q_k + eps_phi_flat * p_h
                v_n, g_n = _phi_pot_and_grad(q_n, ma_m_mid, cd_m_mid, b_flat)
                p_n = p_h - 0.5 * eps_phi_flat * g_n
                return (q_n, p_n, g_n, v_n), None

            (zp_p, p_mom_p, gzp_p, vp_p), _ = jax.lax.scan(
                lf_phi_body, (zp_c, p_mom0, gzp_c, vp_c), None, length=l_phi
            )
            hp_c = vp_c + 0.5 * jnp.sum(p_mom0 * p_mom0, axis=1)
            hp_p = vp_p + 0.5 * jnp.sum(p_mom_p * p_mom_p, axis=1)
            log_ap = hp_c - hp_p
            acc_p = jnp.where(
                jnp.isnan(log_ap), 0.0, jnp.minimum(1.0, jnp.exp(jnp.minimum(log_ap, 0.0)))
            )
            acc_m = jax.random.uniform(kp_u, (n_mcmc,), dtype=jnp.float64) < acc_p
            zp_n = jnp.where(acc_m[:, None], zp_p, zp_c)
            vp_n = jnp.where(acc_m, vp_p, vp_c)
            gzp_n = jnp.where(acc_m[:, None], gzp_p, gzp_c)
            return (zp_n, vp_n, gzp_n, acc_sum + jnp.mean(acc_p.reshape(n_ladders, m_rep), axis=0)), None

        (zphi_m_next_f, _, _, acc_phi_sum), _ = jax.lax.scan(
            phi_step_body,
            (zphi_m_c, v_p0, gp_0, jnp.zeros((m_rep,), dtype=jnp.float64)),
            jnp.arange(n_phi_steps, dtype=jnp.int32),
        )
        hmc_acc_phi_m = acc_phi_sum / float(n_phi_steps)

        # Refresh (u, g_xi, ma, cd) once at updated (xi_m_mid, zphi_m_next_f) for exact consistency
        u_m_next_f, g_m_next_f, ma_m_next_f, cd_m_next_f = m3_data_pot_and_grad_xi_batch(
            model, xi_m_mid, zphi_m_next_f, lik_scale=lik_scale
        )

        xi_full = jnp.concatenate([xi_0[:, None, :], xi_m_mid.reshape(n_ladders, m_rep, k_dim)], axis=1)
        zphi_full = jnp.concatenate(
            [zphi_0[:, None, :], zphi_m_next_f.reshape(n_ladders, m_rep, 4)], axis=1
        )
        u_full = jnp.concatenate([u_0[:, None], u_m_next_f.reshape(n_ladders, m_rep)], axis=1)
        g_full = jnp.concatenate([g_0[:, None, :], g_m_next_f.reshape(n_ladders, m_rep, k_dim)], axis=1)
        ma_full = jnp.concatenate(
            [ma_0[:, None, :], ma_m_next_f.reshape(n_ladders, m_rep, model.n_amp_train)], axis=1
        )
        cd_full = jnp.concatenate(
            [cd_0[:, None, :], cd_m_next_f.reshape(n_ladders, m_rep, model.n_cp_train)], axis=1
        )
        dir_full = jnp.concatenate([dir_0[:, None], dir_tag[:, 1:]], axis=1)

        # 4. Exact DEO swaps of joint (xi, z_phi) states (p(z_phi) cancels between rungs!)
        ref_norm2_half = 0.5 * jnp.sum(xi_ref * xi_ref)
        dpsi = -jnp.einsum("lmk,k->lm", xi_full, xi_ref) + ref_norm2_half - u_full

        db_vec = betas[1:] - betas[:-1]
        log_sw = db_vec[None, :] * (dpsi[:, :-1] - dpsi[:, 1:])
        sw_prob = jnp.where(
            jnp.isnan(log_sw), 0.0, jnp.minimum(1.0, jnp.exp(jnp.minimum(log_sw, 0.0)))
        )

        parity = round_idx % 2
        active = (jnp.arange(m_rep) % 2) == parity
        do_sw = active[None, :] & (
            jax.random.uniform(k_sw, (n_ladders, m_rep), dtype=jnp.float64) < sw_prob
        )

        base_idx = jnp.broadcast_to(jnp.arange(m_rep + 1)[None, :], (n_ladders, m_rep + 1))
        sh_r = jnp.concatenate([do_sw, jnp.zeros((n_ladders, 1), dtype=jnp.bool_)], axis=1)
        sh_l = jnp.concatenate([jnp.zeros((n_ladders, 1), dtype=jnp.bool_), do_sw], axis=1)
        perm = base_idx + sh_r.astype(jnp.int32) - sh_l.astype(jnp.int32)

        g2 = perm[:, :, None]
        xi_sw = jnp.take_along_axis(xi_full, g2, axis=1)
        zphi_sw = jnp.take_along_axis(zphi_full, g2, axis=1)
        u_sw = jnp.take_along_axis(u_full, perm, axis=1)
        g_sw = jnp.take_along_axis(g_full, g2, axis=1)
        ma_sw = jnp.take_along_axis(ma_full, g2, axis=1)
        cd_sw = jnp.take_along_axis(cd_full, g2, axis=1)
        dir_sw = jnp.take_along_axis(dir_full, perm, axis=1)

        reached_top = dir_sw[:, -1] == 1
        dir_sw = dir_sw.at[:, -1].set(jnp.where(reached_top, -1, dir_sw[:, -1]))
        rt_inc = (dir_sw[:, 0] == -1).astype(jnp.int32)
        dir_sw = dir_sw.at[:, 0].set(1)

        return (
            xi_sw,
            zphi_sw,
            u_sw,
            g_sw,
            ma_sw,
            cd_sw,
            dir_sw,
            dpsi,
            jnp.mean(sw_prob, axis=0),
            hmc_acc_xi_m,
            hmc_acc_phi_m,
            rt_inc,
        )

    def run_warmup_epoch(
        start_round: jnp.ndarray,
        n_rounds: int,
        base_key: jax.Array,
        xi_all: jnp.ndarray,
        zphi_all: jnp.ndarray,
        u_all: jnp.ndarray,
        g_all: jnp.ndarray,
        ma_all: jnp.ndarray,
        cd_all: jnp.ndarray,
        dir_tag: jnp.ndarray,
        betas: jnp.ndarray,
        da_xi,
        da_phi,
        xi_ref: jnp.ndarray,
        q_low: jnp.ndarray,
        lam_low: jnp.ndarray,
        var_high: jnp.ndarray,
    ):
        def body(carry, off):
            x_c, zp_c, u_c, g_c, ma_c, cd_c, d_c, dxi_c, dphi_c = carry
            ex_v = jnp.clip(jnp.exp(dxi_c.log_step), 1e-4, eps_cap)
            ep_v = jnp.clip(jnp.exp(dphi_c.log_step), 1e-3, eps_phi_cap)
            x_n, zp_n, u_n, g_n, ma_n, cd_n, d_n, dpsi_n, sw_m, acc_x, acc_p, _ = _one_m3_nrpt_round(
                start_round + off,
                base_key,
                x_c,
                zp_c,
                u_c,
                g_c,
                ma_c,
                cd_c,
                d_c,
                betas,
                ex_v,
                ep_v,
                xi_ref,
                q_low,
                lam_low,
                var_high,
            )
            dxi_n = jax.vmap(
                lambda s, a: update_dual_averaging(s, a, target_accept=0.72, active=True)
            )(dxi_c, acc_x)
            dphi_n = jax.vmap(
                lambda s, a: update_dual_averaging(s, a, target_accept=0.72, active=True)
            )(dphi_c, acc_p)
            return (x_n, zp_n, u_n, g_n, ma_n, cd_n, d_n, dxi_n, dphi_n), (sw_m, dpsi_n, g_n[:, -1, :])

        (x_o, zp_o, u_o, g_o, ma_o, cd_o, d_o, dxi_o, dphi_o), (sw_h, dpsi_h, g_top_h) = jax.lax.scan(
            body,
            (xi_all, zphi_all, u_all, g_all, ma_all, cd_all, dir_tag, da_xi, da_phi),
            jnp.arange(n_rounds, dtype=jnp.int32),
        )
        return (
            x_o,
            zp_o,
            u_o,
            g_o,
            ma_o,
            cd_o,
            d_o,
            dxi_o,
            dphi_o,
            jnp.mean(sw_h, axis=0),
            dpsi_h[-1],
            g_top_h,
        )

    def run_retained_block(
        start_round: jnp.ndarray,
        n_rounds: int,
        base_key: jax.Array,
        xi_all: jnp.ndarray,
        zphi_all: jnp.ndarray,
        u_all: jnp.ndarray,
        g_all: jnp.ndarray,
        ma_all: jnp.ndarray,
        cd_all: jnp.ndarray,
        dir_tag: jnp.ndarray,
        betas: jnp.ndarray,
        eps_xi_frozen: jnp.ndarray,
        eps_phi_frozen: jnp.ndarray,
        xi_ref: jnp.ndarray,
        q_low: jnp.ndarray,
        lam_low: jnp.ndarray,
        var_high: jnp.ndarray,
    ):
        def body(carry, off):
            x_c, zp_c, u_c, g_c, ma_c, cd_c, d_c, rt_acc, sw_acc, ax_acc, ap_acc = carry
            r_idx = start_round + off
            jit_k = jax.random.fold_in(jax.random.fold_in(base_key, 999_999), r_idx)
            kj1, kj2 = jax.random.split(jit_k)
            ex_j = jnp.minimum(
                eps_xi_frozen
                * jax.random.uniform(kj1, (m_rep,), dtype=jnp.float64, minval=0.85, maxval=1.15),
                eps_cap,
            )
            ep_j = jnp.minimum(
                eps_phi_frozen
                * jax.random.uniform(kj2, (m_rep,), dtype=jnp.float64, minval=0.85, maxval=1.15),
                eps_phi_cap,
            )
            x_n, zp_n, u_n, g_n, ma_n, cd_n, d_n, dpsi_pre, sw_m, acc_x, acc_p, rt_inc = (
                _one_m3_nrpt_round(
                    r_idx,
                    base_key,
                    x_c,
                    zp_c,
                    u_c,
                    g_c,
                    ma_c,
                    cd_c,
                    d_c,
                    betas,
                    ex_j,
                    ep_j,
                    xi_ref,
                    q_low,
                    lam_low,
                    var_high,
                )
            )
            xi_top = x_n[:, -1, :]
            zphi_top = zp_n[:, -1, :]
            psi_top = -u_n[:, -1]
            return (
                x_n,
                zp_n,
                u_n,
                g_n,
                ma_n,
                cd_n,
                d_n,
                rt_acc + rt_inc,
                sw_acc + sw_m,
                ax_acc + acc_x,
                ap_acc + acc_p,
            ), (psi_top, zphi_top, xi_top, dpsi_pre)

        init_c = (
            xi_all,
            zphi_all,
            u_all,
            g_all,
            ma_all,
            cd_all,
            dir_tag,
            jnp.zeros((n_ladders,), dtype=jnp.int32),
            jnp.zeros((m_rep,), dtype=jnp.float64),
            jnp.zeros((m_rep,), dtype=jnp.float64),
            jnp.zeros((m_rep,), dtype=jnp.float64),
        )
        (x_o, zp_o, u_o, g_o, ma_o, cd_o, d_o, rt_tot, sw_tot, ax_tot, ap_tot), outs = jax.lax.scan(
            body, init_c, jnp.arange(n_rounds, dtype=jnp.int32)
        )
        return (
            x_o,
            zp_o,
            u_o,
            g_o,
            ma_o,
            cd_o,
            d_o,
            rt_tot,
            sw_tot / float(n_rounds),
            ax_tot / float(n_rounds),
            ap_tot / float(n_rounds),
            outs,
        )

    warm_jit = jax.jit(run_warmup_epoch, static_argnums=(1,))
    ret_jit = jax.jit(run_retained_block, static_argnums=(1,))
    _M3_NRPT_JIT_CACHE[cache_key] = (init_state_fn, warm_jit, ret_jit)
    return init_state_fn, warm_jit, ret_jit


def sample_m3_bayes_varfitted_nrpt(
    model: SgrAResolveModel,
    bundle: WarmStartBundle | None = None,
    xi_map: np.ndarray | None = None,
    bank_theta: np.ndarray | None = None,
    n_ladders: int = 8,
    m_rep: int = 16,
    n_warmup: int = 800,
    n_retained: int = 2000,
    l_eval: int = 4,
    n_phi_steps: int = 4,
    l_phi: int = 4,
    n_thin_draws: int = 2000,
    lik_scale: float = 1.0,
    eval_seed: int = 7001,
) -> Dict[str, Any]:
    """Sample M3 (Bayes-VarFitted) jointly over (theta, phi) using blocked NRPT-pHMC.

    Returns S = n_thin_draws thinned beta=1 draws of theta and phi = (a4, b, u0, c),
    plus multi-chain Rhat, bulk ESS, posterior mean +/- s.d. for (a4, b, u0, c), and log_z_bar.
    """
    t0 = time.perf_counter()
    use_xi_map = xi_map if xi_map is not None else bundle.xi_map  # type: ignore[union-attr]
    use_bank = bank_theta if bank_theta is not None else bundle.theta_pool  # type: ignore[union-attr]

    init_jit, warm_jit, ret_jit = _get_compiled_m3_nrpt_kernels(
        model,
        n_ladders=n_ladders,
        m_rep=m_rep,
        l_eval=l_eval,
        n_phi_steps=n_phi_steps,
        l_phi=l_phi,
        lik_scale=lik_scale,
    )

    xi_sym_np = build_symmetric_ring_ref(model, use_xi_map, damping=0.85)
    xi_ref_j = jnp.asarray(xi_sym_np, dtype=jnp.float64)

    rng = np.random.default_rng(int(eval_seed))
    bank_np = np.asarray(use_bank, dtype=np.float64)
    n_bank = bank_np.shape[0]
    zphi_fixed = pack_phi_to_z(**M3_FIXED_PHI)

    # Fit initial M_block metric at fixed mid-range phi
    sub_b = bank_np[rng.integers(0, n_bank, size=64)]
    ens0 = np.concatenate([sub_b, sub_b + 0.08 * rng.standard_normal(sub_b.shape)], axis=0)
    zphi_ens0 = np.broadcast_to(zphi_fixed[None, :], (ens0.shape[0], 4))
    _, g_ens0, _, _ = m3_data_pot_and_grad_xi_batch(
        model,
        jnp.asarray(ens0, dtype=jnp.float64),
        jnp.asarray(zphi_ens0, dtype=jnp.float64),
        lik_scale=lik_scale,
    )
    q_low_np, lam_low_np, var_high_np = fit_block_eigenspace_metric(np.asarray(g_ens0))

    betas_np = np.empty(m_rep + 1, dtype=np.float64)
    betas_np[0] = 0.0
    betas_np[1:] = np.geomspace(2e-4, 1.0, m_rep)
    betas_np[-1] = 1.0

    # Initialize half ladders from reference, half interpolated to bank
    c_half = n_ladders // 2
    coh1 = xi_sym_np[None, None, :] + rng.standard_normal((c_half, m_rep + 1, model.k))
    coh2 = np.empty((n_ladders - c_half, m_rep + 1, model.k), dtype=np.float64)
    for c_i in range(n_ladders - c_half):
        for m_i in range(m_rep + 1):
            b_v = betas_np[m_i]
            b_draw = bank_np[rng.integers(0, n_bank)]
            sd_iso = math.sqrt(max(1.0 - b_v * b_v, 0.0))
            coh2[c_i, m_i] = (1.0 - b_v) * xi_sym_np + sd_iso * rng.standard_normal(model.k) + b_v * b_draw

    xi_all = jnp.asarray(np.concatenate([coh1, coh2], axis=0), dtype=jnp.float64)
    zphi_all = sample_prior_z_phi(jax.random.PRNGKey(6_000_000 + int(eval_seed)), (n_ladders, m_rep + 1))
    u_all, g_all, ma_all, cd_all = init_jit(xi_all, zphi_all)
    dir_tag = jnp.zeros((n_ladders, m_rep + 1), dtype=jnp.int32).at[:, 0].set(1)

    eps_cap = 1.50 / float(l_eval)
    eps_phi_cap = 0.80
    da_xi = jax.vmap(init_dual_averaging)(jnp.full((m_rep,), 0.25, dtype=jnp.float64))
    da_phi = jax.vmap(init_dual_averaging)(jnp.full((m_rep,), 0.15, dtype=jnp.float64))
    base_key = jax.random.PRNGKey(7_500_000 + int(eval_seed))

    n_epochs = max(1, n_warmup // 100)
    freeze_beta_ep = max(2, n_epochs - 2)
    refresh_metric_ep = max(2, freeze_beta_ep // 2)
    g_hist_collect = [np.asarray(g_ens0)]

    cur_round = 0
    for ep in range(n_epochs):
        ep_len = min(100, n_warmup - cur_round)
        if ep_len <= 0:
            break
        if ep == refresh_metric_ep and len(g_hist_collect) > 1:
            g_cat = np.concatenate(g_hist_collect, axis=0)
            q_low_np, lam_low_np, var_high_np = fit_block_eigenspace_metric(g_cat)
            da_xi = jax.vmap(init_dual_averaging)(
                jnp.clip(jnp.exp(da_xi.log_step), 0.08, eps_cap)
            )
        elif ep == freeze_beta_ep:
            da_xi = jax.vmap(init_dual_averaging)(
                jnp.clip(jnp.exp(da_xi.log_step), 0.05, eps_cap)
            )
            da_phi = jax.vmap(init_dual_averaging)(
                jnp.clip(jnp.exp(da_phi.log_step), 0.02, eps_phi_cap)
            )

        (
            xi_all,
            zphi_all,
            u_all,
            g_all,
            ma_all,
            cd_all,
            dir_tag,
            da_xi,
            da_phi,
            sw_mean,
            dpsi_last,
            g_top_h,
        ) = warm_jit(
            jnp.int32(cur_round),
            ep_len,
            base_key,
            xi_all,
            zphi_all,
            u_all,
            g_all,
            ma_all,
            cd_all,
            dir_tag,
            jnp.asarray(betas_np, dtype=jnp.float64),
            da_xi,
            da_phi,
            xi_ref_j,
            jnp.asarray(q_low_np, dtype=jnp.float64),
            jnp.asarray(lam_low_np, dtype=jnp.float64),
            jnp.asarray(var_high_np, dtype=jnp.float64),
        )
        if 1 <= ep < refresh_metric_ep:
            g_hist_collect.append(np.asarray(g_top_h[9::10]).reshape(-1, model.k))
        if ep < freeze_beta_ep and lik_scale > 0.0:
            betas_np = _adapt_nrpt_betas_nonsat(
                betas_np, np.asarray(sw_mean), np.asarray(dpsi_last)
            )
        cur_round += ep_len

    betas_frozen_j = jnp.asarray(betas_np, dtype=jnp.float64)
    eps_xi_frozen_j = jnp.clip(jnp.exp(da_xi.log_step_bar), 1e-4, eps_cap)
    eps_phi_frozen_j = jnp.clip(jnp.exp(da_phi.log_step_bar), 1e-3, eps_phi_cap)
    q_low_j = jnp.asarray(q_low_np, dtype=jnp.float64)
    lam_low_j = jnp.asarray(lam_low_np, dtype=jnp.float64)
    var_high_j = jnp.asarray(var_high_np, dtype=jnp.float64)

    # Collect retained draws in blocks of 100, thinning xi_top on the fly to keep RAM small
    ret_blk = min(100, n_retained)
    n_ret_blks = n_retained // ret_blk
    total_raw_draws = n_ret_blks * ret_blk * n_ladders
    thin_stride_rounds = max(1, (n_ret_blks * ret_blk * n_ladders) // max(n_thin_draws, 1))
    # Prefer thinning along rounds cleanly
    round_stride = max(1, (n_ret_blks * ret_blk) // max(n_thin_draws // n_ladders, 1))

    psi_list, zphi_list, dpsi_list = [], [], []
    xi_thin_list, zphi_thin_list = [], []
    rt_total = np.zeros(n_ladders, dtype=np.int64)
    sw_sum = np.zeros(m_rep, dtype=np.float64)
    ax_sum = np.zeros(m_rep, dtype=np.float64)
    ap_sum = np.zeros(m_rep, dtype=np.float64)

    global_r = 0
    for _ in range(n_ret_blks):
        (
            xi_all,
            zphi_all,
            u_all,
            g_all,
            ma_all,
            cd_all,
            dir_tag,
            rt_b,
            sw_b,
            ax_b,
            ap_b,
            outs_b,
        ) = ret_jit(
            jnp.int32(cur_round),
            ret_blk,
            base_key,
            xi_all,
            zphi_all,
            u_all,
            g_all,
            ma_all,
            cd_all,
            dir_tag,
            betas_frozen_j,
            eps_xi_frozen_j,
            eps_phi_frozen_j,
            xi_ref_j,
            q_low_j,
            lam_low_j,
            var_high_j,
        )
        psi_b, zphi_b, xi_b, dpsi_b = outs_b
        psi_np = np.asarray(psi_b)
        zphi_np = np.asarray(zphi_b)
        xi_np = np.asarray(xi_b)
        psi_list.append(psi_np)
        zphi_list.append(zphi_np)
        dpsi_list.append(np.asarray(dpsi_b))

        keep_local = [r for r in range(ret_blk) if (global_r + r) % round_stride == 0]
        if keep_local:
            xi_thin_list.append(xi_np[keep_local].reshape(-1, model.k))
            zphi_thin_list.append(zphi_np[keep_local].reshape(-1, 4))

        rt_total += np.asarray(rt_b, dtype=np.int64)
        sw_sum += np.asarray(sw_b, dtype=np.float64)
        ax_sum += np.asarray(ax_b, dtype=np.float64)
        ap_sum += np.asarray(ap_b, dtype=np.float64)
        cur_round += ret_blk
        global_r += ret_blk

    elapsed = time.perf_counter() - t0

    psi_draws = np.concatenate(psi_list, axis=0)      # (R, C)
    zphi_draws = np.concatenate(zphi_list, axis=0)    # (R, C, 4)
    dpsi_draws = np.concatenate(dpsi_list, axis=0)    # (R, C, M+1)

    xi_pool = np.concatenate(xi_thin_list, axis=0)
    zphi_pool = np.concatenate(zphi_thin_list, axis=0)
    if xi_pool.shape[0] > n_thin_draws:
        sel = np.linspace(0, xi_pool.shape[0] - 1, n_thin_draws, dtype=np.int64)
        xi_pool = xi_pool[sel]
        zphi_pool = zphi_pool[sel]

    # Convert full chain zphi_draws -> physical (a4, b, u0, c) for exact Rhat and bulk ESS!
    a4_c, b_c, u0_c, c_c = unpack_phi_from_z(jnp.asarray(zphi_draws, dtype=jnp.float64))
    phi_chains = {
        "a4": np.asarray(a4_c, dtype=np.float64).T,  # (C, R)
        "b": np.asarray(b_c, dtype=np.float64).T,
        "u0": np.asarray(u0_c, dtype=np.float64).T,
        "c": np.asarray(c_c, dtype=np.float64).T,
    }
    phi_summary: Dict[str, Dict[str, float]] = {}
    for pname, ch in phi_chains.items():
        rh, ess = compute_rank_split_rhat_and_bulk_ess(ch)
        flat = ch.reshape(-1)
        phi_summary[pname] = {
            "mean": float(np.mean(flat)),
            "sd": float(np.std(flat, ddof=1)),
            "q05": float(np.quantile(flat, 0.05)),
            "median": float(np.median(flat)),
            "q95": float(np.quantile(flat, 0.95)),
            "rhat": float(rh),
            "ess": float(ess),
        }

    # Physical phi draws paired with thinned xi_pool
    a4_p, b_p, u0_p, c_p = unpack_phi_from_z(jnp.asarray(zphi_pool, dtype=jnp.float64))
    phi_draws_phys = np.stack(
        [
            np.asarray(a4_p, dtype=np.float64),
            np.asarray(b_p, dtype=np.float64),
            np.asarray(u0_p, dtype=np.float64),
            np.asarray(c_p, dtype=np.float64),
        ],
        axis=-1,
    )  # (S, 4)

    rhat_psi, ess_psi = compute_rank_split_rhat_and_bulk_ess(psi_draws.T)
    swap_rates = sw_sum / float(n_ret_blks)
    log_z_bar, log_z_ss = estimate_log_z_bar_and_ss(dpsi_draws, betas_np)

    return {
        "theta_draws": xi_pool,
        "zphi_draws": zphi_pool,
        "phi_draws": phi_draws_phys,
        "phi_summary": phi_summary,
        "rhat_psi": float(rhat_psi),
        "ess_psi": float(ess_psi),
        "min_swap_accept": float(np.min(swap_rates)),
        "mean_hmc_accept_xi": float(np.mean(ax_sum / float(n_ret_blks))),
        "mean_hmc_accept_phi": float(np.mean(ap_sum / float(n_ret_blks))),
        "round_trips_total": int(np.sum(rt_total)),
        "log_z_bar": float(log_z_bar),
        "log_z_ss": float(log_z_ss),
        "betas": betas_np,
        "n_chains": int(n_ladders),
        "m_rep": int(m_rep),
        "n_warmup": int(n_warmup),
        "n_retained": int(n_retained),
        "n_thin_draws": int(xi_pool.shape[0]),
        "elapsed_sec": float(elapsed),
    }
