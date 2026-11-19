"""Persistent-Particle EFP kernels (pHMC, pMALA, pCN, SGHMC) and baselines with frozen M_block (§3 Fix B).

All gradient-based methods (`efp_phmc`, `restarted_efp_phmc`, `efp_pmala_r2`, `efp_pmala_r1`,
`efp_sghmc`, `efp_ula`, `mfld`) share the exact same frozen 473 x 473 low-frequency block-eigenspace
+ 1,831 high-frequency diagonal preconditioner M_block computed once before t = 0, so P_z = (K_z^{r_in})^{otimes N}
is an exact time-homogeneous independent product kernel and no baseline is disadvantaged on preconditioning.

Gradient-free `efp_pcn` uses 90% local pCN (frozen beta_pCN) + 10% global independence proposals
from Pi_ref = N(xi_sym, I_k) with exact Metropolis-Hastings acceptance.

`EFPState` also accumulates the exact online late coordinate average
  bar_z_{50k:100k} = (1 / 50,000) sum_{s = 50,001}^{100,000} z_s
in log-space (`log_z_acc`, `z_acc_count`) inside `jax.lax.scan` for both EFP and MFLD.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any, Dict, NamedTuple, Tuple

import pro_efp.config  # noqa: F401
import jax
import jax.numpy as jnp
import numpy as np

from pro_efp.core import bank_log_mu_hat, recursion_update_log_z
from pro_efp.sgra.evaluator import IDX_HIGH, IDX_LOW, INV_PERM, K_LOW
from pro_efp.sgra.model import SgrAResolveModel

if TYPE_CHECKING:
    from pro_efp.sgra.warmstart import WarmStartBundle


GAIN_A_DEFAULT = 2.0
GAIN_B_DEFAULT = 500.0
SUBBLOCK_STEPS = 500
TAIL_AVG_START_EXCLUSIVE = 50_000
TAIL_AVG_END_INCLUSIVE = 100_000

# Exact per-particle per-outer-step (forward_only_evals, value_and_grad_evals) (§7.4)
KERNEL_COST_PER_PARTICLE_STEP: Dict[str, Tuple[int, int]] = {
    "efp_pcn": (4, 0),
    "efp_phmc": (0, 3),
    "restarted_efp_phmc": (0, 3),
    "efp_sghmc": (0, 3),
    "efp_pmala_r2": (0, 3),
    "efp_pmala_r1": (0, 2),
    "efp_ula": (1, 2),
    "mfld": (1, 2),
    "efp_hybrid_r4": (1, 9),  # expected cost: 0.75 * 4 * 3 vg + 0.25 * 4 * 1 fwd
}

_CHUNK_JIT_CACHE: Dict[Tuple[Any, ...], Any] = {}


class BlockPrecond(NamedTuple):
    """Frozen 473x473 low-frequency eigenspace + 1,831 high-frequency diagonal preconditioner."""

    q_low: jnp.ndarray       # (473, 473) orthogonal basis on IDX_LOW
    omega_low: jnp.ndarray   # (473,) = (1 + lam_low)^{-1/2}
    omega_high: jnp.ndarray  # (1831,) = (1 + var_high)^{-1/2}
    xi_sym: jnp.ndarray      # (2304,) centered SO(2)-symmetric reference mean for Pi_ref


def make_block_precond(bundle: WarmStartBundle) -> BlockPrecond:
    """Construct JAX-resident frozen BlockPrecond from a WarmStartBundle."""
    return BlockPrecond(
        q_low=jnp.asarray(bundle.q_low, dtype=jnp.float64),
        omega_low=jnp.asarray(bundle.omega_low, dtype=jnp.float64),
        omega_high=jnp.asarray(bundle.omega_high, dtype=jnp.float64),
        xi_sym=jnp.asarray(bundle.xi_sym, dtype=jnp.float64),
    )


class EFPState(NamedTuple):
    """Persistent state carried across outer EFP chunks."""

    theta: jnp.ndarray        # (N, 2304) persistent particle bank
    vel_u: jnp.ndarray        # (N, 2304) persistent whitened momentum in y-coordinates (used by SGHMC)
    ell: jnp.ndarray          # (N, n_train) cached training log-likelihoods at theta
    s: jnp.ndarray            # (n_train,) log-coordinates s_t = log z_t (or log z_hat_t for MFLD)
    step_t: jnp.ndarray       # int64 scalar outer step counter t
    log_z_acc: jnp.ndarray    # (n_train,) online logsumexp of z_s over 50,000 < s <= 100,000
    z_acc_count: jnp.ndarray  # int64 count of accumulated tail iterates


def init_efp_state(
    theta_0: jnp.ndarray,
    ell_0: jnp.ndarray,
    s_0: jnp.ndarray,
    seed: int,
) -> EFPState:
    k_vel = jax.random.PRNGKey(700_000 + int(seed))
    vel_0 = jax.random.normal(k_vel, shape=theta_0.shape, dtype=jnp.float64)
    s0_j = jnp.asarray(s_0, dtype=jnp.float64)
    return EFPState(
        theta=jnp.asarray(theta_0, dtype=jnp.float64),
        vel_u=vel_0,
        ell=jnp.asarray(ell_0, dtype=jnp.float64),
        s=s0_j,
        step_t=jnp.int64(0),
        log_z_acc=jnp.zeros_like(s0_j),
        z_acc_count=jnp.int64(0),
    )


def extract_s_bar_tail(state: EFPState) -> np.ndarray:
    """Return log(bar_z_{50k:100k}) = log_z_acc - log(z_acc_count) from completed EFPState."""
    cnt = int(state.z_acc_count)
    if cnt <= 0:
        raise ValueError("Cannot extract tail average s_bar: z_acc_count == 0.")
    return np.asarray(state.log_z_acc, dtype=np.float64) - math.log(float(cnt))


# ---------------------------------------------------------------------------
# Orthogonal M_block Coordinate Transformations (Isometry on N(0, I_2304))
# ---------------------------------------------------------------------------


def _to_eig_coords(xi: jnp.ndarray, q_low: jnp.ndarray) -> jnp.ndarray:
    """Map xi in R^{N x 2304} -> y = [xi_low @ q_low, xi_high] in R^{N x 2304}."""
    idx_low_j = jnp.asarray(IDX_LOW)
    idx_high_j = jnp.asarray(IDX_HIGH)
    return jnp.concatenate([xi[:, idx_low_j] @ q_low, xi[:, idx_high_j]], axis=1)


def _from_eig_coords(y: jnp.ndarray, q_low: jnp.ndarray) -> jnp.ndarray:
    """Map y = [y_eig, y_high] in R^{N x 2304} -> xi in R^{N x 2304} (exact inverse/transpose)."""
    inv_perm_j = jnp.asarray(INV_PERM)
    xl = y[:, :K_LOW] @ q_low.T
    xh = y[:, K_LOW:]
    return jnp.concatenate([xl, xh], axis=1)[:, inv_perm_j]


def _omega_eig(precond: BlockPrecond) -> jnp.ndarray:
    """Concatenate [omega_low, omega_high] in R^{2304}."""
    return jnp.concatenate([precond.omega_low, precond.omega_high], axis=0)


# ---------------------------------------------------------------------------
# Individual Outer-Step Kernel Transitions
# ---------------------------------------------------------------------------


def _block_split_hmc_inner_transitions(
    key: jax.Array,
    theta: jnp.ndarray,
    s: jnp.ndarray,
    precond: BlockPrecond,
    eps: jnp.ndarray,
    r_in: int,
    l_lf: int,
    model: SgrAResolveModel,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Run r_in transitions of frozen M_block Split-Prior HMC (L_lf=2) or pMALA (L_lf=1) at fixed s."""
    q_low = precond.q_low
    omega_y = _omega_eig(precond)
    ang = (omega_y * eps)[None, :]
    cos_a = jnp.cos(ang)
    sin_a = jnp.sin(ang)
    kick = (0.5 * eps * omega_y)[None, :]

    u_init, g_init, ell_init = model.U_s_and_grad_batch(theta, s)

    def r_body(carry, r_idx):
        th_c, u_c, g_c, ell_c, acc_sum = carry
        rk = jax.random.fold_in(key, r_idx)
        k_v, k_u = jax.random.split(rk)
        vu0 = jax.random.normal(k_v, shape=th_c.shape, dtype=jnp.float64)
        y0 = _to_eig_coords(th_c, q_low)

        def lf_body(lf_carry, _):
            y_k, vu_k, g_k, _, _ = lf_carry
            gy_k = _to_eig_coords(g_k, q_low)
            vu_h = vu_k - kick * gy_k
            y_n = cos_a * y_k + sin_a * vu_h
            vu_r = -sin_a * y_k + cos_a * vu_h
            x_n = _from_eig_coords(y_n, q_low)
            u_n, g_n, ell_n = model.U_s_and_grad_batch(x_n, s)
            gy_n = _to_eig_coords(g_n, q_low)
            vu_n = vu_r - kick * gy_n
            return (y_n, vu_n, g_n, u_n, ell_n), None

        (y_p, vu_p, g_p, u_p, ell_p), _ = jax.lax.scan(
            lf_body, (y0, vu0, g_c, u_c, ell_c), None, length=l_lf
        )
        th_p = _from_eig_coords(y_p, q_low)

        h_c = u_c + 0.5 * jnp.sum(y0 * y0, axis=1) + 0.5 * jnp.sum(vu0 * vu0, axis=1)
        h_p = u_p + 0.5 * jnp.sum(y_p * y_p, axis=1) + 0.5 * jnp.sum(vu_p * vu_p, axis=1)
        log_a = h_c - h_p
        acc_p = jnp.where(
            jnp.isnan(log_a), 0.0, jnp.minimum(1.0, jnp.exp(jnp.minimum(log_a, 0.0)))
        )
        acc_mask = jax.random.uniform(k_u, shape=(th_c.shape[0],), dtype=jnp.float64) < acc_p

        th_n = jnp.where(acc_mask[:, None], th_p, th_c)
        u_n = jnp.where(acc_mask, u_p, u_c)
        g_n = jnp.where(acc_mask[:, None], g_p, g_c)
        ell_n = jnp.where(acc_mask[:, None], ell_p, ell_c)
        return (th_n, u_n, g_n, ell_n, acc_sum + jnp.mean(acc_p)), None

    (th_out, _, _, ell_out, acc_tot), _ = jax.lax.scan(
        r_body, (theta, u_init, g_init, ell_init, jnp.float64(0.0)), jnp.arange(r_in)
    )
    return th_out, ell_out, acc_tot / float(r_in)


def _pcn_inner_transitions(
    key: jax.Array,
    theta: jnp.ndarray,
    cached_ell: jnp.ndarray,
    s: jnp.ndarray,
    beta_pcn: jnp.ndarray,
    xi_sym: jnp.ndarray,
    r_in: int,
    model: SgrAResolveModel,
    global_prob: float = 0.10,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Gradient-free pCN (90% local beta_pCN + 10% global Pi_ref = N(xi_sym, I_k) independence MH)."""
    c_w = float(model.lam) / float(model.n_train)
    u_init = -c_w * jnp.sum(jnp.exp(cached_ell - s[None, :]), axis=1)
    rho_pcn = jnp.sqrt(1.0 - beta_pcn * beta_pcn)

    def r_body(carry, r_idx):
        th_c, ell_c, u_c, acc_sum = carry
        rk = jax.random.fold_in(key, r_idx)
        k_br, k_z, k_u = jax.random.split(rk, 3)

        is_glob = (
            jax.random.uniform(k_br, shape=(th_c.shape[0],), dtype=jnp.float64) < global_prob
        )
        zeta = jax.random.normal(k_z, shape=th_c.shape, dtype=jnp.float64)
        th_loc = rho_pcn * th_c + beta_pcn * zeta
        th_glob = xi_sym[None, :] + zeta
        th_p = jnp.where(is_glob[:, None], th_glob, th_loc)

        ell_p = model.ell_train_batch(th_p)
        u_p = -c_w * jnp.sum(jnp.exp(ell_p - s[None, :]), axis=1)

        # Local branch: Pi-reversible pCN -> log alpha = U_s(th_c) - U_s(th_p)
        # Global branch: independence from Pi_ref = N(xi_sym, I_k) ->
        #   log alpha = (U_s(th_c) - U_s(th_p)) + <th_c - th_p, xi_sym>
        prior_ref_corr = jnp.sum((th_c - th_p) * xi_sym[None, :], axis=1)
        log_a = (u_c - u_p) + jnp.where(is_glob, prior_ref_corr, 0.0)
        acc_p = jnp.where(
            jnp.isnan(log_a), 0.0, jnp.minimum(1.0, jnp.exp(jnp.minimum(log_a, 0.0)))
        )
        acc_mask = jax.random.uniform(k_u, shape=(th_c.shape[0],), dtype=jnp.float64) < acc_p

        th_n = jnp.where(acc_mask[:, None], th_p, th_c)
        ell_n = jnp.where(acc_mask[:, None], ell_p, ell_c)
        u_n = jnp.where(acc_mask, u_p, u_c)
        return (th_n, ell_n, u_n, acc_sum + jnp.mean(acc_p)), None

    (th_out, ell_out, _, acc_tot), _ = jax.lax.scan(
        r_body, (theta, cached_ell, u_init, jnp.float64(0.0)), jnp.arange(r_in)
    )
    return th_out, ell_out, acc_tot / float(r_in)


def _hybrid_inner_transitions(
    key: jax.Array,
    theta: jnp.ndarray,
    cached_ell: jnp.ndarray,
    s: jnp.ndarray,
    precond: BlockPrecond,
    eps_phmc: jnp.ndarray,
    r_in: int,
    model: SgrAResolveModel,
    prob_hmc: float = 0.75,
    prob_macro: float = 0.15,
    sigma_macro: float = 0.6,
    l_lf: int = 2,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Mode-bridging single-particle reversible Metropolis mixture (Appendix I.5):
      - w.p. 0.75: frozen M_block Split-Prior pHMC (L_lf = 2, step size eps_phmc)
      - w.p. 0.15: symmetric macro-scale RW theta' = theta + sigma_macro * U_8 @ eps (eps ~ N(0, I_8))
                   on the top-8 M_block eigenvectors (q_low[:, -8:] embedded on IDX_LOW)
      - w.p. 0.10: Metropolized independence proposal from Pi_ref = N(xi_sym, I_k).
    """
    c_w = float(model.lam) / float(model.n_train)
    u_init = -c_w * jnp.sum(jnp.exp(cached_ell - s[None, :]), axis=1)
    q_low = precond.q_low
    u8_low = q_low[:, -8:]
    idx_low_j = jnp.asarray(IDX_LOW)
    xi_sym = precond.xi_sym
    omega_y = _omega_eig(precond)
    ang = (omega_y * eps_phmc)[None, :]
    cos_a = jnp.cos(ang)
    sin_a = jnp.sin(ang)
    kick = (0.5 * eps_phmc * omega_y)[None, :]
    n_p = theta.shape[0]

    def _run_hmc_proposal(th_0: jnp.ndarray, ell_0: jnp.ndarray, u_0: jnp.ndarray, g_0: jnp.ndarray, hg_0: jnp.ndarray, kp: jax.Array):
        u_start, g_start, _ = jax.lax.cond(
            hg_0,
            lambda t: (u_0, g_0, ell_0),
            lambda t: model.U_s_and_grad_batch(t, s),
            th_0,
        )
        vu0 = jax.random.normal(kp, shape=th_0.shape, dtype=jnp.float64)
        y0 = _to_eig_coords(th_0, q_low)

        def lf_body(lf_carry, _):
            y_k, vu_k, g_k, _, _ = lf_carry
            gy_k = _to_eig_coords(g_k, q_low)
            vu_h = vu_k - kick * gy_k
            y_n = cos_a * y_k + sin_a * vu_h
            vu_r = -sin_a * y_k + cos_a * vu_h
            x_n = _from_eig_coords(y_n, q_low)
            u_n, g_n, ell_n = model.U_s_and_grad_batch(x_n, s)
            gy_n = _to_eig_coords(g_n, q_low)
            vu_n = vu_r - kick * gy_n
            return (y_n, vu_n, g_n, u_n, ell_n), None

        (y_p, vu_p, g_p, u_p, ell_p), _ = jax.lax.scan(
            lf_body, (y0, vu0, g_start, u_start, ell_0), None, length=l_lf
        )
        th_p = _from_eig_coords(y_p, q_low)
        h_c = u_start + 0.5 * jnp.sum(y0 * y0, axis=1) + 0.5 * jnp.sum(vu0 * vu0, axis=1)
        h_p = u_p + 0.5 * jnp.sum(y_p * y_p, axis=1) + 0.5 * jnp.sum(vu_p * vu_p, axis=1)
        return th_p, ell_p, u_p, g_p, g_start, (h_c - h_p)

    if n_p == 1:
        def _do_hmc_1(op):
            th_0, ell_0, u_0, g_0, hg_0, kp, km = op
            th_p, ell_p, u_p, g_p, g_st, log_a = _run_hmc_proposal(th_0, ell_0, u_0, g_0, hg_0, kp)
            acc_p = jnp.where(
                jnp.isnan(log_a), 0.0, jnp.minimum(1.0, jnp.exp(jnp.minimum(log_a, 0.0)))
            )
            acc_m = jax.random.uniform(km, shape=(1,), dtype=jnp.float64) < acc_p
            th_n = jnp.where(acc_m[:, None], th_p, th_0)
            ell_n = jnp.where(acc_m[:, None], ell_p, ell_0)
            u_n = jnp.where(acc_m, u_p, u_0)
            g_n = jnp.where(acc_m[:, None], g_p, g_st)
            return th_n, ell_n, u_n, g_n, jnp.bool_(True), jnp.mean(acc_p)

        def _do_macro_1(op):
            th_0, ell_0, u_0, g_0, hg_0, kp, km = op
            eps8 = jax.random.normal(kp, shape=(1, 8), dtype=jnp.float64)
            delta_low = sigma_macro * (eps8 @ u8_low.T)
            th_p = th_0.at[:, idx_low_j].add(delta_low)
            ell_p = model.ell_train_batch(th_p)
            u_p = -c_w * jnp.sum(jnp.exp(ell_p - s[None, :]), axis=1)
            th_low = th_0[:, idx_low_j]
            prior_diff = -jnp.sum(th_low * delta_low, axis=1) - 0.5 * jnp.sum(
                delta_low * delta_low, axis=1
            )
            log_a = (u_0 - u_p) + prior_diff
            acc_p = jnp.where(
                jnp.isnan(log_a), 0.0, jnp.minimum(1.0, jnp.exp(jnp.minimum(log_a, 0.0)))
            )
            acc_m = jax.random.uniform(km, shape=(1,), dtype=jnp.float64) < acc_p
            th_n = jnp.where(acc_m[:, None], th_p, th_0)
            ell_n = jnp.where(acc_m[:, None], ell_p, ell_0)
            u_n = jnp.where(acc_m, u_p, u_0)
            return th_n, ell_n, u_n, g_0, hg_0 & (~acc_m[0]), jnp.mean(acc_p)

        def _do_glob_1(op):
            th_0, ell_0, u_0, g_0, hg_0, kp, km = op
            zeta = jax.random.normal(kp, shape=th_0.shape, dtype=jnp.float64)
            th_p = xi_sym[None, :] + zeta
            ell_p = model.ell_train_batch(th_p)
            u_p = -c_w * jnp.sum(jnp.exp(ell_p - s[None, :]), axis=1)
            prior_ref_corr = jnp.sum((th_0 - th_p) * xi_sym[None, :], axis=1)
            log_a = (u_0 - u_p) + prior_ref_corr
            acc_p = jnp.where(
                jnp.isnan(log_a), 0.0, jnp.minimum(1.0, jnp.exp(jnp.minimum(log_a, 0.0)))
            )
            acc_m = jax.random.uniform(km, shape=(1,), dtype=jnp.float64) < acc_p
            th_n = jnp.where(acc_m[:, None], th_p, th_0)
            ell_n = jnp.where(acc_m[:, None], ell_p, ell_0)
            u_n = jnp.where(acc_m, u_p, u_0)
            return th_n, ell_n, u_n, g_0, hg_0 & (~acc_m[0]), jnp.mean(acc_p)

        def r_body(carry, r_idx):
            th_c, ell_c, u_c, g_c, hg_c, acc_sum = carry
            rk = jax.random.fold_in(key, r_idx)
            k_br, k_prop, k_mh = jax.random.split(rk, 3)
            u_br = jax.random.uniform(k_br, shape=(), dtype=jnp.float64)
            br_idx = jnp.where(
                u_br < prob_hmc, 0, jnp.where(u_br < (prob_hmc + prob_macro), 1, 2)
            )
            th_n, ell_n, u_n, g_n, hg_n, acc_i = jax.lax.switch(
                br_idx,
                [_do_hmc_1, _do_macro_1, _do_glob_1],
                (th_c, ell_c, u_c, g_c, hg_c, k_prop, k_mh),
            )
            return (th_n, ell_n, u_n, g_n, hg_n, acc_sum + acc_i), None
    else:
        def r_body(carry, r_idx):
            th_c, ell_c, u_c, g_c, hg_c, acc_sum = carry
            rk = jax.random.fold_in(key, r_idx)
            k_br, k_hmc, k_mac, k_glb, k_mh = jax.random.split(rk, 5)
            u_br = jax.random.uniform(k_br, shape=(n_p,), dtype=jnp.float64)
            is_hmc = u_br < prob_hmc
            is_glob = u_br >= (prob_hmc + prob_macro)

            th_hmc, ell_hmc, u_hmc, g_hmc, g_st, log_a_hmc = _run_hmc_proposal(
                th_c, ell_c, u_c, g_c, hg_c, k_hmc
            )

            eps8 = jax.random.normal(k_mac, shape=(n_p, 8), dtype=jnp.float64)
            delta_low = sigma_macro * (eps8 @ u8_low.T)
            th_mac = th_c.at[:, idx_low_j].add(delta_low)
            zeta = jax.random.normal(k_glb, shape=th_c.shape, dtype=jnp.float64)
            th_glb = xi_sym[None, :] + zeta
            th_mh = jnp.where(is_glob[:, None], th_glb, th_mac)
            ell_mh = model.ell_train_batch(th_mh)
            u_mh = -c_w * jnp.sum(jnp.exp(ell_mh - s[None, :]), axis=1)

            th_low = th_c[:, idx_low_j]
            log_a_mac = (
                (u_c - u_mh)
                - jnp.sum(th_low * delta_low, axis=1)
                - 0.5 * jnp.sum(delta_low * delta_low, axis=1)
            )
            log_a_glb = (u_c - u_mh) + jnp.sum((th_c - th_mh) * xi_sym[None, :], axis=1)

            th_p = jnp.where(is_hmc[:, None], th_hmc, th_mh)
            ell_p = jnp.where(is_hmc[:, None], ell_hmc, ell_mh)
            u_p = jnp.where(is_hmc, u_hmc, u_mh)
            log_a = jnp.where(is_hmc, log_a_hmc, jnp.where(is_glob, log_a_glb, log_a_mac))

            acc_p = jnp.where(
                jnp.isnan(log_a), 0.0, jnp.minimum(1.0, jnp.exp(jnp.minimum(log_a, 0.0)))
            )
            acc_m = jax.random.uniform(k_mh, shape=(n_p,), dtype=jnp.float64) < acc_p

            th_n = jnp.where(acc_m[:, None], th_p, th_c)
            ell_n = jnp.where(acc_m[:, None], ell_p, ell_c)
            u_n = jnp.where(acc_m, u_p, u_c)
            g_n = jnp.where(acc_m[:, None], g_hmc, g_st)
            hg_n = jnp.all(is_hmc | (~acc_m))
            return (th_n, ell_n, u_n, g_n, hg_n, acc_sum + jnp.mean(acc_p)), None

    init_carry = (
        theta,
        cached_ell,
        u_init,
        jnp.zeros_like(theta),
        jnp.bool_(False),
        jnp.float64(0.0),
    )
    (th_out, ell_out, _, _, _, acc_tot), _ = jax.lax.scan(
        r_body, init_carry, jnp.arange(r_in)
    )
    return th_out, ell_out, acc_tot / float(r_in)


def _block_sghmc_obabo_step(
    key: jax.Array,
    theta: jnp.ndarray,
    vel_u: jnp.ndarray,
    s: jnp.ndarray,
    precond: BlockPrecond,
    delta_sg: jnp.ndarray,
    alpha_t: jnp.ndarray,
    c_batch: int,
    l_lf: int,
    gamma_fric: float,
    model: SgrAResolveModel,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Minibatch Tamed M_block Split-Prior OBABO SGHMC + shared-batch balanced block update."""
    q_low = precond.q_low
    omega_y = _omega_eig(precond)

    k_batch, k_obabo = jax.random.split(key)
    batch_idx = jax.random.choice(k_batch, model.n_train, shape=(c_batch,), replace=False)

    ang = (omega_y * delta_sg)[None, :]
    cos_a = jnp.cos(ang)
    sin_a = jnp.sin(ang)
    eta_o = jnp.exp(-0.5 * gamma_fric * delta_sg)
    noise_o = jnp.sqrt(jnp.maximum(1.0 - eta_o * eta_o, 0.0))

    def _tamed_whitened_grad(g_raw: jnp.ndarray) -> jnp.ndarray:
        gy = _to_eig_coords(g_raw, q_low)
        gw = omega_y[None, :] * gy
        return gw / (1.0 + delta_sg * jnp.abs(gw))

    _, g0_raw, ell_sub0 = model.U_s_minibatch_and_grad_batch(theta, s, batch_idx)
    gw0 = _tamed_whitened_grad(g0_raw)
    y0 = _to_eig_coords(theta, q_low)

    def lf_body(carry, lf_idx):
        y_c, vu_c, gw_c, _ = carry
        sk = jax.random.fold_in(k_obabo, lf_idx)
        k_o1, k_o2 = jax.random.split(sk)
        z1 = jax.random.normal(k_o1, shape=vu_c.shape, dtype=jnp.float64)
        z2 = jax.random.normal(k_o2, shape=vu_c.shape, dtype=jnp.float64)

        # O -> B -> A -> B -> O in M_block eigenspace y-coordinates
        vu_o1 = eta_o * vu_c + noise_o * z1
        vu_b1 = vu_o1 - 0.5 * delta_sg * gw_c
        y_n = cos_a * y_c + sin_a * vu_b1
        vu_a = -sin_a * y_c + cos_a * vu_b1
        x_n = _from_eig_coords(y_n, q_low)
        _, gn_raw, ell_sub_n = model.U_s_minibatch_and_grad_batch(x_n, s, batch_idx)
        gw_n = _tamed_whitened_grad(gn_raw)
        vu_b2 = vu_a - 0.5 * delta_sg * gw_n
        vu_o2 = eta_o * vu_b2 + noise_o * z2
        return (y_n, vu_o2, gw_n, ell_sub_n), None

    (y_out, vu_out, _, ell_sub_out), _ = jax.lax.scan(
        lf_body, (y0, vel_u, gw0, ell_sub0), jnp.arange(l_lf)
    )
    th_out = _from_eig_coords(y_out, q_low)

    f_tr = float(c_batch) / float(model.n_train)
    beta_t = jnp.minimum(1.0, alpha_t / f_tr)
    log_mu_sub = bank_log_mu_hat(ell_sub_out)
    s_sub_updated = recursion_update_log_z(s[batch_idx], log_mu_sub, beta_t)
    s_next = s.at[batch_idx].set(s_sub_updated)
    return th_out, vu_out, s_next, jnp.float64(1.0)


def _block_split_ula_transitions(
    key: jax.Array,
    theta: jnp.ndarray,
    s: jnp.ndarray,
    precond: BlockPrecond,
    eps: jnp.ndarray,
    r_in: int,
    refresh_s_empirical: bool,
    model: SgrAResolveModel,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Unadjusted frozen M_block Split-Prior Langevin transitions for EFP-ULA
    (refresh_s_empirical=False) and MFLD (refresh_s_empirical=True, updating s_emp every step).
    """
    q_low = precond.q_low
    omega_y = _omega_eig(precond)
    ang = (omega_y * eps)[None, :]
    cos_a = jnp.cos(ang)
    sin_a = jnp.sin(ang)
    kick = (0.5 * eps * omega_y)[None, :]

    def r_body(th_c, r_idx):
        rk = jax.random.fold_in(key, r_idx)
        zeta = jax.random.normal(rk, shape=th_c.shape, dtype=jnp.float64)
        if refresh_s_empirical:
            def _u_mfld(x_b):
                ell_b = model.ell_train_batch(x_b)
                s_emp = jax.lax.stop_gradient(bank_log_mu_hat(ell_b))
                c_w = float(model.lam) / float(model.n_train)
                u_v = -c_w * jnp.sum(jnp.exp(ell_b - s_emp[None, :]), axis=1)
                return jnp.sum(u_v)

            g_c = jax.grad(_u_mfld)(th_c)
        else:
            _, g_c, _ = model.U_s_and_grad_batch(th_c, s)

        y_c = _to_eig_coords(th_c, q_low)
        gy_c = _to_eig_coords(g_c, q_low)
        vu_half = zeta - kick * gy_c
        y_n = cos_a * y_c + sin_a * vu_half
        th_n = _from_eig_coords(y_n, q_low)
        return th_n, None

    th_out, _ = jax.lax.scan(r_body, theta, jnp.arange(r_in))
    ell_out = model.ell_train_batch(th_out)
    return th_out, ell_out


# ---------------------------------------------------------------------------
# Compiled Chunk Runner (Nested scan: n_blocks x 500 outer steps)
# ---------------------------------------------------------------------------


def get_compiled_chunk_runner(
    model: SgrAResolveModel,
    method: str,
    n_particles: int,
    n_blocks: int = 20,
    subblock_steps: int = SUBBLOCK_STEPS,
    c_batch: int = 256,
    save_block_thetas: bool = False,
):
    """Build and cache a JIT-compiled chunk runner of length n_blocks * subblock_steps."""
    cache_key = (
        id(model),
        method,
        int(n_particles),
        int(n_blocks),
        int(subblock_steps),
        int(c_batch),
        bool(save_block_thetas),
    )
    if cache_key in _CHUNK_JIT_CACHE:
        return _CHUNK_JIT_CACHE[cache_key]

    @jax.jit
    def _run_chunk(
        state: EFPState,
        theta_0_ref: jnp.ndarray,
        precond: BlockPrecond,
        step_param: jnp.ndarray,
        gain_a: jnp.ndarray,
        gain_b: jnp.ndarray,
        const_alpha: jnp.ndarray,
        base_key: jax.Array,
        tail_start_exclusive: jnp.ndarray = jnp.int64(TAIL_AVG_START_EXCLUSIVE),
        tail_end_inclusive: jnp.ndarray = jnp.int64(TAIL_AVG_END_INCLUSIVE),
    ):
        def block_fn(b_state: EFPState, blk_idx: jnp.ndarray):
            def inner_step(c_carry, sub_idx):
                st, _, _, acc_acc = c_carry
                t_curr = st.step_t
                s_prev = st.s
                step_key = jax.random.fold_in(base_key, t_curr)

                if method in ("efp_ula",):
                    alpha_t = const_alpha
                else:
                    alpha_t = gain_a / (t_curr.astype(jnp.float64) + gain_b)

                if method == "efp_phmc":
                    th_n, ell_n, acc_t = _block_split_hmc_inner_transitions(
                        step_key, st.theta, s_prev, precond, step_param, 1, 2, model
                    )
                    vu_n = st.vel_u
                    log_mu = bank_log_mu_hat(ell_n)
                    s_n = recursion_update_log_z(s_prev, log_mu, alpha_t)
                elif method == "restarted_efp_phmc":
                    th_n, ell_n, acc_t = _block_split_hmc_inner_transitions(
                        step_key, theta_0_ref, s_prev, precond, step_param, 1, 2, model
                    )
                    vu_n = st.vel_u
                    log_mu = bank_log_mu_hat(ell_n)
                    s_n = recursion_update_log_z(s_prev, log_mu, alpha_t)
                elif method == "efp_pmala_r2":
                    th_n, ell_n, acc_t = _block_split_hmc_inner_transitions(
                        step_key, st.theta, s_prev, precond, step_param, 2, 1, model
                    )
                    vu_n = st.vel_u
                    log_mu = bank_log_mu_hat(ell_n)
                    s_n = recursion_update_log_z(s_prev, log_mu, alpha_t)
                elif method == "efp_pmala_r1":
                    th_n, ell_n, acc_t = _block_split_hmc_inner_transitions(
                        step_key, st.theta, s_prev, precond, step_param, 1, 1, model
                    )
                    vu_n = st.vel_u
                    log_mu = bank_log_mu_hat(ell_n)
                    s_n = recursion_update_log_z(s_prev, log_mu, alpha_t)
                elif method == "efp_pcn":
                    th_n, ell_n, acc_t = _pcn_inner_transitions(
                        step_key,
                        st.theta,
                        st.ell,
                        s_prev,
                        step_param,
                        precond.xi_sym,
                        4,
                        model,
                    )
                    vu_n = st.vel_u
                    log_mu = bank_log_mu_hat(ell_n)
                    s_n = recursion_update_log_z(s_prev, log_mu, alpha_t)
                elif method == "efp_hybrid_r4":
                    th_n, ell_n, acc_t = _hybrid_inner_transitions(
                        step_key,
                        st.theta,
                        st.ell,
                        s_prev,
                        precond,
                        step_param,
                        4,
                        model,
                    )
                    vu_n = st.vel_u
                    log_mu = bank_log_mu_hat(ell_n)
                    s_n = recursion_update_log_z(s_prev, log_mu, alpha_t)
                elif method == "efp_sghmc":
                    th_n, vu_n, s_n, acc_t = _block_sghmc_obabo_step(
                        step_key,
                        st.theta,
                        st.vel_u,
                        s_prev,
                        precond,
                        step_param,
                        alpha_t,
                        c_batch,
                        2,
                        1.0,
                        model,
                    )
                    ell_n = st.ell
                    log_mu = s_n
                elif method == "efp_ula":
                    th_n, ell_n = _block_split_ula_transitions(
                        step_key, st.theta, s_prev, precond, step_param, 2, False, model
                    )
                    vu_n = st.vel_u
                    acc_t = jnp.float64(1.0)
                    log_mu = bank_log_mu_hat(ell_n)
                    s_n = recursion_update_log_z(s_prev, log_mu, alpha_t)
                elif method == "mfld":
                    th_n, ell_n = _block_split_ula_transitions(
                        step_key, st.theta, s_prev, precond, step_param, 2, True, model
                    )
                    vu_n = st.vel_u
                    acc_t = jnp.float64(1.0)
                    log_mu = bank_log_mu_hat(ell_n)
                    s_n = log_mu
                else:
                    raise ValueError(f"Unknown method: {method}")

                next_t = t_curr + jnp.int64(1)
                in_tail = (next_t > tail_start_exclusive) & (next_t <= tail_end_inclusive)
                upd_lza = jnp.where(
                    st.z_acc_count == 0,
                    s_n,
                    jnp.logaddexp(st.log_z_acc, s_n),
                )
                log_z_acc_n = jnp.where(in_tail, upd_lza, st.log_z_acc)
                z_acc_count_n = st.z_acc_count + jnp.where(in_tail, jnp.int64(1), jnp.int64(0))

                next_st = EFPState(
                    theta=th_n,
                    vel_u=vu_n,
                    ell=ell_n,
                    s=s_n,
                    step_t=next_t,
                    log_z_acc=log_z_acc_n,
                    z_acc_count=z_acc_count_n,
                )
                return (next_st, s_prev, log_mu, acc_acc + acc_t), None

            init_inner = (
                b_state,
                b_state.s,
                b_state.s,
                jnp.float64(0.0),
            )
            (end_st, last_s_prev, last_log_mu, acc_sum), _ = jax.lax.scan(
                inner_step, init_inner, jnp.arange(subblock_steps)
            )

            if method == "efp_sghmc":
                ell_full_end = model.ell_train_batch(end_st.theta)
                end_st = EFPState(
                    theta=end_st.theta,
                    vel_u=end_st.vel_u,
                    ell=ell_full_end,
                    s=end_st.s,
                    step_t=end_st.step_t,
                    log_z_acc=end_st.log_z_acc,
                    z_acc_count=end_st.z_acc_count,
                )
                last_log_mu = bank_log_mu_hat(ell_full_end)

            mean_acc = acc_sum / float(subblock_steps)
            diff_log = last_log_mu - last_s_prev
            rel_res = 0.5 * jnp.mean(jnp.square(jnp.expm1(diff_log)))
            feat_res = jnp.mean(
                jnp.square(jnp.exp(last_log_mu) - jnp.exp(last_s_prev))
            )
            log_ratio_res = jnp.mean(jnp.square(diff_log))
            bregman_res = jnp.mean(jnp.expm1(jnp.clip(diff_log, -500.0, 50.0)) - diff_log)
            bank_train_nll = -jnp.mean(last_log_mu)

            ell_te, _ = model.ell_test_and_amps_batch(end_st.theta)
            log_mu_te = bank_log_mu_hat(ell_te)
            bank_test_nll = -jnp.mean(log_mu_te)

            diag_out = {
                "step_t": end_st.step_t,
                "mean_accept": mean_acc,
                "online_rel_res": rel_res,
                "online_feat_res": feat_res,
                "online_log_ratio_res": log_ratio_res,
                "online_bregman_res": bregman_res,
                "s_min": jnp.min(end_st.s),
                "s_median": jnp.median(end_st.s),
                "s_max": jnp.max(end_st.s),
                "online_bank_train_nll": bank_train_nll,
                "online_bank_test_nll": bank_test_nll,
                "s_snapshot": end_st.s,
            }
            if save_block_thetas:
                diag_out["theta_snapshot"] = end_st.theta
            return end_st, diag_out

        final_state, block_diags = jax.lax.scan(
            block_fn, state, jnp.arange(n_blocks)
        )
        return final_state, block_diags

    _CHUNK_JIT_CACHE[cache_key] = _run_chunk
    return _run_chunk
