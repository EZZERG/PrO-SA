"""Unified implementations of the four methods and the evaluation sampler (MATH_BLUEPRINT.md §1–5)."""

from __future__ import annotations

from typing import Any, Dict, Tuple
import math
import jax
import jax.numpy as jnp

from pro_efp.core import (
    bank_log_mu_hat,
    energy_and_grad_U_N,
    log_q_tilde_and_grad,
    recursion_update_log_z,
)
from pro_efp.kernels import (
    blocked_gibbs_sweep,
    current_step_size,
    efp_ghmc_meads_mixture_step_single,
    efp_ghmc_mixture_step_single,
    efp_ghmc_p_mixture_step_single,
    efp_mala_mixture_step_single,
    ghmc_step_precond_single,
    hmc_theta_N_meads_step,
    hmc_theta_N_step,
    hold_refresh_step_1d_single,
    init_dual_averaging,
    meads_determine_parameters,
    mwg_with_counts_sweep,
    poisson_gibbs_step_single,
    theta_N_single_particle_jump,
    ula_step_from_cached_grad,
    update_dual_averaging,
    wgf_leave_one_out_step_bank,
)


DEFAULT_CHECKPOINTS = (1250, 2500, 5000, 10000, 20000)

_SCAN_CACHE: Dict[Tuple[Any, ...], Any] = {}


def make_seed_keys(cell_seed: int, run_seed: int) -> Tuple[jax.Array, jax.Array, jax.Array]:
    """Deterministic key schedule per (cell_seed, run_seed) (HANDOVER.md §4):
    Returns (k_bank, k_z0, k_loop) so all four methods share the exact same initial bank
    from k_bank, EFP/EFP-ULA share z_0 from k_z0, and EFP-ULA / WGF share noise from k_loop.
    """
    root = jax.random.PRNGKey(100_000 * int(cell_seed) + int(run_seed))
    k_bank, k_z0, k_loop = jax.random.split(root, 3)
    return k_bank, k_z0, k_loop


def init_bank_and_z0(
    k_bank: jax.Array,
    k_z0: jax.Array,
    N: int,
    model,
    init_mode: str = "prior",
    z0_mode: str = "prior_mc",
    M0: int = 1024,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, int]:
    """Initialise particle bank theta_0 and coordinate log_z_0 (MATH_BLUEPRINT.md §2.2).

    init_mode: 'prior', 'adverse' (Exp. 1), or 'near_needle' (Exp. 3)
    z0_mode: 'prior_mc' (M0=1024 prior draws) or 'bank' (hat_mu(theta_0), used by WGF and adverse start)
    Returns: (theta_0, log_phi_0, log_z_0, init_evals)
    """
    if init_mode == "prior":
        theta_0 = model.sample_prior(k_bank, N)
    elif init_mode == "adverse":
        theta_0 = model.sample_adverse_bank(k_bank, N)
    elif init_mode == "near_needle":
        theta_0 = model.sample_near_needle_bank(k_bank, N)
    else:
        raise ValueError(f"Unknown init_mode: {init_mode}")

    log_phi_0 = jax.vmap(model.log_phi)(theta_0)  # (N, n)

    if z0_mode == "bank" or init_mode in ("adverse", "near_needle"):
        log_z_0 = bank_log_mu_hat(log_phi_0)
        init_evals = N if init_mode in ("adverse", "near_needle") else 0
    elif z0_mode == "prior_mc":
        prior_draws = model.sample_prior(k_z0, M0)
        log_phi_mc = jax.vmap(model.log_phi)(prior_draws)  # (M0, n)
        log_z_0 = jax.nn.logsumexp(log_phi_mc, axis=0) - math.log(float(M0))
        init_evals = M0
    else:
        raise ValueError(f"Unknown z0_mode: {z0_mode}")

    return theta_0, log_phi_0, log_z_0, init_evals


def check_bank_divergence(
    theta_bank: jnp.ndarray,
    log_z: jnp.ndarray,
    model,
    threshold: float = 1e3,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Check non-finite state or max_j ||P^{-1/2} theta^(j)||_inf > 10^3 (MATH_BLUEPRINT.md §4, §11).
    Returns (is_nonfinite, is_diverged).
    """
    finite_th = jnp.all(jnp.isfinite(theta_bank))
    finite_z = jnp.all(jnp.isfinite(log_z))
    is_nonfinite = ~(finite_th & finite_z)
    whitened = jnp.abs(theta_bank * model.P_inv_sqrt[None, :])
    max_norm = jnp.max(whitened)
    is_diverged = is_nonfinite | (max_norm > threshold)
    return is_nonfinite, is_diverged


# ---------------------------------------------------------------------------
# Unified recursion runner for EFP, EFP-ULA, and WGF (MATH_BLUEPRINT.md §1.5)
# ---------------------------------------------------------------------------

def _get_compiled_recursion_core(
    model,
    N: int,
    T: int,
    kernel_type: str,
    gain_type: str,
    warmup_iters: int,
    ghmc_L_f: int,
    ghmc_rho: float,
    semi_conjugate: bool,
    hold_refresh_grid: Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray] | None,
):
    cache_key = (
        id(model),
        N,
        T,
        kernel_type,
        gain_type,
        warmup_iters,
        ghmc_L_f,
        ghmc_rho,
        semi_conjugate,
        id(hold_refresh_grid) if hold_refresh_grid is not None else None,
    )
    if cache_key in _SCAN_CACHE:
        return _SCAN_CACHE[cache_key]

    def core_fn(
        theta_0: jnp.ndarray,
        log_phi_0: jnp.ndarray,
        log_z_0: jnp.ndarray,
        k_loop: jax.Array,
        init_evals: jnp.ndarray,
        gain_a: jnp.ndarray,
        gain_b: jnp.ndarray,
        const_alpha: jnp.ndarray,
        p_J: jnp.ndarray,
        ula_h: jnp.ndarray,
        init_step: jnp.ndarray,
    ):
        def alpha_schedule(t: jnp.ndarray) -> jnp.ndarray:
            if gain_type == "efp":
                return gain_a / (t.astype(jnp.float64) + gain_b)
            elif gain_type == "constant":
                return const_alpha
            elif gain_type == "wgf":
                return jnp.float64(1.0)
            else:
                raise ValueError(f"Unknown gain_type: {gain_type}")

        k_mom_init, k_steps_root = jax.random.split(k_loop)
        p_0 = (
            jax.random.normal(k_mom_init, shape=theta_0.shape, dtype=jnp.float64)
            * model.P_inv_sqrt[None, :]
        )
        da_0 = jax.vmap(init_dual_averaging)(jnp.full((N,), init_step, dtype=jnp.float64))

        _, grad_lp_0 = jax.vmap(model.log_prior_and_grad)(theta_0)
        log_phi_0_u, grad_lphi_0 = jax.vmap(model.log_phi_and_grad)(theta_0)
        d_dim = theta_0.shape[1]

        if kernel_type in ("ghmc_meads_mix", "ghmc_p_mix"):
            K_ens = max(N, 128)
            n_aux = K_ens - N
            reps = (K_ens + N - 1) // N
            th_tiled = jnp.tile(theta_0, (reps, 1))[:K_ens]
            lp_tiled = jnp.tile(log_phi_0_u, (reps, 1))[:K_ens]
            th_aux_0 = th_tiled[N:]
            lp_aux_0 = lp_tiled[N:]
            u_bank_0 = jax.random.normal(k_mom_init, shape=theta_0.shape, dtype=jnp.float64)
            u_aux_0 = jax.random.normal(
                jax.random.fold_in(k_mom_init, 777777), shape=th_aux_0.shape, dtype=jnp.float64
            )

            def warmup_step_fn(carry, t):
                (
                    th_bank,
                    u_bank,
                    lp_bank,
                    th_aux,
                    u_aux,
                    lp_aux,
                    log_z,
                    da_state,
                    meads_eps,
                    meads_gamma,
                    meads_alpha,
                    meads_rho,
                    meads_sigma,
                    cum_evals,
                    cum_j_props,
                    cum_j_accs,
                    cum_j_cross,
                    curr_streak,
                    max_streak,
                    gt100_steps,
                    failed,
                    diverged,
                    first_fail_t,
                ) = carry

                th_all = jnp.concatenate([th_bank, th_aux], axis=0)
                _, g_all, _ = jax.vmap(lambda x: log_q_tilde_and_grad(x, log_z, model))(th_all)
                eps_m, gam_m, alp_m, rho_m, sig_m = meads_determine_parameters(
                    th_all, g_all, t + 1
                )

                step_key = jax.random.fold_in(k_steps_root, t)
                alpha_t = alpha_schedule(t)
                p_keys = jax.random.split(step_key, N)

                if kernel_type == "ghmc_meads_mix":
                    th_cand, u_cand, lp_cand, _, ev_vec = jax.vmap(
                        lambda k, th, u, lp: efp_ghmc_meads_mixture_step_single(
                            k, th, u, lp, log_z, eps_m, rho_m, sig_m, p_J, model, L_f=ghmc_L_f
                        )
                    )(p_keys, th_bank, u_bank, lp_bank)
                    da_cand = da_state
                    eps_step_aux = eps_m
                    rho_step_aux = rho_m
                else:  # ghmc_p_mix
                    th_cand, u_cand, lp_cand, da_cand, ev_vec = jax.vmap(
                        lambda k, th, u, lp, da: efp_ghmc_p_mixture_step_single(
                            k,
                            th,
                            u,
                            lp,
                            log_z,
                            da,
                            jnp.bool_(True),
                            sig_m,
                            p_J,
                            model,
                            L_f=ghmc_L_f,
                            rho=ghmc_rho,
                        )
                    )(p_keys, th_bank, u_bank, lp_bank, da_state)
                    eps_step_aux = jnp.mean(current_step_size(da_cand, jnp.bool_(True)))
                    rho_step_aux = jnp.float64(ghmc_rho)

                if n_aux > 0:
                    aux_keys = jax.random.split(jax.random.fold_in(step_key, 999999), n_aux)
                    th_aux_cand, u_aux_cand, lp_aux_cand, _, _ = jax.vmap(
                        lambda k, th, u, lp: ghmc_step_precond_single(
                            k,
                            th,
                            u,
                            log_z,
                            eps_m if kernel_type == "ghmc_meads_mix" else eps_step_aux,
                            rho_m if kernel_type == "ghmc_meads_mix" else rho_step_aux,
                            sig_m,
                            model,
                            L_f=ghmc_L_f,
                        )
                    )(aux_keys, th_aux, u_aux, lp_aux)
                else:
                    th_aux_cand, u_aux_cand, lp_aux_cand = th_aux, u_aux, lp_aux

                step_evals = jnp.sum(ev_vec)
                is_jump_vec = ev_vec == jnp.int64(1)
                j_acc_vec = is_jump_vec & jnp.any(th_cand != th_bank, axis=-1)
                j_cross_vec = j_acc_vec & (model.in_mode_A(th_cand) != model.in_mode_A(th_bank))
                step_j_props = jnp.sum(is_jump_vec.astype(jnp.int64))
                step_j_accs = jnp.sum(j_acc_vec.astype(jnp.int64))
                step_j_cross = jnp.sum(j_cross_vec.astype(jnp.int64))

                log_mu_cand = bank_log_mu_hat(lp_cand)
                log_z_cand = recursion_update_log_z(log_z, log_mu_cand, alpha_t)

                nonfin_now, div_now = check_bank_divergence(th_cand, log_z_cand, model)
                newly_failed = (~failed) & (nonfin_now | div_now)
                failed_next = failed | nonfin_now | div_now
                diverged_next = diverged | div_now
                first_fail_next = jnp.where(newly_failed, t + 1, first_fail_t)

                th_next = jnp.where(failed_next, th_bank, th_cand)
                u_next = jnp.where(failed_next, u_bank, u_cand)
                lp_next = jnp.where(failed_next, lp_bank, lp_cand)
                th_aux_next = jnp.where(failed_next, th_aux, th_aux_cand)
                u_aux_next = jnp.where(failed_next, u_aux, u_aux_cand)
                lp_aux_next = jnp.where(failed_next, lp_aux, lp_aux_cand)
                log_z_next = jnp.where(failed_next, log_z, log_z_cand)
                log_mu_next = jnp.where(failed_next, bank_log_mu_hat(lp_bank), log_mu_cand)
                evals_next = cum_evals + step_evals
                j_props_next = jnp.where(failed_next, cum_j_props, cum_j_props + step_j_props)
                j_accs_next = jnp.where(failed_next, cum_j_accs, cum_j_accs + step_j_accs)
                j_cross_next = jnp.where(failed_next, cum_j_cross, cum_j_cross + step_j_cross)

                unchanged_j = jnp.all(th_next == th_bank, axis=-1)
                curr_streak_next = jnp.where(unchanged_j, curr_streak + 1, jnp.int64(0))
                max_streak_next = jnp.maximum(max_streak, jnp.max(curr_streak_next))
                added_gt100 = jnp.sum(
                    jnp.where(
                        curr_streak_next == 101,
                        jnp.int64(101),
                        jnp.where(curr_streak_next > 101, jnp.int64(1), jnp.int64(0)),
                    )
                )
                gt100_steps_next = gt100_steps + added_gt100

                new_carry = (
                    th_next,
                    u_next,
                    lp_next,
                    th_aux_next,
                    u_aux_next,
                    lp_aux_next,
                    log_z_next,
                    da_cand,
                    eps_m,
                    gam_m,
                    alp_m,
                    rho_m,
                    sig_m,
                    evals_next,
                    j_props_next,
                    j_accs_next,
                    j_cross_next,
                    curr_streak_next,
                    max_streak_next,
                    gt100_steps_next,
                    failed_next,
                    diverged_next,
                    first_fail_next,
                )
                history_out = (
                    th_next,
                    log_z_next,
                    log_mu_next,
                    evals_next,
                    j_props_next,
                    j_accs_next,
                    j_cross_next,
                    max_streak_next,
                    gt100_steps_next,
                )
                return new_carry, history_out

            w_len = min(warmup_iters, T)
            init_warm_carry = (
                theta_0,
                u_bank_0,
                log_phi_0_u,
                th_aux_0,
                u_aux_0,
                lp_aux_0,
                log_z_0,
                da_0,
                jnp.float64(init_step),
                jnp.float64(1.0),
                jnp.float64(0.1),
                jnp.float64(ghmc_rho),
                jnp.ones((d_dim,), dtype=jnp.float64),
                jnp.asarray(init_evals, dtype=jnp.int64),
                jnp.int64(0),
                jnp.int64(0),
                jnp.int64(0),
                jnp.zeros((N,), dtype=jnp.int64),
                jnp.int64(0),
                jnp.int64(0),
                jnp.bool_(False),
                jnp.bool_(False),
                jnp.int64(0),
            )
            warm_carry, warm_hist = jax.lax.scan(
                warmup_step_fn, init_warm_carry, jnp.arange(w_len, dtype=jnp.int64)
            )
            (
                th_w,
                u_w,
                lp_w,
                _,
                _,
                _,
                log_z_w,
                da_w,
                eps_f,
                gam_f,
                alp_f,
                rho_f,
                sig_f,
                evals_w,
                j_props_w,
                j_accs_w,
                j_cross_w,
                curr_streak_w,
                max_streak_w,
                gt100_steps_w,
                failed_w,
                diverged_w,
                first_fail_w,
            ) = warm_carry

            def post_step_fn(carry, t):
                (
                    th_bank,
                    u_bank,
                    lp_bank,
                    log_z,
                    cum_evals,
                    cum_j_props,
                    cum_j_accs,
                    cum_j_cross,
                    curr_streak,
                    max_streak,
                    gt100_steps,
                    failed,
                    diverged,
                    first_fail_t,
                ) = carry

                step_key = jax.random.fold_in(k_steps_root, t)
                alpha_t = alpha_schedule(t)
                p_keys = jax.random.split(step_key, N)

                if kernel_type == "ghmc_meads_mix":
                    th_cand, u_cand, lp_cand, _, ev_vec = jax.vmap(
                        lambda k, th, u, lp: efp_ghmc_meads_mixture_step_single(
                            k, th, u, lp, log_z, eps_f, rho_f, sig_f, p_J, model, L_f=ghmc_L_f
                        )
                    )(p_keys, th_bank, u_bank, lp_bank)
                else:  # ghmc_p_mix
                    th_cand, u_cand, lp_cand, _, ev_vec = jax.vmap(
                        lambda k, th, u, lp, da: efp_ghmc_p_mixture_step_single(
                            k,
                            th,
                            u,
                            lp,
                            log_z,
                            da,
                            jnp.bool_(False),
                            sig_f,
                            p_J,
                            model,
                            L_f=ghmc_L_f,
                            rho=ghmc_rho,
                        )
                    )(p_keys, th_bank, u_bank, lp_bank, da_w)

                step_evals = jnp.sum(ev_vec)
                is_jump_vec = ev_vec == jnp.int64(1)
                j_acc_vec = is_jump_vec & jnp.any(th_cand != th_bank, axis=-1)
                j_cross_vec = j_acc_vec & (model.in_mode_A(th_cand) != model.in_mode_A(th_bank))
                step_j_props = jnp.sum(is_jump_vec.astype(jnp.int64))
                step_j_accs = jnp.sum(j_acc_vec.astype(jnp.int64))
                step_j_cross = jnp.sum(j_cross_vec.astype(jnp.int64))

                log_mu_cand = bank_log_mu_hat(lp_cand)
                log_z_cand = recursion_update_log_z(log_z, log_mu_cand, alpha_t)

                nonfin_now, div_now = check_bank_divergence(th_cand, log_z_cand, model)
                newly_failed = (~failed) & (nonfin_now | div_now)
                failed_next = failed | nonfin_now | div_now
                diverged_next = diverged | div_now
                first_fail_next = jnp.where(newly_failed, t + 1, first_fail_t)

                th_next = jnp.where(failed_next, th_bank, th_cand)
                u_next = jnp.where(failed_next, u_bank, u_cand)
                lp_next = jnp.where(failed_next, lp_bank, lp_cand)
                log_z_next = jnp.where(failed_next, log_z, log_z_cand)
                log_mu_next = jnp.where(failed_next, bank_log_mu_hat(lp_bank), log_mu_cand)
                evals_next = cum_evals + step_evals
                j_props_next = jnp.where(failed_next, cum_j_props, cum_j_props + step_j_props)
                j_accs_next = jnp.where(failed_next, cum_j_accs, cum_j_accs + step_j_accs)
                j_cross_next = jnp.where(failed_next, cum_j_cross, cum_j_cross + step_j_cross)

                unchanged_j = jnp.all(th_next == th_bank, axis=-1)
                curr_streak_next = jnp.where(unchanged_j, curr_streak + 1, jnp.int64(0))
                max_streak_next = jnp.maximum(max_streak, jnp.max(curr_streak_next))
                added_gt100 = jnp.sum(
                    jnp.where(
                        curr_streak_next == 101,
                        jnp.int64(101),
                        jnp.where(curr_streak_next > 101, jnp.int64(1), jnp.int64(0)),
                    )
                )
                gt100_steps_next = gt100_steps + added_gt100

                new_carry = (
                    th_next,
                    u_next,
                    lp_next,
                    log_z_next,
                    evals_next,
                    j_props_next,
                    j_accs_next,
                    j_cross_next,
                    curr_streak_next,
                    max_streak_next,
                    gt100_steps_next,
                    failed_next,
                    diverged_next,
                    first_fail_next,
                )
                history_out = (
                    th_next,
                    log_z_next,
                    log_mu_next,
                    evals_next,
                    j_props_next,
                    j_accs_next,
                    j_cross_next,
                    max_streak_next,
                    gt100_steps_next,
                )
                return new_carry, history_out

            if T > w_len:
                init_post_carry = (
                    th_w,
                    u_w,
                    lp_w,
                    log_z_w,
                    evals_w,
                    j_props_w,
                    j_accs_w,
                    j_cross_w,
                    curr_streak_w,
                    max_streak_w,
                    gt100_steps_w,
                    failed_w,
                    diverged_w,
                    first_fail_w,
                )
                post_carry, post_hist = jax.lax.scan(
                    post_step_fn, init_post_carry, jnp.arange(w_len, T, dtype=jnp.int64)
                )
                (
                    th_final,
                    _,
                    _,
                    log_z_final,
                    evals_final,
                    j_props_final,
                    j_accs_final,
                    j_cross_final,
                    _,
                    _,
                    _,
                    failed_final,
                    diverged_final,
                    first_fail_final,
                ) = post_carry
                history = tuple(
                    jnp.concatenate([wh, ph], axis=0) for wh, ph in zip(warm_hist, post_hist)
                )
            else:
                th_final = th_w
                log_z_final = log_z_w
                evals_final = evals_w
                j_props_final = j_props_w
                j_accs_final = j_accs_w
                j_cross_final = j_cross_w
                failed_final = failed_w
                diverged_final = diverged_w
                first_fail_final = first_fail_w
                history = warm_hist

            (
                th_hist,
                log_z_hist,
                log_mu_hist,
                evals_hist,
                j_props_hist,
                j_accs_hist,
                j_cross_hist,
                max_streak_hist,
                gt100_steps_hist,
            ) = history
            final_steps = (
                jnp.full((N,), eps_f, dtype=jnp.float64)
                if kernel_type == "ghmc_meads_mix"
                else current_step_size(da_w, False)
            )
            return {
                "theta_hist": th_hist,
                "log_z_hist": log_z_hist,
                "log_mu_hist": log_mu_hist,
                "evals_hist": evals_hist,
                "jump_props_hist": j_props_hist,
                "jump_accs_hist": j_accs_hist,
                "jump_crosses_hist": j_cross_hist,
                "max_streak_hist": max_streak_hist,
                "gt100_steps_hist": gt100_steps_hist,
                "theta_final": th_final,
                "log_z_final": log_z_final,
                "evals_final": evals_final,
                "jump_props_final": j_props_final,
                "jump_accs_final": j_accs_final,
                "jump_crosses_final": j_cross_final,
                "failed": failed_final,
                "diverged": diverged_final,
                "time_to_first_failure": first_fail_final,
                "adapted_steps": final_steps,
                "meads_eps": eps_f if kernel_type == "ghmc_meads_mix" else jnp.mean(final_steps),
                "meads_gamma": gam_f,
                "meads_damping": alp_f if kernel_type == "ghmc_meads_mix" else jnp.float64(1.0 - ghmc_rho * ghmc_rho),
                "meads_rho": rho_f if kernel_type == "ghmc_meads_mix" else jnp.float64(ghmc_rho),
                "meads_diag_P": sig_f * sig_f,
            }

        def step_fn(carry, t):
            (
                th_bank,
                mom_bank,
                lp_bank,
                glp_bank,
                glphi_bank,
                log_z,
                da_state,
                cum_evals,
                cum_j_props,
                cum_j_accs,
                cum_j_cross,
                curr_streak,
                max_streak,
                gt100_steps,
                failed,
                diverged,
                first_fail_t,
            ) = carry

            step_key = jax.random.fold_in(k_steps_root, t)
            is_warmup = t < warmup_iters
            alpha_t = alpha_schedule(t)
            step_j_props = jnp.int64(0)
            step_j_accs = jnp.int64(0)
            step_j_cross = jnp.int64(0)

            if kernel_type in ("ula", "ula_loo"):
                xi_bank = jax.random.normal(
                    step_key, shape=th_bank.shape, dtype=jnp.float64
                )
                if kernel_type == "ula":
                    th_cand = ula_step_from_cached_grad(
                        th_bank, glp_bank, lp_bank, glphi_bank, log_z, ula_h, xi_bank, model
                    )
                else:
                    th_cand = wgf_leave_one_out_step_bank(
                        th_bank, glp_bank, lp_bank, glphi_bank, ula_h, xi_bank, model
                    )
                _, glp_cand = jax.vmap(model.log_prior_and_grad)(th_cand)
                lp_cand, glphi_cand = jax.vmap(model.log_phi_and_grad)(th_cand)
                mom_cand = mom_bank
                da_cand = da_state
                step_evals = jnp.int64(N)
            elif kernel_type == "mala_mix":
                p_keys = jax.random.split(step_key, N)
                th_cand, lp_cand, da_cand, ev_vec = jax.vmap(
                    lambda k, th, lp, da: efp_mala_mixture_step_single(
                        k, th, lp, log_z, da, is_warmup, p_J, model
                    )
                )(p_keys, th_bank, lp_bank, da_state)
                mom_cand = mom_bank
                glp_cand = glp_bank
                glphi_cand = glphi_bank
                step_evals = jnp.sum(ev_vec)
                is_jump_vec = ev_vec == jnp.int64(1)
                j_acc_vec = is_jump_vec & jnp.any(th_cand != th_bank, axis=-1)
                j_cross_vec = j_acc_vec & (model.in_mode_A(th_cand) != model.in_mode_A(th_bank))
                step_j_props = jnp.sum(is_jump_vec.astype(jnp.int64))
                step_j_accs = jnp.sum(j_acc_vec.astype(jnp.int64))
                step_j_cross = jnp.sum(j_cross_vec.astype(jnp.int64))
            elif kernel_type == "ghmc_mix":
                p_keys = jax.random.split(step_key, N)
                th_cand, mom_cand, lp_cand, da_cand, ev_vec = jax.vmap(
                    lambda k, th, mom, lp, da: efp_ghmc_mixture_step_single(
                        k,
                        th,
                        mom,
                        lp,
                        log_z,
                        da,
                        is_warmup,
                        p_J,
                        model,
                        L_f=ghmc_L_f,
                        rho=ghmc_rho,
                    )
                )(p_keys, th_bank, mom_bank, lp_bank, da_state)
                glp_cand = glp_bank
                glphi_cand = glphi_bank
                step_evals = jnp.sum(ev_vec)
                is_jump_vec = ev_vec == jnp.int64(1)
                j_acc_vec = is_jump_vec & jnp.any(th_cand != th_bank, axis=-1)
                j_cross_vec = j_acc_vec & (model.in_mode_A(th_cand) != model.in_mode_A(th_bank))
                step_j_props = jnp.sum(is_jump_vec.astype(jnp.int64))
                step_j_accs = jnp.sum(j_acc_vec.astype(jnp.int64))
                step_j_cross = jnp.sum(j_cross_vec.astype(jnp.int64))
            elif kernel_type == "poisson_gibbs":
                p_keys = jax.random.split(step_key, N)
                th_cand, lp_cand, ev_vec = jax.vmap(
                    lambda k, th, lp: poisson_gibbs_step_single(
                        k, th, lp, log_z, model, semi_conjugate=semi_conjugate
                    )
                )(p_keys, th_bank, lp_bank)
                mom_cand = mom_bank
                da_cand = da_state
                glp_cand = glp_bank
                glphi_cand = glphi_bank
                step_evals = jnp.sum(ev_vec)
            elif kernel_type == "hold_refresh":
                if hold_refresh_grid is None:
                    raise ValueError("hold_refresh requires hold_refresh_grid")
                grid_hr, lprior_hr, lphi_hr = hold_refresh_grid
                p_keys = jax.random.split(step_key, N)
                th_cand, lp_cand = jax.vmap(
                    lambda k, th, lp: hold_refresh_step_1d_single(
                        k, th, lp, log_z, grid_hr, lprior_hr, lphi_hr, model
                    )
                )(p_keys, th_bank, lp_bank)
                mom_cand = mom_bank
                da_cand = da_state
                glp_cand = glp_bank
                glphi_cand = glphi_bank
                step_evals = jnp.int64(N)
            else:
                raise ValueError(f"Unknown kernel_type: {kernel_type}")

            log_mu_cand = bank_log_mu_hat(lp_cand)
            log_z_cand = recursion_update_log_z(log_z, log_mu_cand, alpha_t)

            nonfin_now, div_now = check_bank_divergence(th_cand, log_z_cand, model)
            newly_failed = (~failed) & (nonfin_now | div_now)
            failed_next = failed | nonfin_now | div_now
            diverged_next = diverged | div_now
            first_fail_next = jnp.where(newly_failed, t + 1, first_fail_t)

            th_next = jnp.where(failed_next, th_bank, th_cand)
            mom_next = jnp.where(failed_next, mom_bank, mom_cand)
            lp_next = jnp.where(failed_next, lp_bank, lp_cand)
            glp_next = jnp.where(failed_next, glp_bank, glp_cand)
            glphi_next = jnp.where(failed_next, glphi_bank, glphi_cand)
            log_z_next = jnp.where(failed_next, log_z, log_z_cand)
            log_mu_next = jnp.where(failed_next, bank_log_mu_hat(lp_bank), log_mu_cand)
            evals_next = cum_evals + step_evals
            j_props_next = jnp.where(failed_next, cum_j_props, cum_j_props + step_j_props)
            j_accs_next = jnp.where(failed_next, cum_j_accs, cum_j_accs + step_j_accs)
            j_cross_next = jnp.where(failed_next, cum_j_cross, cum_j_cross + step_j_cross)

            unchanged_j = jnp.all(th_next == th_bank, axis=-1)
            curr_streak_next = jnp.where(unchanged_j, curr_streak + 1, jnp.int64(0))
            max_streak_next = jnp.maximum(max_streak, jnp.max(curr_streak_next))
            added_gt100 = jnp.sum(
                jnp.where(
                    curr_streak_next == 101,
                    jnp.int64(101),
                    jnp.where(curr_streak_next > 101, jnp.int64(1), jnp.int64(0)),
                )
            )
            gt100_steps_next = gt100_steps + added_gt100

            new_carry = (
                th_next,
                mom_next,
                lp_next,
                glp_next,
                glphi_next,
                log_z_next,
                da_cand,
                evals_next,
                j_props_next,
                j_accs_next,
                j_cross_next,
                curr_streak_next,
                max_streak_next,
                gt100_steps_next,
                failed_next,
                diverged_next,
                first_fail_next,
            )
            history_out = (
                th_next,
                log_z_next,
                log_mu_next,
                evals_next,
                j_props_next,
                j_accs_next,
                j_cross_next,
                max_streak_next,
                gt100_steps_next,
            )
            return new_carry, history_out

        init_carry = (
            theta_0,
            p_0,
            log_phi_0_u,
            grad_lp_0,
            grad_lphi_0,
            log_z_0,
            da_0,
            jnp.asarray(init_evals, dtype=jnp.int64),
            jnp.int64(0),
            jnp.int64(0),
            jnp.int64(0),
            jnp.zeros((N,), dtype=jnp.int64),
            jnp.int64(0),
            jnp.int64(0),
            jnp.bool_(False),
            jnp.bool_(False),
            jnp.int64(0),
        )
        final_carry, history = jax.lax.scan(
            step_fn, init_carry, jnp.arange(T, dtype=jnp.int64)
        )
        (
            th_final,
            _,
            _,
            _,
            _,
            log_z_final,
            da_final,
            evals_final,
            j_props_final,
            j_accs_final,
            j_cross_final,
            _,
            _,
            _,
            failed_final,
            diverged_final,
            first_fail_final,
        ) = final_carry
        (
            th_hist,
            log_z_hist,
            log_mu_hist,
            evals_hist,
            j_props_hist,
            j_accs_hist,
            j_cross_hist,
            max_streak_hist,
            gt100_steps_hist,
        ) = history
        final_steps = current_step_size(da_final, False)
        return {
            "theta_hist": th_hist,       # (T, N, d)
            "log_z_hist": log_z_hist,    # (T, n)
            "log_mu_hist": log_mu_hist,  # (T, n)
            "evals_hist": evals_hist,    # (T,)
            "jump_props_hist": j_props_hist,     # (T,)
            "jump_accs_hist": j_accs_hist,       # (T,)
            "jump_crosses_hist": j_cross_hist,   # (T,)
            "max_streak_hist": max_streak_hist,  # (T,)
            "gt100_steps_hist": gt100_steps_hist,  # (T,)
            "theta_final": th_final,
            "log_z_final": log_z_final,
            "evals_final": evals_final,
            "jump_props_final": j_props_final,
            "jump_accs_final": j_accs_final,
            "jump_crosses_final": j_cross_final,
            "failed": failed_final,
            "diverged": diverged_final,
            "time_to_first_failure": first_fail_final,
            "adapted_steps": final_steps,
            "meads_eps": jnp.mean(final_steps),
            "meads_gamma": jnp.float64(float("nan")),
            "meads_damping": jnp.float64(float("nan")),
            "meads_rho": jnp.float64(ghmc_rho if kernel_type == "ghmc_mix" else float("nan")),
            "meads_diag_P": model.P_diag,
        }

    compiled = jax.jit(core_fn)
    _SCAN_CACHE[cache_key] = compiled
    return compiled


def make_recursion_scan_fn(
    model,
    N: int,
    T: int,
    kernel_type: str,
    gain_type: str = "efp",
    gain_a: float = 2.0,
    gain_b: float = 20.0,
    const_alpha: float = 1.0,
    p_J: float = 0.2,
    ula_h: float = 0.01,
    init_step: float = 0.1,
    warmup_iters: int = 1000,
    ghmc_L_f: int = 5,
    ghmc_rho: float = 0.9,
    semi_conjugate: bool = False,
    hold_refresh_grid: Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray] | None = None,
):
    """Build a JIT-compiled scan runner for the generic recursion (R):
        theta_{t+1} ~ P_{z_t}(theta_t, .),
        z_{t+1} = (1 - alpha_t) z_t + alpha_t hat_mu(theta_{t+1}).
    Shared by EFP, EFP-ULA, and WGF (MATH_BLUEPRINT.md §0 item 4, §1.5).
    """
    compiled_core = _get_compiled_recursion_core(
        model=model,
        N=N,
        T=T,
        kernel_type=kernel_type,
        gain_type=gain_type,
        warmup_iters=warmup_iters,
        ghmc_L_f=ghmc_L_f,
        ghmc_rho=ghmc_rho,
        semi_conjugate=semi_conjugate,
        hold_refresh_grid=hold_refresh_grid,
    )
    ga = jnp.float64(gain_a)
    gb = jnp.float64(gain_b)
    ca = jnp.float64(const_alpha)
    pj = jnp.float64(p_J)
    uh = jnp.float64(ula_h)
    istep = jnp.float64(init_step)

    def run_single_seed(
        theta_0: jnp.ndarray,
        log_phi_0: jnp.ndarray,
        log_z_0: jnp.ndarray,
        k_loop: jax.Array,
        init_evals: int,
    ):
        return compiled_core(
            theta_0,
            log_phi_0,
            log_z_0,
            k_loop,
            jnp.int64(init_evals),
            ga,
            gb,
            ca,
            pj,
            uh,
            istep,
        )

    return run_single_seed


# ---------------------------------------------------------------------------
# Method 4: McLatchie et al. 2026 (Blocked Gibbs and Joint HMC on Theta^N)
# ---------------------------------------------------------------------------

def make_mc2026_scan_fn(
    model,
    N: int,
    T: int,
    sampler_type: str,
    alpha: int = 1,
    hmc_L_f: int = 10,
    init_step: float = 0.05,
    warmup_iters: int = 1000,
    with_single_jump: bool = False,
    semi_conjugate: bool = False,
    joint_da: bool = False,
    target_accept: float = 0.75,
):
    """Build a JIT-compiled scan runner for McLatchie et al. 2026 on Theta^N (MATH_BLUEPRINT.md §5):
    sampler_type: 'blocked_gibbs', 'hmc', or 'hmc_meads' (with optional joint dual averaging `joint_da` for large N).
    """
    cache_key = (
        "mc2026",
        id(model),
        N,
        T,
        sampler_type,
        alpha,
        hmc_L_f,
        init_step,
        warmup_iters,
        with_single_jump,
        semi_conjugate,
        joint_da,
        target_accept,
    )
    if cache_key in _SCAN_CACHE:
        return _SCAN_CACHE[cache_key]

    def run_single_seed(
        theta_0: jnp.ndarray,
        k_loop: jax.Array,
    ):
        d_dim = theta_0.shape[1]
        if sampler_type == "hmc_meads":
            # 128 particle chains in R^d -> K_banks = max(1, 128 // N) coupled banks on Theta^N
            K_banks = max(1, (128 + N - 1) // N)
            n_aux_banks = K_banks - 1
            k_mom_init, k_steps_root = jax.random.split(k_loop)
            u_bank_0 = jax.random.normal(k_mom_init, shape=theta_0.shape, dtype=jnp.float64)
            U_0, gU_0, lp_0, lmu_0 = energy_and_grad_U_N(theta_0, model)
            init_evals = jnp.int64(N)
            da_init_step = 0.20 * ((float(max(N, 64)) / 64.0) ** (-0.25)) if joint_da else init_step
            da_0 = init_dual_averaging(da_init_step)

            if n_aux_banks > 0:
                th_aux_0 = jnp.broadcast_to(theta_0[None, :, :], (n_aux_banks, N, d_dim)).copy()
                u_aux_0 = jax.random.normal(
                    jax.random.fold_in(k_mom_init, 888888),
                    shape=(n_aux_banks, N, d_dim),
                    dtype=jnp.float64,
                )
                U_aux_0 = jnp.broadcast_to(U_0[None], (n_aux_banks,)).copy()
                gU_aux_0 = jnp.broadcast_to(gU_0[None, :, :], (n_aux_banks, N, d_dim)).copy()
                lp_aux_0 = jnp.broadcast_to(lp_0[None, :, :], (n_aux_banks, N, model.n)).copy()
                lmu_aux_0 = jnp.broadcast_to(lmu_0[None, :], (n_aux_banks, model.n)).copy()
            else:
                th_aux_0 = jnp.zeros((0, N, d_dim), dtype=jnp.float64)
                u_aux_0 = jnp.zeros((0, N, d_dim), dtype=jnp.float64)
                U_aux_0 = jnp.zeros((0,), dtype=jnp.float64)
                gU_aux_0 = jnp.zeros((0, N, d_dim), dtype=jnp.float64)
                lp_aux_0 = jnp.zeros((0, N, model.n), dtype=jnp.float64)
                lmu_aux_0 = jnp.zeros((0, model.n), dtype=jnp.float64)

            def warmup_mc_step(carry, t):
                (
                    th_bank,
                    u_bank,
                    U_curr,
                    gU_curr,
                    lp_curr,
                    lmu_curr,
                    th_aux,
                    u_aux,
                    U_aux,
                    gU_aux,
                    lp_aux,
                    lmu_aux,
                    da_state,
                    meads_eps,
                    meads_gamma,
                    meads_alpha,
                    meads_rho,
                    meads_sigma,
                    cum_evals,
                    cum_accs,
                    curr_streak,
                    max_streak,
                    gt100_steps,
                    failed,
                    diverged,
                    first_fail_t,
                ) = carry

                th_all = jnp.concatenate([th_bank[None, :, :], th_aux], axis=0).reshape(-1, d_dim)
                # Force is -grad_U
                g_all = (-jnp.concatenate([gU_curr[None, :, :], gU_aux], axis=0)).reshape(-1, d_dim)
                eps_m, gam_m, alp_m, rho_m, sig_m = meads_determine_parameters(
                    th_all, g_all, t + 1
                )
                eps_use = current_step_size(da_state, True) if joint_da else eps_m

                step_key = jax.random.fold_in(k_loop, t)
                k_hmc, k_jmp = jax.random.split(step_key)
                th_cand, u_cand, U_cand, gU_cand, lp_cand, lmu_cand, acc_p, ev = hmc_theta_N_meads_step(
                    k_hmc,
                    th_bank,
                    u_bank,
                    U_curr,
                    gU_curr,
                    lp_curr,
                    lmu_curr,
                    eps_use,
                    rho_m,
                    sig_m,
                    model,
                    L_f=hmc_L_f,
                )
                da_next = update_dual_averaging(
                    da_state, acc_p, target_accept=target_accept, active=jnp.bool_(joint_da)
                )
                step_evals = ev
                if with_single_jump:
                    th_cand, U_cand, gU_cand, lp_cand, lmu_cand, ev_j = theta_N_single_particle_jump(
                        k_jmp, th_cand, U_cand, gU_cand, lp_cand, lmu_cand, model
                    )
                    step_evals = step_evals + ev_j

                if n_aux_banks > 0:
                    aux_keys = jax.random.split(jax.random.fold_in(step_key, 999999), n_aux_banks)
                    (
                        th_aux_cand,
                        u_aux_cand,
                        U_aux_cand,
                        gU_aux_cand,
                        lp_aux_cand,
                        lmu_aux_cand,
                        _,
                        _,
                    ) = jax.vmap(
                        lambda k, th_a, u_a, U_a, gU_a, lp_a, lmu_a: hmc_theta_N_meads_step(
                            k, th_a, u_a, U_a, gU_a, lp_a, lmu_a, eps_use, rho_m, sig_m, model, L_f=hmc_L_f
                        )
                    )(aux_keys, th_aux, u_aux, U_aux, gU_aux, lp_aux, lmu_aux)
                else:
                    th_aux_cand, u_aux_cand, U_aux_cand, gU_aux_cand, lp_aux_cand, lmu_aux_cand = (
                        th_aux,
                        u_aux,
                        U_aux,
                        gU_aux,
                        lp_aux,
                        lmu_aux,
                    )

                nonfin_now, div_now = check_bank_divergence(th_cand, lmu_cand, model)
                newly_failed = (~failed) & (nonfin_now | div_now)
                failed_next = failed | nonfin_now | div_now
                diverged_next = diverged | div_now
                first_fail_next = jnp.where(newly_failed, t + 1, first_fail_t)

                th_next = jnp.where(failed_next, th_bank, th_cand)
                u_next = jnp.where(failed_next, u_bank, u_cand)
                U_next = jnp.where(failed_next, U_curr, U_cand)
                gU_next = jnp.where(failed_next, gU_curr, gU_cand)
                lp_next = jnp.where(failed_next, lp_curr, lp_cand)
                lmu_next = jnp.where(failed_next, lmu_curr, lmu_cand)
                th_aux_next = jnp.where(failed_next, th_aux, th_aux_cand)
                u_aux_next = jnp.where(failed_next, u_aux, u_aux_cand)
                U_aux_next = jnp.where(failed_next, U_aux, U_aux_cand)
                gU_aux_next = jnp.where(failed_next, gU_aux, gU_aux_cand)
                lp_aux_next = jnp.where(failed_next, lp_aux, lp_aux_cand)
                lmu_aux_next = jnp.where(failed_next, lmu_aux, lmu_aux_cand)
                evals_next = cum_evals + step_evals

                unchanged_j = jnp.all(th_next == th_bank, axis=-1)
                accepted_joint = jnp.any(~unchanged_j)
                accs_next = cum_accs + jnp.where(accepted_joint, jnp.int64(1), jnp.int64(0))
                curr_streak_next = jnp.where(unchanged_j, curr_streak + 1, jnp.int64(0))
                max_streak_next = jnp.maximum(max_streak, jnp.max(curr_streak_next))
                added_gt100 = jnp.sum(
                    jnp.where(
                        curr_streak_next == 101,
                        jnp.int64(101),
                        jnp.where(curr_streak_next > 101, jnp.int64(1), jnp.int64(0)),
                    )
                )
                gt100_steps_next = gt100_steps + added_gt100
                eps_out = current_step_size(da_next, False) if joint_da else eps_m

                new_carry = (
                    th_next,
                    u_next,
                    U_next,
                    gU_next,
                    lp_next,
                    lmu_next,
                    th_aux_next,
                    u_aux_next,
                    U_aux_next,
                    gU_aux_next,
                    lp_aux_next,
                    lmu_aux_next,
                    da_next,
                    eps_out,
                    gam_m,
                    alp_m,
                    rho_m,
                    sig_m,
                    evals_next,
                    accs_next,
                    curr_streak_next,
                    max_streak_next,
                    gt100_steps_next,
                    failed_next,
                    diverged_next,
                    first_fail_next,
                )
                history_out = (th_next, lmu_next, evals_next, accs_next, max_streak_next, gt100_steps_next)
                return new_carry, history_out

            w_len = min(warmup_iters, T)
            init_warm_c = (
                theta_0,
                u_bank_0,
                U_0,
                gU_0,
                lp_0,
                lmu_0,
                th_aux_0,
                u_aux_0,
                U_aux_0,
                gU_aux_0,
                lp_aux_0,
                lmu_aux_0,
                da_0,
                jnp.float64(da_init_step),
                jnp.float64(1.0),
                jnp.float64(0.1),
                jnp.float64(0.9),
                jnp.ones((d_dim,), dtype=jnp.float64),
                init_evals,
                jnp.int64(0),
                jnp.zeros((N,), dtype=jnp.int64),
                jnp.int64(0),
                jnp.int64(0),
                jnp.bool_(False),
                jnp.bool_(False),
                jnp.int64(0),
            )
            warm_c, warm_h = jax.lax.scan(
                warmup_mc_step, init_warm_c, jnp.arange(w_len, dtype=jnp.int64)
            )
            (
                th_w,
                u_w,
                U_w,
                gU_w,
                lp_w,
                lmu_w,
                _,
                _,
                _,
                _,
                _,
                _,
                da_w,
                eps_f,
                gam_f,
                alp_f,
                rho_f,
                sig_f,
                evals_w,
                accs_w,
                curr_streak_w,
                max_streak_w,
                gt100_steps_w,
                failed_w,
                diverged_w,
                first_fail_w,
            ) = warm_c

            def post_mc_step(carry, t):
                (
                    th_bank,
                    u_bank,
                    U_curr,
                    gU_curr,
                    lp_curr,
                    lmu_curr,
                    cum_evals,
                    cum_accs,
                    curr_streak,
                    max_streak,
                    gt100_steps,
                    failed,
                    diverged,
                    first_fail_t,
                ) = carry

                step_key = jax.random.fold_in(k_loop, t)
                k_hmc, k_jmp = jax.random.split(step_key)
                th_cand, u_cand, U_cand, gU_cand, lp_cand, lmu_cand, _, ev = hmc_theta_N_meads_step(
                    k_hmc,
                    th_bank,
                    u_bank,
                    U_curr,
                    gU_curr,
                    lp_curr,
                    lmu_curr,
                    eps_f,
                    rho_f,
                    sig_f,
                    model,
                    L_f=hmc_L_f,
                )
                step_evals = ev
                if with_single_jump:
                    th_cand, U_cand, gU_cand, lp_cand, lmu_cand, ev_j = theta_N_single_particle_jump(
                        k_jmp, th_cand, U_cand, gU_cand, lp_cand, lmu_cand, model
                    )
                    step_evals = step_evals + ev_j

                nonfin_now, div_now = check_bank_divergence(th_cand, lmu_cand, model)
                newly_failed = (~failed) & (nonfin_now | div_now)
                failed_next = failed | nonfin_now | div_now
                diverged_next = diverged | div_now
                first_fail_next = jnp.where(newly_failed, t + 1, first_fail_t)

                th_next = jnp.where(failed_next, th_bank, th_cand)
                u_next = jnp.where(failed_next, u_bank, u_cand)
                U_next = jnp.where(failed_next, U_curr, U_cand)
                gU_next = jnp.where(failed_next, gU_curr, gU_cand)
                lp_next = jnp.where(failed_next, lp_curr, lp_cand)
                lmu_next = jnp.where(failed_next, lmu_curr, lmu_cand)
                evals_next = cum_evals + step_evals

                unchanged_j = jnp.all(th_next == th_bank, axis=-1)
                accepted_joint = jnp.any(~unchanged_j)
                accs_next = cum_accs + jnp.where(accepted_joint, jnp.int64(1), jnp.int64(0))
                curr_streak_next = jnp.where(unchanged_j, curr_streak + 1, jnp.int64(0))
                max_streak_next = jnp.maximum(max_streak, jnp.max(curr_streak_next))
                added_gt100 = jnp.sum(
                    jnp.where(
                        curr_streak_next == 101,
                        jnp.int64(101),
                        jnp.where(curr_streak_next > 101, jnp.int64(1), jnp.int64(0)),
                    )
                )
                gt100_steps_next = gt100_steps + added_gt100

                new_carry = (
                    th_next,
                    u_next,
                    U_next,
                    gU_next,
                    lp_next,
                    lmu_next,
                    evals_next,
                    accs_next,
                    curr_streak_next,
                    max_streak_next,
                    gt100_steps_next,
                    failed_next,
                    diverged_next,
                    first_fail_next,
                )
                history_out = (th_next, lmu_next, evals_next, accs_next, max_streak_next, gt100_steps_next)
                return new_carry, history_out

            if T > w_len:
                init_post_c = (
                    th_w,
                    u_w,
                    U_w,
                    gU_w,
                    lp_w,
                    lmu_w,
                    evals_w,
                    accs_w,
                    curr_streak_w,
                    max_streak_w,
                    gt100_steps_w,
                    failed_w,
                    diverged_w,
                    first_fail_w,
                )
                post_c, post_h = jax.lax.scan(
                    post_mc_step, init_post_c, jnp.arange(w_len, T, dtype=jnp.int64)
                )
                (
                    th_final,
                    _,
                    _,
                    _,
                    _,
                    lmu_final,
                    evals_final,
                    accs_final,
                    _,
                    _,
                    _,
                    failed_final,
                    diverged_final,
                    first_fail_final,
                ) = post_c
                history = tuple(
                    jnp.concatenate([wh, ph], axis=0) for wh, ph in zip(warm_h, post_h)
                )
            else:
                th_final = th_w
                lmu_final = lmu_w
                evals_final = evals_w
                accs_final = accs_w
                failed_final = failed_w
                diverged_final = diverged_w
                first_fail_final = first_fail_w
                history = warm_h

            th_hist, lmu_hist, evals_hist, accs_hist, max_streak_hist, gt100_steps_hist = history
            return {
                "theta_hist": th_hist,
                "log_mu_hist": lmu_hist,
                "evals_hist": evals_hist,
                "hmc_accs_hist": accs_hist,
                "max_streak_hist": max_streak_hist,
                "gt100_steps_hist": gt100_steps_hist,
                "theta_final": th_final,
                "log_z_final": lmu_final,
                "evals_final": evals_final,
                "failed": failed_final,
                "diverged": diverged_final,
                "time_to_first_failure": first_fail_final,
                "adapted_steps": eps_f,
                "meads_eps": eps_f,
                "meads_gamma": gam_f,
                "meads_damping": alp_f,
                "meads_rho": rho_f,
                "meads_diag_P": sig_f * sig_f,
            }

        if sampler_type == "mwg":
            da_0 = jax.vmap(init_dual_averaging)(jnp.full((N,), init_step, dtype=jnp.float64))
        else:
            da_0 = init_dual_averaging(init_step)
        if sampler_type == "hmc":
            U_0, gU_0, lp_0, lmu_0 = energy_and_grad_U_N(theta_0, model)
            init_evals = jnp.int64(N)
        else:
            U_0 = jnp.zeros((), dtype=jnp.float64)
            gU_0 = jnp.zeros_like(theta_0)
            lp_0 = jax.vmap(model.log_phi)(theta_0)
            lmu_0 = bank_log_mu_hat(lp_0)
            init_evals = jnp.int64(0)

        def step_fn(carry, t):
            (
                th_bank,
                U_curr,
                gU_curr,
                lp_curr,
                lmu_curr,
                da_state,
                cum_evals,
                curr_streak,
                max_streak,
                gt100_steps,
                failed,
                diverged,
                first_fail_t,
            ) = carry

            step_key = jax.random.fold_in(k_loop, t)
            is_warmup = t < warmup_iters

            if sampler_type == "blocked_gibbs":
                th_cand, _, _, ev = blocked_gibbs_sweep(
                    step_key, th_bank, alpha=alpha, model=model, semi_conjugate=semi_conjugate
                )
                lp_cand = jax.vmap(model.log_phi)(th_cand)
                lmu_cand = bank_log_mu_hat(lp_cand)
                U_cand = U_curr
                gU_cand = gU_curr
                da_cand = da_state
                step_evals = ev
            elif sampler_type == "mwg":
                th_cand, lp_cand, da_cand, ev = mwg_with_counts_sweep(
                    step_key, th_bank, da_state, is_warmup, alpha=alpha, model=model
                )
                lmu_cand = bank_log_mu_hat(lp_cand)
                U_cand = U_curr
                gU_cand = gU_curr
                step_evals = ev
            elif sampler_type == "hmc":
                k_hmc, k_jmp = jax.random.split(step_key)
                eps = current_step_size(da_state, is_warmup)
                th_cand, U_cand, gU_cand, lp_cand, lmu_cand, acc_p, ev = hmc_theta_N_step(
                    k_hmc,
                    th_bank,
                    U_curr,
                    gU_curr,
                    lp_curr,
                    lmu_curr,
                    eps,
                    model,
                    L_f=hmc_L_f,
                )
                da_cand = update_dual_averaging(
                    da_state, acc_p, target_accept=0.8, active=is_warmup
                )
                step_evals = ev
                if with_single_jump:
                    th_cand, U_cand, gU_cand, lp_cand, lmu_cand, ev_j = theta_N_single_particle_jump(
                        k_jmp, th_cand, U_cand, gU_cand, lp_cand, lmu_cand, model
                    )
                    step_evals = step_evals + ev_j
            else:
                raise ValueError(f"Unknown sampler_type: {sampler_type}")

            nonfin_now, div_now = check_bank_divergence(th_cand, lmu_cand, model)
            newly_failed = (~failed) & (nonfin_now | div_now)
            failed_next = failed | nonfin_now | div_now
            diverged_next = diverged | div_now
            first_fail_next = jnp.where(newly_failed, t + 1, first_fail_t)

            th_next = jnp.where(failed_next, th_bank, th_cand)
            U_next = jnp.where(failed_next, U_curr, U_cand)
            gU_next = jnp.where(failed_next, gU_curr, gU_cand)
            lp_next = jnp.where(failed_next, lp_curr, lp_cand)
            lmu_next = jnp.where(failed_next, lmu_curr, lmu_cand)
            evals_next = cum_evals + step_evals

            unchanged_j = jnp.all(th_next == th_bank, axis=-1)
            curr_streak_next = jnp.where(unchanged_j, curr_streak + 1, jnp.int64(0))
            max_streak_next = jnp.maximum(max_streak, jnp.max(curr_streak_next))
            added_gt100 = jnp.sum(
                jnp.where(
                    curr_streak_next == 101,
                    jnp.int64(101),
                    jnp.where(curr_streak_next > 101, jnp.int64(1), jnp.int64(0)),
                )
            )
            gt100_steps_next = gt100_steps + added_gt100

            new_carry = (
                th_next,
                U_next,
                gU_next,
                lp_next,
                lmu_next,
                da_cand,
                evals_next,
                curr_streak_next,
                max_streak_next,
                gt100_steps_next,
                failed_next,
                diverged_next,
                first_fail_next,
            )
            history_out = (th_next, lmu_next, evals_next, max_streak_next, gt100_steps_next)
            return new_carry, history_out

        init_carry = (
            theta_0,
            U_0,
            gU_0,
            lp_0,
            lmu_0,
            da_0,
            init_evals,
            jnp.zeros((N,), dtype=jnp.int64),
            jnp.int64(0),
            jnp.int64(0),
            jnp.bool_(False),
            jnp.bool_(False),
            jnp.int64(0),
        )
        final_carry, history = jax.lax.scan(
            step_fn, init_carry, jnp.arange(T, dtype=jnp.int64)
        )
        (
            th_final,
            _,
            _,
            _,
            lmu_final,
            da_final,
            evals_final,
            _,
            _,
            _,
            failed_final,
            diverged_final,
            first_fail_final,
        ) = final_carry
        th_hist, lmu_hist, evals_hist, max_streak_hist, gt100_steps_hist = history
        ad_steps = current_step_size(da_final, False)
        return {
            "theta_hist": th_hist,       # (T, N, d)
            "log_mu_hist": lmu_hist,     # (T, n)
            "evals_hist": evals_hist,    # (T,)
            "max_streak_hist": max_streak_hist,  # (T,)
            "gt100_steps_hist": gt100_steps_hist,  # (T,)
            "theta_final": th_final,
            "log_z_final": lmu_final,
            "evals_final": evals_final,
            "failed": failed_final,
            "diverged": diverged_final,
            "time_to_first_failure": first_fail_final,
            "adapted_steps": ad_steps,
            "meads_eps": jnp.mean(ad_steps),
            "meads_gamma": jnp.float64(float("nan")),
            "meads_damping": jnp.float64(float("nan")),
            "meads_rho": jnp.float64(float("nan")),
            "meads_diag_P": model.P_diag,
        }

    compiled = jax.jit(run_single_seed)
    _SCAN_CACHE[cache_key] = compiled
    return compiled


# ---------------------------------------------------------------------------
# Section 2.9: Evaluation sampler at frozen z
# ---------------------------------------------------------------------------

def make_evaluation_sampler_fn(
    model,
    kernel_type: str = "mala_mix",
    K_ev: int = 8,
    B_ev: int = 1000,
    M_ev: int = 2000,
    p_J: float = 0.2,
    init_step: float = 0.1,
    ghmc_L_f: int = 5,
    ghmc_rho: float = 0.9,
):
    """Build a JIT-compiled evaluation sampler running K_ev dispersed chains started from g
    at frozen log_z (MATH_BLUEPRINT.md §2.9).
    Returns retained draws of shape (K_ev, M_ev, d), their log_Phi of shape (K_ev, M_ev, n),
    and total full-data evaluations.
    """
    cache_key = ("eval_sampler", id(model), kernel_type, K_ev, B_ev, M_ev, p_J, init_step, ghmc_L_f, ghmc_rho)
    if cache_key in _SCAN_CACHE:
        return _SCAN_CACHE[cache_key]

    total_steps = B_ev + M_ev

    def run_single_chain(key: jax.Array, log_z: jnp.ndarray):
        k_init, k_mom, k_loop = jax.random.split(key, 3)
        th_0 = model.sample_g(k_init)
        lp_0 = model.log_phi(th_0)
        p_0 = jax.random.normal(k_mom, shape=th_0.shape, dtype=jnp.float64) * model.P_inv_sqrt
        da_0 = init_dual_averaging(init_step)

        def step_fn(carry, t):
            th, mom, lp, da, ev_sum = carry
            step_key = jax.random.fold_in(k_loop, t)
            is_warmup = t < B_ev
            if kernel_type == "mala_mix":
                th_n, lp_n, da_n, ev = efp_mala_mixture_step_single(
                    step_key, th, lp, log_z, da, is_warmup, p_J, model
                )
                mom_n = mom
            elif kernel_type == "ghmc_mix":
                th_n, mom_n, lp_n, da_n, ev = efp_ghmc_mixture_step_single(
                    step_key, th, mom, lp, log_z, da, is_warmup, p_J, model,
                    L_f=ghmc_L_f, rho=ghmc_rho
                )
            else:
                raise ValueError(f"Unsupported evaluation kernel: {kernel_type}")
            return (th_n, mom_n, lp_n, da_n, ev_sum + ev), (th_n, lp_n)

        init_carry = (th_0, p_0, lp_0, da_0, jnp.int64(1))
        (_, _, _, _, total_ev), (th_all, lp_all) = jax.lax.scan(
            step_fn, init_carry, jnp.arange(total_steps, dtype=jnp.int64)
        )
        return th_all[B_ev:], lp_all[B_ev:], total_ev

    @jax.jit
    def run_chains(key: jax.Array, log_z: jnp.ndarray):
        chain_keys = jax.random.split(key, K_ev)
        draws, log_phis, evals = jax.vmap(run_single_chain, in_axes=(0, None))(chain_keys, log_z)
        return draws, log_phis, jnp.sum(evals)

    _SCAN_CACHE[cache_key] = run_chains
    return run_chains
