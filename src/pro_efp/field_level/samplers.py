"""Preconditioned MCMC samplers (pHMC, BlackJAX NUTS, MAMS, MCLMC) for B1, B2, and frozen PrO (§5.2, §5.6).

All samplers share the exact same unconstrained potential E(q) and Fourier--Kaiser + global
diagonal mass matrix M_kin (via explicit mass-matrix operations in pHMC and via the exact
constant linear whitening bijection w -> q = M_kin^{-1/2} w in BlackJAX NUTS/MAMS/MCLMC).
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
import math
import time
from typing import Any, Callable, Dict, NamedTuple, Optional, Tuple

import blackjax
from blackjax.mcmc.integrators import isokinetic_mclachlan
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np

from pro_efp.field_level.jax_setup import get_gpu_memory_stats_mb
from pro_efp.field_level.metrics import StreamingFieldEvaluator, compute_chain_rhat_ess
from pro_efp.field_level.model import (
    FieldLevelModelBundle,
    KaiserPrecond,
    ParamState,
    SyntheticDataset,
    apply_inv_mass,
    kinetic_energy_f64,
    q_to_whiten,
    sample_momentum_with_ke,
    update_precond_global_mass,
    whiten_to_q,
)


# ---------------------------------------------------------------------------
# Nesterov Dual Averaging (Hoffman & Gelman 2014)
# ---------------------------------------------------------------------------


class DualAvgState(NamedTuple):
    log_eps: jnp.ndarray
    log_eps_bar: jnp.ndarray
    h_bar: jnp.ndarray
    step: jnp.ndarray
    mu: jnp.ndarray


def init_dual_avg(eps_init: float) -> DualAvgState:
    le = jnp.float64(math.log(max(float(eps_init), 1.0e-6)))
    return DualAvgState(
        log_eps=le,
        log_eps_bar=le,
        h_bar=jnp.float64(0.0),
        step=jnp.int64(0),
        mu=jnp.float64(math.log(10.0 * max(float(eps_init), 1.0e-6))),
    )


def update_dual_avg(
    da: DualAvgState,
    accept_prob: jnp.ndarray,
    target_accept: float = 0.70,
    gamma: float = 0.05,
    t0: float = 10.0,
    kappa: float = 0.75,
) -> DualAvgState:
    m = da.step + jnp.int64(1)
    mf = m.astype(jnp.float64)
    w = 1.0 / (mf + t0)
    acc_safe = jnp.where(jnp.isfinite(accept_prob), jnp.clip(accept_prob, 0.0, 1.0), 0.0)
    h_bar = (1.0 - w) * da.h_bar + w * (float(target_accept) - acc_safe)
    log_eps = da.mu - (jnp.sqrt(mf) / gamma) * h_bar
    log_eps = jnp.clip(log_eps, math.log(1.0e-5), math.log(2.0))
    m_pow = jnp.power(mf, -kappa)
    log_eps_bar = m_pow * log_eps + (1.0 - m_pow) * da.log_eps_bar
    return DualAvgState(
        log_eps=log_eps,
        log_eps_bar=log_eps_bar,
        h_bar=h_bar,
        step=m,
        mu=da.mu,
    )


# ---------------------------------------------------------------------------
# Fixed-Target Preconditioned HMC (pHMC) with Cached (E, grad)
# ---------------------------------------------------------------------------


class PHMCChainState(NamedTuple):
    q: ParamState
    energy: jnp.ndarray  # float64 scalar
    grad: ParamState     # dE/du_glob (float64), dE/dxi (float32)


def _make_phmc_step_single(
    vg_fn: Callable[[ParamState], Tuple[jnp.ndarray, ParamState]],
    precond: KaiserPrecond,
    M: int,
    l_lf: int,
):
    """Build single-chain fixed-target pHMC kernel (costs exactly L_lf vg calls per step)."""

    def step_one(
        ch: PHMCChainState,
        key: jax.Array,
        eps: jnp.ndarray,
    ) -> Tuple[PHMCChainState, jnp.ndarray]:
        k_mom, k_acc = jr.split(key)
        p0, k0 = sample_momentum_with_ke(k_mom, precond, M)
        h0 = ch.energy + k0

        eps64 = eps.astype(jnp.float64)
        eps32 = eps.astype(jnp.float32)
        half_eps64 = 0.5 * eps64
        half_eps32 = jnp.float32(0.5) * eps32

        # Initial half-step momentum kick
        p_g = p0.u_glob - half_eps64 * ch.grad.u_glob
        p_x = p0.xi - half_eps32 * ch.grad.xi.astype(jnp.float32)
        q_cur = ch.q

        def lf_body(carry, step_idx):
            q_c, pg_c, px_c = carry
            v_c = apply_inv_mass(ParamState(u_glob=pg_c, xi=px_c), precond)
            q_n = ParamState(
                u_glob=q_c.u_glob + eps64 * v_c.u_glob,
                xi=(q_c.xi + eps32 * v_c.xi).astype(jnp.float32),
            )
            e_n, g_n = vg_fn(q_n)
            # Full kick for intermediate steps, half kick on final step
            is_last = step_idx == (l_lf - 1)
            mult64 = jnp.where(is_last, half_eps64, eps64)
            mult32 = jnp.where(is_last, half_eps32, eps32)
            pg_n = pg_c - mult64 * g_n.u_glob
            px_n = (px_c - mult32 * g_n.xi.astype(jnp.float32)).astype(jnp.float32)
            return (q_n, pg_n, px_n), (e_n, g_n)

        (q_prop, pg_prop, px_prop), (e_hist, g_hist) = jax.lax.scan(
            lf_body, (q_cur, p_g, p_x), jnp.arange(l_lf)
        )
        e_prop = e_hist[-1]
        g_prop = ParamState(u_glob=g_hist.u_glob[-1], xi=g_hist.xi[-1])
        k_prop = kinetic_energy_f64(ParamState(u_glob=pg_prop, xi=px_prop), precond)
        h_prop = e_prop + k_prop

        log_a = h0 - h_prop
        valid = jnp.isfinite(log_a) & jnp.isfinite(e_prop) & jnp.all(jnp.isfinite(g_prop.u_glob))
        acc_prob = jnp.where(valid, jnp.minimum(1.0, jnp.exp(jnp.minimum(log_a, 0.0))), 0.0)
        accept = jr.uniform(k_acc, dtype=jnp.float64) < acc_prob

        q_next = ParamState(
            u_glob=jnp.where(accept, q_prop.u_glob, ch.q.u_glob),
            xi=jnp.where(accept, q_prop.xi, ch.q.xi),
        )
        e_next = jnp.where(accept, e_prop, ch.energy)
        g_next = ParamState(
            u_glob=jnp.where(accept, g_prop.u_glob, ch.grad.u_glob),
            xi=jnp.where(accept, g_prop.xi, ch.grad.xi),
        )
        return PHMCChainState(q=q_next, energy=e_next, grad=g_next), acc_prob

    return step_one


def _apply_bank_step(
    step_one: Callable,
    chains: PHMCChainState,
    keys: jax.Array,
    eps: jnp.ndarray,
    exec_mode: str,
) -> Tuple[PHMCChainState, jnp.ndarray]:
    if exec_mode == "vmap":
        return jax.vmap(lambda ch, k: step_one(ch, k, eps))(chains, keys)
    if exec_mode == "scan":
        def body(_, inp):
            ch, k = inp
            return None, step_one(ch, k, eps)
        _, (new_chains, accs) = jax.lax.scan(body, None, (chains, keys))
        return new_chains, accs
    raise ValueError(f"Unsupported exec_mode={exec_mode!r}")


def _init_phmc_chains(
    vg_fn: Callable[[ParamState], Tuple[jnp.ndarray, ParamState]],
    q_bank: ParamState,
    exec_mode: str,
) -> PHMCChainState:
    if exec_mode == "vmap":
        energies, grads = jax.jit(jax.vmap(vg_fn))(q_bank)
    else:
        def body(_, q_i):
            return None, vg_fn(q_i)
        _, (energies, grads) = jax.jit(lambda qb: jax.lax.scan(body, None, qb))(q_bank)
    return PHMCChainState(q=q_bank, energy=energies, grad=grads)


@dataclass
class PHMCWarmupResult:
    final_bank: ParamState
    precond: KaiserPrecond
    eps: float
    mean_accept: float
    total_vg_calls: int
    wall_seconds: float
    global_variances: Optional[np.ndarray] = None


def warmup_phmc(
    vg_fn: Callable[[ParamState], Tuple[jnp.ndarray, ParamState]],
    init_bank: ParamState,
    precond: KaiserPrecond,
    M: int,
    seed: int = 0,
    l_lf: int = 4,
    n_stage1: int = 300,
    n_stage2: int = 400,
    n_stage3: int = 200,
    eps_init: float = 0.15,
    target_accept: float = 0.70,
    adapt_global_mass: bool = True,
    min_global_mass_floor: Optional[np.ndarray] = None,
    exec_mode: str = "auto",
) -> PHMCWarmupResult:
    """Warm up pHMC chains, optionally estimating global diagonal mass matrix m_d = 1/max(v_d, 1e-4)."""
    t0 = time.perf_counter()
    mode = ("vmap" if M <= 64 else "scan") if exec_mode == "auto" else exec_mode
    n_chains = int(init_bank.u_glob.shape[0])
    key = jr.key(70_000 + int(seed) * 13 + M)
    total_vg = 0

    def _run_adapt_phase(
        chains_in: PHMCChainState,
        prec_in: KaiserPrecond,
        n_steps: int,
        eps_start: float,
        key_in: jax.Array,
        collect_u: bool = False,
    ):
        step_one = _make_phmc_step_single(vg_fn, prec_in, M, l_lf)
        da0 = init_dual_avg(eps_start)

        @jax.jit
        def _scan_adapt(ch0, da_init, rng_k):
            def body(carry, idx):
                ch_c, da_c = carry
                k_step = jr.split(jr.fold_in(rng_k, idx), n_chains)
                eps_c = jnp.exp(da_c.log_eps)
                ch_n, accs = _apply_bank_step(step_one, ch_c, k_step, eps_c, mode)
                mean_a = jnp.mean(accs)
                da_n = update_dual_avg(da_c, mean_a, target_accept=target_accept)
                out_u = ch_n.q.u_glob if collect_u else jnp.zeros((1,), dtype=jnp.float64)
                return (ch_n, da_n), (mean_a, out_u)

            (ch_f, da_f), (acc_hist, u_hist) = jax.lax.scan(
                body, (ch0, da_init), jnp.arange(n_steps)
            )
            return ch_f, da_f, acc_hist, u_hist

        ch_out, da_out, acc_hist, u_hist = _scan_adapt(chains_in, da0, key_in)
        jax.block_until_ready(da_out.log_eps_bar)
        eps_out = float(jnp.exp(da_out.log_eps_bar))
        return ch_out, eps_out, float(jnp.mean(acc_hist[-max(n_steps // 4, 1) :])), np.asarray(u_hist)

    chains = _init_phmc_chains(vg_fn, init_bank, mode)
    total_vg += n_chains

    key, k1 = jr.split(key)
    chains, eps, mean_acc, _ = _run_adapt_phase(chains, precond, n_stage1, eps_init, k1, collect_u=False)
    total_vg += n_stage1 * n_chains * l_lf

    emp_vars = None
    if adapt_global_mass and n_stage2 > 0:
        key, k2 = jr.split(key)
        chains, eps, mean_acc, u_hist = _run_adapt_phase(
            chains, precond, n_stage2, eps, k2, collect_u=True
        )
        total_vg += n_stage2 * n_chains * l_lf
        # u_hist has shape (n_stage2, n_chains, d_g); discard first half for variance estimate
        u_tail = u_hist[n_stage2 // 2 :].reshape(-1, u_hist.shape[-1])
        emp_vars = np.var(u_tail, axis=0, ddof=1)
        precond = update_precond_global_mass(
            precond, emp_vars, var_floor=1.0e-4, min_mass_floor=min_global_mass_floor
        )

        if n_stage3 > 0:
            key, k3 = jr.split(key)
            chains, eps, mean_acc, _ = _run_adapt_phase(
                chains, precond, n_stage3, eps, k3, collect_u=False
            )
            total_vg += n_stage3 * n_chains * l_lf

    wall = time.perf_counter() - t0
    return PHMCWarmupResult(
        final_bank=chains.q,
        precond=precond,
        eps=eps,
        mean_accept=mean_acc,
        total_vg_calls=total_vg,
        wall_seconds=wall,
        global_variances=emp_vars,
    )


def sample_phmc_streaming(
    bundle: FieldLevelModelBundle,
    dataset: SyntheticDataset,
    vg_fn: Callable[[ParamState], Tuple[jnp.ndarray, ParamState]],
    init_bank: ParamState,
    precond: KaiserPrecond,
    eps: float,
    seed: int = 0,
    l_lf: int = 8,
    thin_steps: int = 6,
    n_draws_total: int = 200,
    is_b2: bool = False,
    s_bar_for_fp: Optional[np.ndarray] = None,
    exec_mode: str = "auto",
    compute_crps_and_hdr: bool = True,
    return_central_slice: bool = False,
    return_phys_draws: bool = False,
    prior_vg_calls: int = 0,
    prior_wall_seconds: float = 0.0,
) -> Dict[str, Any]:
    """Run parallel pHMC chains and stream thinned posterior draws into StreamingFieldEvaluator."""
    t0 = time.perf_counter()
    M = bundle.M
    mode = ("vmap" if M <= 64 else "scan") if exec_mode == "auto" else exec_mode
    n_chains = int(init_bank.u_glob.shape[0])
    n_per_chain = max(int(math.ceil(n_draws_total / n_chains)), 2)

    step_one = _make_phmc_step_single(vg_fn, precond, M, l_lf)
    eps_j = jnp.float64(eps)

    @jax.jit
    def _thin_block(ch0: PHMCChainState, rng_k: jax.Array):
        def body(ch_c, idx):
            k_step = jr.split(jr.fold_in(rng_k, idx), n_chains)
            ch_n, accs = _apply_bank_step(step_one, ch_c, k_step, eps_j, mode)
            return ch_n, jnp.mean(accs)

        ch_f, accs = jax.lax.scan(body, ch0, jnp.arange(thin_steps))
        return ch_f, jnp.mean(accs)

    chains = _init_phmc_chains(vg_fn, init_bank, mode)
    total_vg = int(prior_vg_calls) + n_chains

    evaluator = StreamingFieldEvaluator(
        table=bundle.table,
        grid=bundle.grid,
        dataset=dataset,
        is_b2=is_b2,
        expected_draws=n_chains * n_per_chain,
    )

    key = jr.key(90_000 + int(seed) * 31 + M)
    acc_list = []
    for draw_idx in range(n_per_chain):
        key, k_blk = jr.split(key)
        chains, mean_a = _thin_block(chains, k_blk)
        jax.block_until_ready(mean_a)
        acc_list.append(float(mean_a))
        total_vg += thin_steps * n_chains * l_lf
        evaluator.add_bank_snapshot(chains.q)

    metrics = evaluator.finalize(
        s_bar_for_fp=s_bar_for_fp,
        compute_crps_and_hdr=compute_crps_and_hdr,
        seed=12345 + int(seed),
    )

    # Reshape (n_per_chain, n_chains, d) -> (n_chains, n_per_chain, d) for split-Rhat & ESS
    phys_arr = metrics.pop("phys_draws")
    band5_arr = metrics.pop("bandpower_5_draws")
    phys_chains = phys_arr.reshape(n_per_chain, n_chains, -1).transpose(1, 0, 2)
    band5_chains = band5_arr.reshape(n_per_chain, n_chains, -1).transpose(1, 0, 2)
    diag = compute_chain_rhat_ess(phys_chains, band5_chains, is_b2=is_b2)

    wall = float(prior_wall_seconds) + (time.perf_counter() - t0)
    mem = get_gpu_memory_stats_mb()
    metrics.update(
        {
            "sampler": "pHMC",
            "n_chains": n_chains,
            "n_draws_per_chain": n_per_chain,
            "eps": float(eps),
            "l_lf": int(l_lf),
            "thin_steps": int(thin_steps),
            "mean_accept": float(np.mean(acc_list)),
            "total_vg_calls": int(total_vg),
            "wall_seconds": float(wall),
            "peak_gpu_mb": float(mem["peak_bytes_in_use_mb"]),
            "mcmc_diagnostics": diag,
        }
    )
    if return_central_slice:
        metrics["central_slice"] = evaluator.get_central_slice_bundle()
    if return_phys_draws:
        metrics["phys_draws"] = phys_arr
    return metrics


# ---------------------------------------------------------------------------
# BlackJAX NUTS, MAMS, and MCLMC in Preconditioned Whitened Coordinates (§5.6, Phase 1)
# ---------------------------------------------------------------------------


def _pack_whiten_f32(w: ParamState) -> jnp.ndarray:
    return jnp.concatenate(
        [w.u_glob.astype(jnp.float32), w.xi.astype(jnp.float32).reshape(-1)], axis=0
    )


def _unpack_whiten_f32(vec: jnp.ndarray, d_glob: int, M: int) -> ParamState:
    return ParamState(
        u_glob=vec[:d_glob].astype(jnp.float64),
        xi=vec[d_glob:].reshape((M, M, M)).astype(jnp.float32),
    )


def sample_blackjax_crosscheck(
    sampler_name: str,
    bundle: FieldLevelModelBundle,
    dataset: SyntheticDataset,
    potential_fn: Callable[[ParamState], jnp.ndarray],
    init_bank: ParamState,
    precond: KaiserPrecond,
    seed: int = 0,
    n_warmup: int = 200,
    n_draws_total: int = 200,
    thin_steps: int = 4,
    is_b2: bool = False,
    s_bar_for_fp: Optional[np.ndarray] = None,
    compute_crps_and_hdr: bool = True,
) -> Dict[str, Any]:
    """Run BlackJAX NUTS, MAMS (adjusted_mclmc_dynamic), or MCLMC in whitened coordinates.

    Designed for the Phase 1 (32^3) sampler cross-check (NUTS vs MAMS vs pHMC vs MCLMC)
    and optional post-hoc evaluation. Uses the exact constant linear bijection w -> M_kin^{-1/2} w.
    """
    t0 = time.perf_counter()
    M = bundle.M
    d_glob = int(init_bank.u_glob.shape[-1])
    n_chains = int(init_bank.u_glob.shape[0])
    n_per_chain = max(int(math.ceil(n_draws_total / n_chains)), 2)
    dim_total = d_glob + M**3

    def logdensity_w(vec_f32: jnp.ndarray) -> jnp.ndarray:
        w = _unpack_whiten_f32(vec_f32, d_glob, M)
        q = whiten_to_q(w, precond)
        return -potential_fn(q)

    # Map initial q_bank to whitened flat float32 vectors
    w_init_bank = jax.vmap(lambda u, x: _pack_whiten_f32(q_to_whiten(ParamState(u, x), precond)))(
        init_bank.u_glob, init_bank.xi
    )
    inv_mm = jnp.ones((dim_total,), dtype=jnp.float32)
    key = jr.key(120_000 + int(seed) * 41 + M)
    total_vg = 0

    evaluator = StreamingFieldEvaluator(
        table=bundle.table,
        grid=bundle.grid,
        dataset=dataset,
        is_b2=is_b2,
        expected_draws=n_chains * n_per_chain,
    )

    if sampler_name == "NUTS":
        # Keep identity mass matrix (already Fourier-Kaiser preconditioned) via step-size dual averaging
        key, k_adapt = jr.split(key)
        step_size_val = 0.15
        da = init_dual_avg(step_size_val)
        nuts_kernel = blackjax.nuts.build_kernel()
        st_warm = jax.jit(jax.vmap(lambda x: blackjax.nuts.init(x, logdensity_w)))(w_init_bank)
        total_vg += n_chains

        @jax.jit
        def _nuts_warm_scan(st0, da0, rng_k):
            def body(carry, idx):
                st_c, da_c = carry
                eps_c = jnp.exp(da_c.log_eps).astype(jnp.float32)
                ks = jr.split(jr.fold_in(rng_k, idx), n_chains)
                st_n, info_n = jax.vmap(
                    lambda k, s: nuts_kernel(
                        k, s, logdensity_w, eps_c, inv_mm, max_num_doublings=6
                    )
                )(ks, st_c)
                mean_a = jnp.mean(info_n.acceptance_rate)
                da_n = update_dual_avg(da_c, mean_a, target_accept=0.70)
                return (st_n, da_n), jnp.sum(info_n.num_integration_steps)

            (st_f, da_f), n_steps_arr = jax.lax.scan(body, (st0, da0), jnp.arange(n_warmup))
            return st_f, da_f, jnp.sum(n_steps_arr)

        st_cur, da_f, warm_steps = _nuts_warm_scan(st_warm, da, k_adapt)
        jax.block_until_ready(warm_steps)
        total_vg += int(warm_steps)
        eps_final = float(jnp.exp(da_f.log_eps_bar))

        @jax.jit
        def _nuts_sample_block(st0, rng_k):
            def body(st_c, idx):
                ks = jr.split(jr.fold_in(rng_k, idx), n_chains)
                st_n, info_n = jax.vmap(
                    lambda k, s: nuts_kernel(
                        k, s, logdensity_w, jnp.float32(eps_final), inv_mm, max_num_doublings=6
                    )
                )(ks, st_c)
                return st_n, (jnp.mean(info_n.acceptance_rate), jnp.sum(info_n.num_integration_steps))

            st_f, (accs, n_evals) = jax.lax.scan(body, st0, jnp.arange(thin_steps))
            return st_f, jnp.mean(accs), jnp.sum(n_evals)

        acc_list = []
        for _ in range(n_per_chain):
            key, k_blk = jr.split(key)
            st_cur, mean_a, n_ev = _nuts_sample_block(st_cur, k_blk)
            jax.block_until_ready(n_ev)
            acc_list.append(float(mean_a))
            total_vg += int(n_ev)
            q_bank = jax.vmap(
                lambda v: whiten_to_q(_unpack_whiten_f32(v, d_glob, M), precond)
            )(st_cur.position)
            evaluator.add_bank_snapshot(q_bank)

        extra_info = {"eps": eps_final, "mean_accept": float(np.mean(acc_list))}

    elif sampler_name == "MAMS":
        # Adjusted microcanonical dynamic sampler (BlackJAX MAMS)
        key, k_init, k_warm = jr.split(key, 3)
        mams_init = blackjax.mcmc.adjusted_mclmc_dynamic.init
        st_cur = jax.jit(
            jax.vmap(lambda x, k: mams_init(x, logdensity_w, k))
        )(w_init_bank, jr.split(k_init, n_chains))
        total_vg += n_chains

        avg_steps = 8.0
        int_steps_fn = lambda k: jnp.ceil(jr.uniform(k) * (2.0 * avg_steps)).astype(jnp.int32)
        mams_kernel = blackjax.mcmc.adjusted_mclmc_dynamic.build_kernel(
            integration_steps_fn=int_steps_fn,
            integrator=isokinetic_mclachlan,
        )
        da = init_dual_avg(0.5)

        @jax.jit
        def _mams_warm_scan(st0, da0, rng_k):
            def body(carry, idx):
                st_c, da_c = carry
                eps_c = jnp.exp(da_c.log_eps).astype(jnp.float32)
                ks = jr.split(jr.fold_in(rng_k, idx), n_chains)
                st_n, info_n = jax.vmap(
                    lambda k, s: mams_kernel(
                        rng_key=k,
                        state=s,
                        logdensity_fn=logdensity_w,
                        step_size=eps_c,
                        L_proposal_factor=jnp.inf,
                        inverse_mass_matrix=inv_mm,
                    )
                )(ks, st_c)
                mean_a = jnp.mean(info_n.acceptance_rate)
                da_n = update_dual_avg(da_c, mean_a, target_accept=0.70)
                return (st_n, da_n), jnp.sum(info_n.num_integration_steps) * 2

            (st_f, da_f), n_evals = jax.lax.scan(body, (st0, da0), jnp.arange(n_warmup))
            return st_f, da_f, jnp.sum(n_evals)

        st_cur, da_f, warm_ev = _mams_warm_scan(st_cur, da, k_warm)
        jax.block_until_ready(warm_ev)
        total_vg += int(warm_ev)
        eps_final = float(jnp.exp(da_f.log_eps_bar))

        @jax.jit
        def _mams_sample_block(st0, rng_k):
            def body(st_c, idx):
                ks = jr.split(jr.fold_in(rng_k, idx), n_chains)
                st_n, info_n = jax.vmap(
                    lambda k, s: mams_kernel(
                        rng_key=k,
                        state=s,
                        logdensity_fn=logdensity_w,
                        step_size=jnp.float32(eps_final),
                        L_proposal_factor=jnp.inf,
                        inverse_mass_matrix=inv_mm,
                    )
                )(ks, st_c)
                return st_n, (
                    jnp.mean(info_n.acceptance_rate),
                    jnp.sum(info_n.num_integration_steps) * 2,
                )

            st_f, (accs, n_evals) = jax.lax.scan(body, st0, jnp.arange(thin_steps))
            return st_f, jnp.mean(accs), jnp.sum(n_evals)

        acc_list = []
        for _ in range(n_per_chain):
            key, k_blk = jr.split(key)
            st_cur, mean_a, n_ev = _mams_sample_block(st_cur, k_blk)
            jax.block_until_ready(n_ev)
            acc_list.append(float(mean_a))
            total_vg += int(n_ev)
            q_bank = jax.vmap(
                lambda v: whiten_to_q(_unpack_whiten_f32(v, d_glob, M), precond)
            )(st_cur.position)
            evaluator.add_bank_snapshot(q_bank)

        extra_info = {"eps": eps_final, "mean_accept": float(np.mean(acc_list))}

    elif sampler_name == "MCLMC":
        # Unadjusted microcanonical Langevin Monte Carlo (BlackJAX MCLMC).
        # Keep BlackJAX's 1D state vector in float64 to match float64 step_size under x64;
        # _unpack_whiten_f32 still casts all 3D fields to strict float32 inside forward physics.
        w_init_f64 = w_init_bank.astype(jnp.float64)
        inv_mm_f64 = jnp.ones((dim_total,), dtype=jnp.float64)
        key, k_init, k_tune = jr.split(key, 3)
        mclmc_init = blackjax.mcmc.mclmc.init
        st0_single = mclmc_init(w_init_f64[0], logdensity_w, k_init)
        total_vg += 1

        mclmc_kernel = blackjax.mcmc.mclmc.build_kernel(integrator=isokinetic_mclachlan)
        _, tuned_cfg, n_tune_steps = blackjax.mclmc_find_L_and_step_size(
            mclmc_kernel=mclmc_kernel,
            logdensity_fn=logdensity_w,
            num_steps=max(n_warmup, 100),
            state=st0_single,
            rng_key=k_tune,
            desired_energy_var=5.0e-4,
            diagonal_preconditioning=False,
            frac_tune1=0.5,
            frac_tune2=0.5,
            frac_tune3=0.0,
        )
        total_vg += int(n_tune_steps) * 2
        L_val = float(tuned_cfg.L)
        eps_val = float(tuned_cfg.step_size)

        sampler = blackjax.mclmc(
            logdensity_w,
            L=jnp.float64(L_val),
            step_size=jnp.float64(eps_val),
            inverse_mass_matrix=inv_mm_f64,
            integrator=isokinetic_mclachlan,
        )
        key, k_init_all = jr.split(key)
        st_cur = jax.jit(jax.vmap(sampler.init))(w_init_f64, jr.split(k_init_all, n_chains))
        total_vg += n_chains

        # Burn-in all chains briefly with tuned parameters, then sample
        mclmc_thin = max(thin_steps * 8, 16)

        @partial(jax.jit, static_argnums=(2,))
        def _mclmc_block(st0, rng_k, n_sub: int):
            def body(st_c, idx):
                ks = jr.split(jr.fold_in(rng_k, idx), n_chains)
                st_n, info_n = jax.vmap(sampler.step)(ks, st_c)
                return st_n, jnp.mean(info_n.energy_change**2) / float(dim_total)

            st_f, mse_arr = jax.lax.scan(body, st0, jnp.arange(n_sub))
            return st_f, jnp.mean(mse_arr)

        # Warmup block
        key, k_wb = jr.split(key)
        st_cur, _ = _mclmc_block(st_cur, k_wb, max(n_warmup, 100))
        total_vg += max(n_warmup, 100) * n_chains * 2

        mse_list = []
        for _ in range(n_per_chain):
            key, k_blk = jr.split(key)
            st_cur, mse_v = _mclmc_block(st_cur, k_blk, mclmc_thin)
            jax.block_until_ready(mse_v)
            mse_list.append(float(mse_v))
            total_vg += mclmc_thin * n_chains * 2
            q_bank = jax.vmap(
                lambda v: whiten_to_q(_unpack_whiten_f32(v, d_glob, M), precond)
            )(st_cur.position)
            evaluator.add_bank_snapshot(q_bank)

        extra_info = {
            "eps": eps_val,
            "L": L_val,
            "mean_accept": float("nan"),
            "energy_var_per_dim": float(np.mean(mse_list)),
        }
    else:
        raise ValueError(f"Unknown BlackJAX sampler_name={sampler_name!r}")

    metrics = evaluator.finalize(
        s_bar_for_fp=s_bar_for_fp,
        compute_crps_and_hdr=compute_crps_and_hdr,
        seed=12345 + int(seed),
    )
    phys_arr = metrics.pop("phys_draws")
    band5_arr = metrics.pop("bandpower_5_draws")
    phys_chains = phys_arr.reshape(n_per_chain, n_chains, -1).transpose(1, 0, 2)
    band5_chains = band5_arr.reshape(n_per_chain, n_chains, -1).transpose(1, 0, 2)
    diag = compute_chain_rhat_ess(phys_chains, band5_chains, is_b2=is_b2)

    wall = time.perf_counter() - t0
    mem = get_gpu_memory_stats_mb()
    metrics.update(
        {
            "sampler": sampler_name,
            "n_chains": n_chains,
            "n_draws_per_chain": n_per_chain,
            "total_vg_calls": int(total_vg),
            "wall_seconds": float(wall),
            "peak_gpu_mb": float(mem["peak_bytes_in_use_mb"]),
            "mcmc_diagnostics": diag,
            **extra_info,
        }
    )
    return metrics
