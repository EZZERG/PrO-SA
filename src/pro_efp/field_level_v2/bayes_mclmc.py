"""Two-stage warmup and production MCLMC (MN2) sampler for Bayes B1 and B2 (§6.1).

Implements:
  - BlackJAX `mclmc` with 2-evaluation McLachlan `MN2` (`isokinetic_mclachlan`) integrator
    and 4 independent chains in `jax.vmap`, using the exact active dimension `k` in the
    isokinetic thermostat.
  - Stage 1 (field-only): starts from masked linear Kaiser posterior on I_train with globals
    fixed at fiducial values, evolving field modes only until stationary power is reached.
  - Stage 2 (joint adaptation): samples all `k` active parameters jointly while adapting a
    diagonal inverse-variance mass matrix via pooled 4-chain Welford's algorithm and tuning
    `(eps, L)` to enforce Energy Error Variance Per Dimension <Delta E^2> / k <= 1e-6.
  - Production stopping rule: min ESS >= 200 and max split-Rhat <= 1.03 across all global
    parameters (6 for B1, 7 for B2), or 10^6 total gradient evaluations (2.5e5 per chain).
  - Exact power-of-2 binary-decimation thinning buffer producing exactly S = 512 (128/chain)
    — or S = 4,096 (1,024/chain) — uniformly thinned post-warmup draws.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import time
from typing import Any, Dict, List, Optional, Tuple

import blackjax
from blackjax.mcmc.integrators import isokinetic_mclachlan
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np

from pro_efp.field_level.jax_setup import get_gpu_memory_stats_mb
from pro_efp.field_level.model import FIDUCIAL_PHYS
from pro_efp.field_level_v2.eval_v2 import (
    V2StreamingEvaluator,
    compute_global_rhat_ess_v2,
)
from pro_efp.field_level_v2.model_v2 import (
    FIDUCIAL_U_SCALES_6,
    FIDUCIAL_U_SCALES_7_V2,
    V2Dataset,
    V2ModelBundle,
    V2ParamState,
    compute_kaiser_lambda_active,
    kaiser_wiener_init_v2,
    physical_to_u_glob_v2,
    u_glob_batch_to_physical_np_v2,
)


@dataclass(frozen=True)
class MCLMCConfig:
    n_chains: int = 4
    desired_eevpd: float = 1.0e-6
    tune_target_eevpd: float = 4.0e-7  # safety headroom so production EEVPD <= 1e-6
    stage1_chunk: int = 200
    stage1_max_steps: int = 800
    stage2_burn_steps: int = 800
    stage2_welford_steps: int = 1200   # run twice (2-pass Welford) for misspecified basins
    stage2_retune_steps: int = 600
    prod_chunk_steps: int = 1000       # 2,000 grad evals / chain / chunk = 8,000 total
    min_prod_steps_per_chain: int = 2000
    max_total_grad_evals: int = 1_000_000  # 2.5e5 per chain across 4 chains (§6.1)
    target_min_ess: float = 200.0
    target_max_rhat: float = 1.03
    n_draws_eval: int = 512            # 128 per chain
    n_draws_extra_check: int = 0       # set to 4096 for Tier 1 A-D1/B-D1 check (§7.7)


class _UniformThinBuffer:
    """Power-of-2 binary-decimation buffer keeping exact uniformly spaced snapshots."""

    def __init__(self, target_per_chain: int) -> None:
        self.target = int(target_per_chain)
        self.capacity = max(2 * self.target, 32)
        self.stride: int = 1
        self.step_counter: int = 0
        self.u_glob: List[np.ndarray] = []   # each (n_chains, d_glob) f64
        self.u_field: List[np.ndarray] = []  # each (n_chains, k_modes) f32

    def push_chunk(self, ug_chunk: np.ndarray, uf_chunk: np.ndarray) -> None:
        """Push a chunk of shape (T_c, n_chains, d) and decimate cleanly if over capacity."""
        T_c = int(ug_chunk.shape[0])
        for t in range(T_c):
            if self.step_counter % self.stride == 0:
                self.u_glob.append(ug_chunk[t].copy())
                self.u_field.append(uf_chunk[t].copy())
                if len(self.u_glob) >= self.capacity:
                    self.u_glob = self.u_glob[::2]
                    self.u_field = self.u_field[::2]
                    self.stride *= 2
            self.step_counter += 1

    def extract_uniform(self, n_per_chain: int) -> Tuple[np.ndarray, np.ndarray]:
        """Return (n_per_chain, n_chains, d_glob) and (n_per_chain, n_chains, k_modes)."""
        n_have = len(self.u_glob)
        if n_have == 0:
            raise RuntimeError("Thinning buffer is empty.")
        idx = np.round(np.linspace(0, n_have - 1, int(n_per_chain))).astype(int)
        ug = np.stack([self.u_glob[i] for i in idx], axis=0)
        uf = np.stack([self.u_field[i] for i in idx], axis=0)
        return ug, uf


def _run_mclmc_adapt_scan(
    logdensity_fn,
    init_states,
    inv_mass: jnp.ndarray,
    L_val: float,
    eps_init: float,
    n_steps: int,
    target_eevpd: float,
    dim: int,
    n_chains: int,
    rng_key: jax.Array,
    collect_welford: bool = False,
):
    """Run n_steps of 4-chain vmapped MCLMC (MN2) with smooth O(eps^6) step-size control + Welford."""
    kernel = blackjax.mcmc.mclmc.build_kernel(
        integrator=isokinetic_mclachlan,
        desired_energy_var_max_ratio=jnp.inf,
        desired_energy_var=target_eevpd,
    )
    dim_f = float(dim)
    target_f = float(target_eevpd)
    decay = 0.96

    @jax.jit
    def _scan(states0, inv_m, L_j, log_eps0, key_in):
        w_n0 = jnp.float64(0.0)
        w_mean0 = jnp.zeros((dim,), dtype=jnp.float64)
        w_m20 = jnp.zeros((dim,), dtype=jnp.float64)
        ema_eevpd0 = jnp.float64(target_f)

        def body(carry, idx):
            st_c, log_eps_c, ema_ev_c, wn_c, wm_c, wm2_c = carry
            eps_c = jnp.exp(log_eps_c)
            ks = jr.split(jr.fold_in(key_in, idx), n_chains)

            def _one(k_i, s_i):
                return kernel(k_i, s_i, logdensity_fn, inv_m, L_j, eps_c)

            st_n, info_n = jax.vmap(_one)(ks, st_c)
            de = info_n.energy_change
            ok = jnp.isfinite(de) & info_n.nonans
            eevpd_step = jnp.mean(jnp.where(ok, (de * de) / dim_f, 100.0 * target_f))
            # Clip extreme spikes so a single divergence does not permanently crush step size
            eevpd_clamped = jnp.clip(eevpd_step, 1.0e-14, 1.0e4 * target_f)
            ema_ev_n = decay * ema_ev_c + (1.0 - decay) * eevpd_clamped

            # Exact O(eps^6) local step-size control in log space
            # delta_log_eps = (1/6) * log(target / eevpd) damped by 0.08
            ratio = jnp.clip(target_f / jnp.maximum(eevpd_clamped, 1.0e-14), 1.0e-6, 1.0e6)
            step_adj = jnp.clip((0.08 / 6.0) * jnp.log(ratio), -0.15, 0.15)
            # If any chain hit NaN/inf, pull step size down decisively
            any_bad = jnp.any(~ok)
            log_eps_n = jnp.where(any_bad, log_eps_c - 0.25, log_eps_c + step_adj)
            log_eps_n = jnp.clip(log_eps_n, math.log(1.0e-5), math.log(20.0))

            if collect_welford:
                # Pooled parallel Chan/Welford update across the 4 chain positions
                pos = st_n.position  # (n_chains, dim) f64
                b_n = jnp.float64(n_chains)
                b_mean = jnp.mean(pos, axis=0)
                b_m2 = jnp.sum((pos - b_mean[None, :]) ** 2, axis=0)
                wn_n = wn_c + b_n
                delta = b_mean - wm_c
                wm_n = wm_c + delta * (b_n / wn_n)
                wm2_n = wm2_c + b_m2 + (delta * delta) * (wn_c * b_n / wn_n)
            else:
                wn_n, wm_n, wm2_n = wn_c, wm_c, wm2_c

            mean_ld = jnp.mean(st_n.logdensity)
            return (st_n, log_eps_n, ema_ev_n, wn_n, wm_n, wm2_n), (eevpd_step, log_eps_n, mean_ld)

        init_carry = (states0, log_eps0, ema_eevpd0, w_n0, w_mean0, w_m20)
        final_carry, (ev_hist, leps_hist, ld_hist) = jax.lax.scan(
            body, init_carry, jnp.arange(n_steps)
        )
        return final_carry, ev_hist, leps_hist, ld_hist

    final_carry, ev_hist, leps_hist, ld_hist = _scan(
        init_states,
        jnp.asarray(inv_mass, dtype=jnp.float64),
        jnp.float64(L_val),
        jnp.float64(math.log(max(float(eps_init), 1.0e-5))),
        rng_key,
    )
    st_f, log_eps_f, ema_ev_f, wn_f, wm_f, wm2_f = final_carry
    jax.block_until_ready(log_eps_f)

    # Geometric mean of last quarter step sizes for stability
    tail = max(n_steps // 4, 1)
    eps_out = float(np.exp(np.mean(np.asarray(leps_hist[-tail:], dtype=np.float64))))
    ev_tail = float(np.mean(np.asarray(ev_hist[-tail:], dtype=np.float64)))
    ld_np = np.asarray(ld_hist, dtype=np.float64)

    welford_var = None
    if collect_welford:
        welford_var = np.asarray(wm2_f / jnp.maximum(wn_f - 1.0, 1.0), dtype=np.float64)

    return st_f, eps_out, ev_tail, ld_np, welford_var


def run_bayes_mclmc(
    bundle: V2ModelBundle,
    dataset: V2Dataset,
    config: MCLMCConfig = MCLMCConfig(),
    seed: int = 0,
    compute_crps_and_hdr: bool = True,
) -> Dict[str, Any]:
    """Run full Section 6.1 Bayes fit (B1 or B2) via 4-chain MCLMC (MN2) with two-stage warmup."""
    t0 = time.perf_counter()
    n_chains = int(config.n_chains)
    d_glob = bundle.d_glob
    k_modes = bundle.k_modes
    k_total = bundle.active_dim
    key = jr.key(81_000 + int(seed) * 43 + bundle.M * 17 + (0 if bundle.config_id == "A" else 5) + bundle.pair * 100)

    # Leakage-free Kaiser initialization on I_train with fiducial globals
    init_bank = kaiser_wiener_init_v2(bundle, n_chains=n_chains, seed=seed, jitter_globals=False)
    u_fid_glob = jnp.asarray(
        physical_to_u_glob_v2(FIDUCIAL_PHYS, pair=bundle.pair, sigma_eps=bundle.sigma),
        dtype=jnp.float64,
    )

    # Exact Kaiser analytical diagonal inverse-mass spectrum for active field modes
    lam_kaiser = compute_kaiser_lambda_active(bundle, c_val=1.0)
    inv_mass_field_kaiser = 1.0 / np.maximum(lam_kaiser, 1.0)
    scales_g = FIDUCIAL_U_SCALES_7_V2 if bundle.pair == 2 else FIDUCIAL_U_SCALES_6
    inv_mass_glob_init = scales_g**2

    # 2 grad evals per MN2 step per chain
    total_grad_evals = 0

    # ------------------------------------------------------------------
    # Warmup Stage 1: Field-only MCLMC (globals fixed at fiducial values)
    # ------------------------------------------------------------------
    def logdensity_field_only(u_field_f64: jnp.ndarray) -> jnp.ndarray:
        st = V2ParamState(u_glob=u_fid_glob, u_field=u_field_f64.astype(jnp.float32))
        e, _ = bundle.potential_bayes_with_ell(st)
        return -e

    key, k_s1_init = jr.split(key)
    k_init_c = jr.split(k_s1_init, n_chains)
    s1_pos0 = init_bank.u_field.astype(jnp.float64)
    s1_states = jax.jit(
        jax.vmap(lambda pos, k: blackjax.mcmc.mclmc.init(pos, logdensity_field_only, k))
    )(s1_pos0, k_init_c)
    total_grad_evals += n_chains

    L_field = math.sqrt(float(k_modes))
    eps_s1 = 0.25 * math.sqrt(float(k_modes)) / max(math.sqrt(float(k_modes)), 1.0)
    # Reasonable initial step size for whitened target is O(0.1 - 0.5) * k^(1/4) -> start safe at 0.5
    eps_s1 = 0.5
    s1_steps_done = 0
    prev_ld_mean = None
    while s1_steps_done < config.stage1_max_steps:
        key, k_s1 = jr.split(key)
        s1_states, eps_s1, ev_s1, ld_hist, _ = _run_mclmc_adapt_scan(
            logdensity_fn=logdensity_field_only,
            init_states=s1_states,
            inv_mass=jnp.asarray(inv_mass_field_kaiser, dtype=jnp.float64),
            L_val=L_field,
            eps_init=eps_s1,
            n_steps=config.stage1_chunk,
            target_eevpd=config.tune_target_eevpd,
            dim=k_modes,
            n_chains=n_chains,
            rng_key=k_s1,
            collect_welford=False,
        )
        s1_steps_done += config.stage1_chunk
        total_grad_evals += 2 * config.stage1_chunk * n_chains
        cur_ld_mean = float(np.mean(ld_hist[len(ld_hist) // 2 :]))
        if prev_ld_mean is not None:
            rel_drift = abs(cur_ld_mean - prev_ld_mean) / max(abs(cur_ld_mean), 1.0)
            if rel_drift < 2.0e-3 and s1_steps_done >= 2 * config.stage1_chunk:
                break
        prev_ld_mean = cur_ld_mean

    # ------------------------------------------------------------------
    # Warmup Stage 2: Joint adaptation of all k active parameters + Welford
    # ------------------------------------------------------------------
    def logdensity_joint(theta_f64: jnp.ndarray) -> jnp.ndarray:
        st = bundle.unpack_active(theta_f64)
        e, _ = bundle.potential_bayes_with_ell(st)
        return -e

    key, k_j_jitter, k_s2_init = jr.split(key, 3)
    u_glob_start = u_fid_glob[None, :] + 0.15 * jnp.asarray(scales_g, dtype=jnp.float64)[None, :] * jr.normal(
        k_j_jitter, (n_chains, d_glob), dtype=jnp.float64
    )
    theta0 = jnp.concatenate([u_glob_start, s1_states.position], axis=1)
    s2_states = jax.jit(
        jax.vmap(lambda pos, k: blackjax.mcmc.mclmc.init(pos, logdensity_joint, k))
    )(theta0, jr.split(k_s2_init, n_chains))
    total_grad_evals += n_chains

    inv_mass_init = np.concatenate([inv_mass_glob_init, inv_mass_field_kaiser], axis=0)
    L_joint = math.sqrt(float(k_total))

    # Stage 2a: initial joint burn-in & step-size adaptation
    key, k_s2a = jr.split(key)
    s2_states, eps_j, ev_s2a, _, _ = _run_mclmc_adapt_scan(
        logdensity_fn=logdensity_joint,
        init_states=s2_states,
        inv_mass=jnp.asarray(inv_mass_init, dtype=jnp.float64),
        L_val=L_joint,
        eps_init=max(eps_s1, 0.1),
        n_steps=config.stage2_burn_steps,
        target_eevpd=config.tune_target_eevpd,
        dim=k_total,
        n_chains=n_chains,
        rng_key=k_s2a,
        collect_welford=False,
    )
    total_grad_evals += 2 * config.stage2_burn_steps * n_chains

    # Stage 2b (Pass 1 & Pass 2): two-pass pooled 4-chain Welford diagonal mass adaptation
    # Pass 2 ensures misspecified targets (e.g., B-D2) settle into their true basin before freezing M^-1.
    inv_mass_cur = inv_mass_init
    var_glob_welford = inv_mass_glob_init
    for _pass_idx in range(2):
        key, k_s2b = jr.split(key)
        s2_states, eps_j, _, _, welford_var = _run_mclmc_adapt_scan(
            logdensity_fn=logdensity_joint,
            init_states=s2_states,
            inv_mass=jnp.asarray(inv_mass_cur, dtype=jnp.float64),
            L_val=L_joint,
            eps_init=eps_j,
            n_steps=config.stage2_welford_steps,
            target_eevpd=config.tune_target_eevpd,
            dim=k_total,
            n_chains=n_chains,
            rng_key=k_s2b,
            collect_welford=True,
        )
        total_grad_evals += 2 * config.stage2_welford_steps * n_chains
        var_glob_welford = np.clip(welford_var[:d_glob], 1.0e-5, 50.0)
        var_field_welford = np.clip(
            welford_var[d_glob:],
            0.05 * inv_mass_field_kaiser,
            20.0 * inv_mass_field_kaiser,
        )
        inv_mass_cur = np.concatenate([var_glob_welford, var_field_welford], axis=0)

    inv_mass_adapted = inv_mass_cur
    inv_mass_j = jnp.asarray(inv_mass_adapted, dtype=jnp.float64)

    # Stage 2c: re-tune step size with adapted Welford inverse mass matrix & L = sqrt(k)
    key, k_s2c = jr.split(key)
    s2_states, eps_j, ev_s2c, _, _ = _run_mclmc_adapt_scan(
        logdensity_fn=logdensity_joint,
        init_states=s2_states,
        inv_mass=inv_mass_j,
        L_val=L_joint,
        eps_init=eps_j,
        n_steps=config.stage2_retune_steps,
        target_eevpd=config.tune_target_eevpd,
        dim=k_total,
        n_chains=n_chains,
        rng_key=k_s2c,
        collect_welford=False,
    )
    total_grad_evals += 2 * config.stage2_retune_steps * n_chains

    # Verify EEVPD <= 1e-6 with frozen (eps_j, L_joint, inv_mass_j); tighten if needed
    prod_kernel = blackjax.mcmc.mclmc.build_kernel(
        integrator=isokinetic_mclachlan,
        desired_energy_var_max_ratio=jnp.inf,
        desired_energy_var=config.desired_eevpd,
    )

    @jax.jit
    def _verify_eevpd(st0, eps_scalar, key_in):
        def body(st_c, idx):
            ks = jr.split(jr.fold_in(key_in, idx), n_chains)
            st_n, info_n = jax.vmap(
                lambda k_i, s_i: prod_kernel(k_i, s_i, logdensity_joint, inv_mass_j, L_joint, eps_scalar)
            )(ks, st_c)
            de = info_n.energy_change
            return st_n, jnp.mean((de * de) / float(k_total))

        st_f, evs = jax.lax.scan(body, st0, jnp.arange(200))
        return st_f, jnp.mean(evs)

    for _ in range(5):
        key, k_ver = jr.split(key)
        s2_states, ver_ev_j = _verify_eevpd(s2_states, jnp.float64(eps_j), k_ver)
        ver_ev = float(ver_ev_j)
        total_grad_evals += 2 * 200 * n_chains
        if math.isfinite(ver_ev) and ver_ev <= 0.85 * config.desired_eevpd:
            break
        if not math.isfinite(ver_ev) or ver_ev <= 0.0:
            eps_j *= 0.5
        else:
            eps_j *= float((0.6 * config.desired_eevpd / ver_ev) ** (1.0 / 6.0))
        eps_j = max(eps_j, 1.0e-5)

    warmup_grad_evals = int(total_grad_evals)
    warmup_wall = time.perf_counter() - t0

    # ------------------------------------------------------------------
    # Production Sampling (4 chains, stopping rule §6.1)
    # ------------------------------------------------------------------
    chunk_steps = int(config.prod_chunk_steps)
    # Inside each chunk, sub-sample field states every `inner_thin` steps to bound host transfer
    n_target_per_chain = max(
        int(math.ceil(config.n_draws_eval / n_chains)),
        int(math.ceil(config.n_draws_extra_check / n_chains)) if config.n_draws_extra_check > 0 else 0,
    )
    # Keep ~64 snapshots per 1000-step chunk -> inner_thin = 16 gives 62 draws/chunk;
    # for S=4096 (1024/chain), inner_thin = 4 gives 250 draws/chunk so even 4 chunks >= 1000 draws!
    inner_thin = 4 if config.n_draws_extra_check > 0 else 16
    if chunk_steps < inner_thin:
        inner_thin = 1
    n_outer_blocks = chunk_steps // inner_thin
    eff_chunk_steps = n_outer_blocks * inner_thin
    eps_prod_j = jnp.float64(eps_j)

    @jax.jit
    def _prod_chunk(st0, key_in):
        def outer_body(st_c, blk_idx):
            k_blk = jr.fold_in(key_in, blk_idx)

            def inner_body(st_i, sub_idx):
                ks = jr.split(jr.fold_in(k_blk, sub_idx), n_chains)
                st_n, info_n = jax.vmap(
                    lambda k_c, s_c: prod_kernel(
                        k_c, s_c, logdensity_joint, inv_mass_j, L_joint, eps_prod_j
                    )
                )(ks, st_i)
                de = info_n.energy_change
                eevpd_s = jnp.mean((de * de) / float(k_total))
                ug_s = st_n.position[:, :d_glob]
                return st_n, (ug_s, eevpd_s, info_n.nonans)

            st_end, (ug_sub, ev_sub, nonans_sub) = jax.lax.scan(
                inner_body, st_c, jnp.arange(inner_thin)
            )
            snap_ug = st_end.position[:, :d_glob]
            snap_uf = st_end.position[:, d_glob:].astype(jnp.float32)
            return st_end, (ug_sub, ev_sub, nonans_sub, snap_ug, snap_uf)

        st_f, (ug_all, ev_all, nonans_all, snap_ugs, snap_ufs) = jax.lax.scan(
            outer_body, st0, jnp.arange(n_outer_blocks)
        )
        # Reshape ug_all: (n_outer_blocks, inner_thin, n_chains, d_glob) -> (eff_chunk_steps, n_chains, d_glob)
        ug_flat = ug_all.reshape((eff_chunk_steps, n_chains, d_glob))
        return st_f, ug_flat, jnp.mean(ev_all), jnp.mean(nonans_all.astype(jnp.float64)), snap_ugs, snap_ufs

    thin_buf = _UniformThinBuffer(target_per_chain=n_target_per_chain)
    glob_trace_chunks: List[np.ndarray] = []
    eevpd_chunks: List[float] = []
    nonan_chunks: List[float] = []

    prod_states = s2_states
    prod_steps_per_chain = 0
    prod_grad_evals = 0
    stop_reason = "grad_eval_cap"
    diag: Dict[str, Any] = {}

    # Cap applies to production (or total including warmup? Spec §6.1 says:
    # "or until 10^6 total gradient evaluations across the 4 chains (2.5e5 per chain)"
    # We enforce total_grad_evals <= max_total_grad_evals strictly!)
    while total_grad_evals + 2 * eff_chunk_steps * n_chains <= config.max_total_grad_evals:
        key, k_ch = jr.split(key)
        prod_states, ug_flat, mean_ev, mean_nonan, snap_ugs, snap_ufs = _prod_chunk(prod_states, k_ch)
        jax.block_until_ready(mean_ev)

        ug_np = np.asarray(ug_flat, dtype=np.float64)
        glob_trace_chunks.append(ug_np)
        eevpd_chunks.append(float(mean_ev))
        nonan_chunks.append(float(mean_nonan))
        thin_buf.push_chunk(
            np.asarray(snap_ugs, dtype=np.float64),
            np.asarray(snap_ufs, dtype=np.float32),
        )

        prod_steps_per_chain += eff_chunk_steps
        chunk_grads = 2 * eff_chunk_steps * n_chains
        prod_grad_evals += chunk_grads
        total_grad_evals += chunk_grads

        if prod_steps_per_chain >= config.min_prod_steps_per_chain and len(thin_buf.u_glob) >= n_target_per_chain:
            # Check ESS & split-Rhat on physical global parameters across all 4 chains
            u_all = np.concatenate(glob_trace_chunks, axis=0)  # (T_prod, 4, d_glob)
            # Subsample to at most 8,000 points/chain for fast exact FFT ESS/Rhat check
            if u_all.shape[0] > 8000:
                idx_s = np.linspace(0, u_all.shape[0] - 1, 8000, dtype=int)
                u_chk = u_all[idx_s]
            else:
                u_chk = u_all
            phys_chk = u_glob_batch_to_physical_np_v2(u_chk).transpose(1, 0, 2)  # (4, T_chk, d_glob)
            diag = compute_global_rhat_ess_v2(phys_chk, pair=bundle.pair)
            if (
                math.isfinite(diag["min_ess"])
                and math.isfinite(diag["max_rhat"])
                and diag["min_ess"] >= config.target_min_ess
                and diag["max_rhat"] <= config.target_max_rhat
            ):
                stop_reason = "ess_rhat_converged"
                break

    # Final exact ESS / split-Rhat on the complete production global trace
    u_all_prod = np.concatenate(glob_trace_chunks, axis=0)  # (T_prod, 4, d_glob)
    if u_all_prod.shape[0] > 16000:
        idx_f = np.linspace(0, u_all_prod.shape[0] - 1, 16000, dtype=int)
        u_eval_diag = u_all_prod[idx_f]
    else:
        u_eval_diag = u_all_prod
    phys_chains_full = u_glob_batch_to_physical_np_v2(u_eval_diag).transpose(1, 0, 2)
    diag = compute_global_rhat_ess_v2(phys_chains_full, pair=bundle.pair)

    # Empirical posterior variance on unconstrained globals (for matched PrO preconditioning)
    var_glob_prod = np.var(u_all_prod.reshape(-1, d_glob), axis=0, ddof=1)

    # Extract exact S = 512 uniformly thinned draws (128 per chain)
    n_per_chain_eval = int(config.n_draws_eval) // n_chains
    ug_512, uf_512 = thin_buf.extract_uniform(n_per_chain_eval)  # (128, 4, d)
    ug_512_flat = ug_512.reshape(-1, d_glob)
    uf_512_flat = uf_512.reshape(-1, k_modes)

    evaluator = V2StreamingEvaluator(bundle=bundle, dataset=dataset, nll_only=False)
    evaluator.add_batch(ug_512_flat, uf_512_flat)
    metrics = evaluator.finalize(
        s_bar_for_fp=None,
        compute_crps_and_hdr=compute_crps_and_hdr,
        seed=12345 + int(seed),
    )

    # Optional S = 4,096 draw-count check (§7.7)
    extra_check = None
    if config.n_draws_extra_check > 0 and len(thin_buf.u_glob) >= (config.n_draws_extra_check // n_chains):
        n_pc_ext = int(config.n_draws_extra_check) // n_chains
        ug_ext, uf_ext = thin_buf.extract_uniform(n_pc_ext)
        ev_ext = V2StreamingEvaluator(bundle=bundle, dataset=dataset, nll_only=True)
        ev_ext.add_batch(ug_ext.reshape(-1, d_glob), uf_ext.reshape(-1, k_modes))
        extra_check = ev_ext.finalize_nll_only()

    # Extract N = 8 well-separated warm-start particles for matched P1/P2 (2 per chain from tail half)
    n_tail_start = n_per_chain_eval // 2
    warm_idx = [n_tail_start + (n_per_chain_eval - n_tail_start) // 3, n_per_chain_eval - 1]
    warm_ug = np.concatenate([ug_512[i] for i in warm_idx], axis=0)  # (8, d_glob)
    warm_uf = np.concatenate([uf_512[i] for i in warm_idx], axis=0)  # (8, k_modes)

    wall = time.perf_counter() - t0
    mem = get_gpu_memory_stats_mb()
    achieved_eevpd = float(np.mean(eevpd_chunks)) if eevpd_chunks else float("nan")

    metrics.update(
        {
            "sampler": "MCLMC_MN2",
            "n_chains": n_chains,
            "active_dim_k": int(k_total),
            "k_modes": int(k_modes),
            "eps_prod": float(eps_j),
            "L_prod": float(L_joint),
            "achieved_eevpd": achieved_eevpd,
            "eevpd_below_1e6": bool(math.isfinite(achieved_eevpd) and achieved_eevpd <= config.desired_eevpd),
            "mean_nonan_frac": float(np.mean(nonan_chunks)) if nonan_chunks else 1.0,
            "stage1_steps_per_chain": int(s1_steps_done),
            "prod_steps_per_chain": int(prod_steps_per_chain),
            "warmup_grad_evals": int(warmup_grad_evals),
            "prod_grad_evals": int(prod_grad_evals),
            "total_grad_evals": int(total_grad_evals),
            "stop_reason": stop_reason,
            "hit_eval_cap": bool(stop_reason == "grad_eval_cap"),
            "warmup_wall_seconds": float(warmup_wall),
            "wall_seconds": float(wall),
            "peak_gpu_mb": float(mem["peak_bytes_in_use_mb"]),
            "mcmc_diagnostics": diag,
            "var_glob_welford": var_glob_welford.tolist(),
            "var_glob_prod": var_glob_prod.tolist(),
            # Host arrays popped before JSON serialization
            "warm_bank_u_glob": warm_ug,
            "warm_bank_u_field": warm_uf,
            "extra_draw_check": extra_check,
        }
    )
    return metrics
