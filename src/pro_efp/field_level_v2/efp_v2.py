"""Persistent-particle EFP (P1, P2) and independent P-fresh verification chains for Prototype Spec v2 (§6.2, §7, §8).

Implements:
  - Full-batch synchronous N = 8 persistent-particle EFP with L_lf = 2 inner pHMC transitions,
    purely diagonal c-scaled Fourier--Kaiser + global kinetic mass matrix (no upper cap on c),
    supporting both Pair 1 (P1, fixed sigma = 1.0) and Pair 2 (P2, inferred sigma_eps ~ U(0.8, 10.0)).
  - Exact non-stationary Robbins--Monro log-step control for t <= floor(T/3), strictly frozen
    for all t > floor(T/3).
  - Exact post-burn-in equal-weight arithmetic dual average s_bar strictly over t in (floor(2T/3), T],
    cleanly reset at t = floor(2T/3) + 1 (zero s_0 weight).
  - Short-window EMA validation NLL trajectory logged every 1,000 steps on I_val (free of s_0 floor).
  - Streaming S = 512 (64 snapshots x 8 particles) — and optional S = 4,096 (512 x 8) — P-bank
    evaluation over t in (floor(2T/3), T].
  - Full resumability checkpoint saving particle states, eps_T, s_T, s_bar, s_ema, log_mu_bank,
    step_t, tail_count, and JAX PRNG key data.
  - Dedicated P-fresh 4-chain Metropolis-adjusted pHMC evaluator targeting frozen E_{s_bar} with
    per-target step-size & diagonal Welford mass-matrix warmup, stopping at min ESS >= 100 on
    globals or 10^5 grad evals/chain (4e5 total), thinned to S = 512 (128/chain) and computing D_fp.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import time
from typing import Any, Callable, Dict, List, NamedTuple, Optional, Tuple

import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np

from pro_efp.field_level.jax_setup import get_gpu_memory_stats_mb
from pro_efp.field_level.samplers import init_dual_avg, update_dual_avg
from pro_efp.field_level_v2.bayes_mclmc import _UniformThinBuffer
from pro_efp.field_level_v2.eval_v2 import (
    V2StreamingEvaluator,
    compute_global_rhat_ess_v2,
)
from pro_efp.field_level_v2.model_v2 import (
    V2Dataset,
    V2DiagPrecond,
    V2ModelBundle,
    V2ParamState,
    build_v2_diag_precond,
    compute_kaiser_lambda_active,
    diag_kinetic_energy_f64,
    kaiser_wiener_init_v2,
    sample_diag_momentum_with_ke,
    u_glob_batch_to_physical_np_v2,
)


@dataclass(frozen=True)
class EFPv2Config:
    c_val: float
    n_steps: int = 100_000
    n_particles: int = 8
    l_lf: int = 2
    gain_a: float = 2.0
    gain_b: float = 500.0
    ema_window: float = 200.0
    log_every: int = 1000
    eps_init: float = 0.25
    target_accept: float = 0.65
    rm_eta0: float = 0.05
    rm_scale_t: float = 2000.0
    n_draws_bank: int = 512          # 64 snapshots x 8 particles
    n_draws_bank_extra: int = 0      # 4096 (512 snapshots x 8) for Tier 1 check (§7.7)
    exec_mode: str = "auto"          # "auto", "vmap", "scan"


class EFPv2State(NamedTuple):
    """Persistent GPU state for v2 EFP (float32 active particle bank + 4 float64 dual arrays)."""

    bank: V2ParamState         # u_glob: (N, d_g) f64, u_field: (N, k_modes) f32
    s: jnp.ndarray             # (M, M, M) float64 dual log-expectation s_t
    s_tail: jnp.ndarray        # (M, M, M) float64 post-burn-in equal-weight tail average s_bar
    s_ema: jnp.ndarray         # (M, M, M) float64 short-window EMA (free of s_0 floor)
    log_mu_bank: jnp.ndarray   # (M, M, M) float64 latest bank log-mean
    log_eps: jnp.ndarray       # float64 scalar log step size
    step_t: jnp.ndarray        # int64 outer step counter (0..T)
    tail_count: jnp.ndarray    # int64 number of tail iterates in s_tail


def compute_bank_log_mu_v2(
    bundle: V2ModelBundle,
    bank: V2ParamState,
    exec_mode: str = "vmap",
) -> jnp.ndarray:
    """Compute log_mu_bank = logsumexp_m ell_i(theta^{(m)}) - log(N) in strict float64."""
    N = int(bank.u_glob.shape[0])
    M = bundle.M
    log_N = math.log(float(N))

    if exec_mode == "vmap":
        @jax.jit
        def _eval_vmap(b: V2ParamState) -> jnp.ndarray:
            ells = jax.vmap(bundle.ell_only_tv)(b)
            return jax.scipy.special.logsumexp(ells, axis=0) - log_N

        return _eval_vmap(bank)

    @jax.jit
    def _eval_scan(b: V2ParamState) -> jnp.ndarray:
        def body(acc_lse, q_i):
            return jnp.logaddexp(acc_lse, bundle.ell_only_tv(q_i)), None

        lse, _ = jax.lax.scan(body, jnp.full((M, M, M), -jnp.inf, dtype=jnp.float64), b)
        return lse - log_N

    return _eval_scan(bank)


def init_efp_v2_state(
    bundle: V2ModelBundle,
    init_bank: V2ParamState,
    eps_init: float = 0.25,
    exec_mode: str = "vmap",
) -> EFPv2State:
    """Safe interior dual initialization s_0 (§6.2) + floor-free short-window s_ema."""
    log_mu0 = compute_bank_log_mu_v2(bundle, init_bank, exec_mode=exec_mode)
    log_half = math.log(0.5)
    floor_term = log_half + bundle.ell_max - math.log(100.0)
    s0 = jnp.logaddexp(log_half + log_mu0, floor_term)
    return EFPv2State(
        bank=init_bank,
        s=s0,
        s_tail=jnp.zeros_like(s0),
        s_ema=log_mu0,  # strictly free of s_0 floor weight (§8)
        log_mu_bank=log_mu0,
        log_eps=jnp.float64(math.log(max(float(eps_init), 1.0e-5))),
        step_t=jnp.int64(0),
        tail_count=jnp.int64(0),
    )


def save_efp_v2_checkpoint(path: Path, state: EFPv2State, rng_key: jax.Array) -> None:
    """Save full resumable EFP state atomically (§6.2 Resumability)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez(
        tmp,
        bank_u_glob=np.asarray(state.bank.u_glob, dtype=np.float64),
        bank_u_field=np.asarray(state.bank.u_field, dtype=np.float32),
        s_T=np.asarray(state.s, dtype=np.float64),
        s_bar=np.asarray(state.s_tail, dtype=np.float64),
        s_ema=np.asarray(state.s_ema, dtype=np.float64),
        log_mu_bank=np.asarray(state.log_mu_bank, dtype=np.float64),
        eps_T=np.asarray(float(jnp.exp(state.log_eps)), dtype=np.float64),
        step_t=np.asarray(int(state.step_t), dtype=np.int64),
        tail_count=np.asarray(int(state.tail_count), dtype=np.int64),
        rng_key_data=np.asarray(jr.key_data(rng_key)),
    )
    tmp.replace(path)


def load_efp_v2_checkpoint(path: Path) -> Tuple[EFPv2State, jax.Array]:
    """Restore full resumable EFP state and RNG key from disk."""
    d = np.load(path)
    state = EFPv2State(
        bank=V2ParamState(
            u_glob=jnp.asarray(d["bank_u_glob"], dtype=jnp.float64),
            u_field=jnp.asarray(d["bank_u_field"], dtype=jnp.float32),
        ),
        s=jnp.asarray(d["s_T"], dtype=jnp.float64),
        s_tail=jnp.asarray(d["s_bar"], dtype=jnp.float64),
        s_ema=jnp.asarray(d["s_ema"], dtype=jnp.float64),
        log_mu_bank=jnp.asarray(d["log_mu_bank"], dtype=jnp.float64),
        log_eps=jnp.float64(math.log(max(float(d["eps_T"]), 1.0e-5))),
        step_t=jnp.int64(int(d["step_t"])),
        tail_count=jnp.int64(int(d["tail_count"])),
    )
    rng_key = jr.wrap_key_data(jnp.asarray(d["rng_key_data"]))
    return state, rng_key


def _make_efp_v2_particle_step(
    bundle: V2ModelBundle,
    precond: V2DiagPrecond,
    c_val: float,
    l_lf: int,
):
    """Build single-particle purely diagonal pHMC transition against frozen s_t (1 + L_lf vg calls)."""
    frozen_g = bundle.frozen_u_glob is not None

    def pot_aux(q: V2ParamState, s_f64: jnp.ndarray):
        return bundle.potential_pro_with_ell(q, s_f64, c_val)

    vg_aux = jax.value_and_grad(pot_aux, argnums=0, has_aux=True)

    def step_one(
        q_cur: V2ParamState,
        key: jax.Array,
        s_f64: jnp.ndarray,
        eps: jnp.ndarray,
    ) -> Tuple[V2ParamState, jnp.ndarray, jnp.ndarray]:
        k_mom, k_acc = jr.split(key)
        p0, k0 = sample_diag_momentum_with_ke(k_mom, precond, frozen_globals=frozen_g)

        (e0, ell0), g0 = vg_aux(q_cur, s_f64)
        h0 = e0 + k0

        eps64 = eps.astype(jnp.float64)
        eps32 = eps.astype(jnp.float32)
        half64 = 0.5 * eps64
        half32 = jnp.float32(0.5) * eps32

        p_g = p0.u_glob if frozen_g else (p0.u_glob - half64 * g0.u_glob)
        p_f = (p0.u_field - half32 * g0.u_field.astype(jnp.float32)).astype(jnp.float32)

        q_p, pg_p, pf_p = q_cur, p_g, p_f
        e_p, ell_p = e0, ell0
        for step_idx in range(l_lf):
            u_g_n = q_p.u_glob if frozen_g else (q_p.u_glob + eps64 * (pg_p * precond.inv_m_glob))
            u_f_n = (q_p.u_field + eps32 * (pf_p * precond.inv_m_field)).astype(jnp.float32)
            q_n = V2ParamState(u_glob=u_g_n, u_field=u_f_n)
            (e_n, ell_n), g_n = vg_aux(q_n, s_f64)
            is_last = step_idx == (l_lf - 1)
            m64 = half64 if is_last else eps64
            m32 = half32 if is_last else eps32
            pg_p = pg_p if frozen_g else (pg_p - m64 * g_n.u_glob)
            pf_p = (pf_p - m32 * g_n.u_field.astype(jnp.float32)).astype(jnp.float32)
            q_p, e_p, ell_p = q_n, e_n, ell_n

        k_p = diag_kinetic_energy_f64(
            V2ParamState(u_glob=pg_p, u_field=pf_p), precond, frozen_globals=frozen_g
        )
        h_p = e_p + k_p

        log_a = h0 - h_p
        valid = (
            jnp.isfinite(log_a)
            & jnp.isfinite(e_p)
            & jnp.all(jnp.isfinite(q_p.u_glob))
            & jnp.all(jnp.isfinite(q_p.u_field))
        )
        acc_prob = jnp.where(valid, jnp.minimum(1.0, jnp.exp(jnp.minimum(log_a, 0.0))), 0.0)
        accept = jr.uniform(k_acc, dtype=jnp.float64) < acc_prob

        q_next = V2ParamState(
            u_glob=jnp.where(accept, q_p.u_glob, q_cur.u_glob),
            u_field=jnp.where(accept, q_p.u_field, q_cur.u_field),
        )
        ell_next = jnp.where(accept, ell_p, ell0)
        return q_next, ell_next, acc_prob

    return step_one


def _build_efp_v2_bank_step(
    step_one: Callable,
    M: int,
    n_particles: int,
    exec_mode: str,
):
    log_N = math.log(float(n_particles))

    if exec_mode == "vmap":
        def step_bank(bank: V2ParamState, key: jax.Array, s_f64: jnp.ndarray, eps: jnp.ndarray):
            ks = jr.split(key, n_particles)
            q_n, ells_n, accs = jax.vmap(
                lambda q_i, k_i: step_one(q_i, k_i, s_f64, eps)
            )(bank, ks)
            log_mu = jax.scipy.special.logsumexp(ells_n, axis=0) - log_N
            return q_n, log_mu, jnp.mean(accs)

        return step_bank

    if exec_mode == "scan":
        def step_bank(bank: V2ParamState, key: jax.Array, s_f64: jnp.ndarray, eps: jnp.ndarray):
            ks = jr.split(key, n_particles)

            def body(carry, inp):
                acc_lse, acc_sum = carry
                q_i, k_i = inp
                q_n, ell_n, a_n = step_one(q_i, k_i, s_f64, eps)
                return (jnp.logaddexp(acc_lse, ell_n), acc_sum + a_n), q_n

            init_c = (jnp.full((M, M, M), -jnp.inf, dtype=jnp.float64), jnp.float64(0.0))
            (lse_tot, acc_tot), q_next = jax.lax.scan(body, init_c, (bank, ks))
            return q_next, lse_tot - log_N, acc_tot / float(n_particles)

        return step_bank

    raise ValueError(f"Unknown exec_mode={exec_mode!r}")


def _resolve_v2_chunk_size(
    n_steps: int,
    log_every: int,
    max_snapshots_needed: int,
) -> int:
    tail_len = max(int(n_steps) - (2 * int(n_steps)) // 3, 1)
    max_chunk = min(100, max(tail_len // max(int(max_snapshots_needed), 1), 1))
    g = math.gcd(int(n_steps), int(log_every))
    for c in range(min(g, max_chunk), 0, -1):
        if g % c == 0:
            return c
    return 1


def _choose_tail_snapshots(
    t_tail_start: int,
    n_steps: int,
    chunk_size: int,
    n_snapshots: int,
) -> List[int]:
    """Select exactly `n_snapshots` evenly spaced chunk-aligned steps in (t_tail_start, n_steps]."""
    first_mult = ((t_tail_start + 1 + chunk_size - 1) // chunk_size) * chunk_size
    cands = list(range(first_mult, n_steps + 1, chunk_size))
    if not cands or cands[-1] != n_steps:
        cands.append(n_steps)
    if len(cands) <= n_snapshots:
        return cands
    idx = np.round(np.linspace(0, len(cands) - 1, int(n_snapshots))).astype(int)
    # Guarantee exact uniqueness when len(cands) >= n_snapshots
    idx = np.unique(idx)
    return [cands[i] for i in idx]


def run_efp_v2(
    bundle: V2ModelBundle,
    dataset: V2Dataset,
    init_bank: V2ParamState,
    precond: V2DiagPrecond,
    config: EFPv2Config,
    seed: int = 0,
    checkpoint_path: Optional[Path] = None,
    resume_from: Optional[Path] = None,
    compute_crps_and_hdr: bool = True,
) -> Dict[str, Any]:
    """Execute Section 6.2 persistent-particle EFP and stream P-bank evaluation (§7, §8)."""
    t0 = time.perf_counter()
    M = bundle.M
    T = int(config.n_steps)
    N = int(config.n_particles)
    exec_mode = ("vmap" if M <= 64 else "scan") if config.exec_mode == "auto" else config.exec_mode

    adapt_end_t = T // 3      # t <= floor(T/3) adapts eps_t; t > floor(T/3) strictly frozen (§6.2)
    tail_start_t = (2 * T) // 3  # equal-weight tail average strictly over t in (floor(2T/3), T] (§6.2)

    n_snap_main = max(int(config.n_draws_bank) // N, 1)
    n_snap_ext = max(int(config.n_draws_bank_extra) // N, 1) if config.n_draws_bank_extra > 0 else 0
    chunk_size = _resolve_v2_chunk_size(T, config.log_every, max(n_snap_main, n_snap_ext))
    snap_main_set = set(_choose_tail_snapshots(tail_start_t, T, chunk_size, n_snap_main))
    snap_extra_set: set[int] = set()
    if n_snap_ext > 0:
        snap_extra_set = set(_choose_tail_snapshots(tail_start_t, T, chunk_size, n_snap_ext))

    # Build fused chunk kernel
    step_one = _make_efp_v2_particle_step(bundle, precond, config.c_val, config.l_lf)
    step_bank = _build_efp_v2_bank_step(step_one, M, N, exec_mode)

    beta_ema = 1.0 / float(config.ema_window)
    log_beta = math.log(beta_ema)
    log_1m_beta = math.log(1.0 - beta_ema)
    gain_a = float(config.gain_a)
    gain_b = float(config.gain_b)
    rm_eta0 = float(config.rm_eta0)
    rm_scale_t = float(config.rm_scale_t)
    target_acc = float(config.target_accept)
    log_eps_lo = math.log(1.0e-5)
    log_eps_hi = math.log(2.0)

    @jax.jit
    def _run_chunk(state0: EFPv2State, rng_key: jax.Array):
        def body(st: EFPv2State, local_idx: jnp.ndarray):
            t_cur = st.step_t  # 0-indexed t in {0, ..., T-1}
            t_f = t_cur.astype(jnp.float64)
            k_step = jr.fold_in(rng_key, local_idx)
            eps_c = jnp.exp(st.log_eps)

            bank_n, log_mu_n, mean_acc = step_bank(st.bank, k_step, st.s, eps_c)

            # Synchronous outer dual update with alpha_t = 2 / (t + 500) (§6.2)
            alpha_t = gain_a / (t_f + gain_b)
            s_n = jnp.logaddexp(jnp.log1p(-alpha_t) + st.s, jnp.log(alpha_t) + log_mu_n)

            # Short-window EMA (free of s_0 floor) for G_ema and online NLL_val (§8)
            s_ema_n = jnp.logaddexp(log_1m_beta + st.s_ema, log_beta + log_mu_n)

            # Non-stationary Robbins-Monro step-size adaptation for t <= floor(T/3), frozen after (§6.2)
            eta_t = rm_eta0 / jnp.sqrt(1.0 + t_f / rm_scale_t)
            log_eps_adapt = jnp.clip(
                st.log_eps + eta_t * (mean_acc - target_acc), log_eps_lo, log_eps_hi
            )
            log_eps_n = jnp.where(t_cur <= adapt_end_t, log_eps_adapt, st.log_eps)

            # Equal-weight arithmetic tail average strictly over t1 = t + 1 in (floor(2T/3), T]
            t_next = t_cur + jnp.int64(1)
            is_first_tail = t_next == jnp.int64(tail_start_t + 1)
            is_in_tail = t_next > jnp.int64(tail_start_t + 1)
            k_next = st.tail_count + jnp.int64(1)
            kf = jnp.maximum(k_next.astype(jnp.float64), 2.0)
            s_tail_upd = jnp.logaddexp(
                jnp.log((kf - 1.0) / kf) + st.s_tail,
                jnp.log(1.0 / kf) + s_n,
            )
            s_tail_n = jnp.where(
                is_first_tail,
                s_n,
                jnp.where(is_in_tail, s_tail_upd, st.s_tail),
            )
            tail_count_n = jnp.where(
                is_first_tail,
                jnp.int64(1),
                jnp.where(is_in_tail, k_next, st.tail_count),
            )

            st_n = EFPv2State(
                bank=bank_n,
                s=s_n,
                s_tail=s_tail_n,
                s_ema=s_ema_n,
                log_mu_bank=log_mu_n,
                log_eps=log_eps_n,
                step_t=t_next,
                tail_count=tail_count_n,
            )
            return st_n, mean_acc

        st_f, accs = jax.lax.scan(body, state0, jnp.arange(chunk_size))
        return st_f, jnp.mean(accs)

    # Zero-cost online diagnostic kernel (§8)
    mask_tr = bundle.train_view.mask_train
    mask_val = bundle.train_view.mask_val
    inv_ntr = 1.0 / float(bundle.train_view.n_train)
    inv_nval = 1.0 / float(bundle.train_view.n_val)

    @jax.jit
    def _compute_online_diag(st: EFPv2State):
        diff = jnp.where(mask_tr, st.s_ema - st.s, 0.0)
        breg = jnp.where(mask_tr, jnp.expm1(jnp.clip(diff, -500.0, 500.0)) - diff, 0.0)
        g_ema = jnp.sum(breg) * inv_ntr
        # Short-window bank mixture validation NLL (free of s_0 floor weight, §8)
        nll_val_ema = -jnp.sum(jnp.where(mask_val, st.s_ema, 0.0)) * inv_nval
        nll_val_dual = -jnp.sum(jnp.where(mask_val, st.s, 0.0)) * inv_nval
        return g_ema, nll_val_ema, nll_val_dual

    # Initialize or resume
    if resume_from is not None and resume_from.exists():
        state, key = load_efp_v2_checkpoint(resume_from)
    else:
        key = jr.key(91_000 + int(seed) * 53 + M * 13 + int(round(config.c_val * 100)))
        state = init_efp_v2_state(bundle, init_bank, eps_init=config.eps_init, exec_mode=exec_mode)

    ev_main = V2StreamingEvaluator(bundle=bundle, dataset=dataset, nll_only=False)
    ev_extra = (
        V2StreamingEvaluator(bundle=bundle, dataset=dataset, nll_only=True)
        if config.n_draws_bank_extra > 0
        else None
    )

    vg_per_outer = N * (1 + config.l_lf)
    total_vg = N  # initial log_mu0
    history: List[Dict[str, Any]] = []
    acc_window: List[float] = []
    eps_frozen_recorded: Optional[float] = None

    # Log step 0
    g0, nv_ema0, nv_dual0 = _compute_online_diag(state)
    history.append(
        {
            "step": int(state.step_t),
            "G_ema": float(g0),
            "nll_val_ema": float(nv_ema0),
            "nll_val_dual": float(nv_dual0),
            "accept_rate": float("nan"),
            "eps": float(jnp.exp(state.log_eps)),
            "wall_seconds": float(time.perf_counter() - t0),
            "total_grad_evals": int(total_vg),
        }
    )

    while int(state.step_t) < T:
        key, k_ch = jr.split(key)
        state, mean_acc_j = _run_chunk(state, k_ch)
        jax.block_until_ready(mean_acc_j)
        cur_step = int(state.step_t)
        acc_val = float(mean_acc_j)
        acc_window.append(acc_val)
        total_vg += chunk_size * vg_per_outer

        if eps_frozen_recorded is None and cur_step > adapt_end_t:
            eps_frozen_recorded = float(jnp.exp(state.log_eps))

        if cur_step in snap_main_set:
            ev_main.add_batch(state.bank.u_glob, state.bank.u_field)
        if ev_extra is not None and cur_step in snap_extra_set:
            ev_extra.add_batch(state.bank.u_glob, state.bank.u_field)

        if cur_step % config.log_every == 0 or cur_step == T:
            g_ema, nv_ema, nv_dual = _compute_online_diag(state)
            history.append(
                {
                    "step": cur_step,
                    "G_ema": float(g_ema),
                    "nll_val_ema": float(nv_ema),
                    "nll_val_dual": float(nv_dual),
                    "accept_rate": float(np.mean(acc_window)),
                    "eps": float(jnp.exp(state.log_eps)),
                    "wall_seconds": float(time.perf_counter() - t0),
                    "total_grad_evals": int(total_vg),
                }
            )
            acc_window.clear()

    if checkpoint_path is not None:
        save_efp_v2_checkpoint(checkpoint_path, state, key)

    s_bar_np = np.asarray(state.s_tail, dtype=np.float64)
    bank_metrics = ev_main.finalize(
        s_bar_for_fp=s_bar_np,
        compute_crps_and_hdr=compute_crps_and_hdr,
        seed=22345 + int(seed),
    )
    extra_check = ev_extra.finalize_nll_only() if ev_extra is not None else None

    wall = time.perf_counter() - t0
    mem = get_gpu_memory_stats_mb()
    eps_final = float(jnp.exp(state.log_eps))
    eps_frozen = eps_final if eps_frozen_recorded is None else eps_frozen_recorded

    # Tail acceptance average over t > floor(T/3)
    tail_accs = [h["accept_rate"] for h in history if h["step"] > adapt_end_t and math.isfinite(h["accept_rate"])]
    mean_tail_acc = float(np.mean(tail_accs)) if tail_accs else float("nan")

    bank_metrics.update(
        {
            "sampler": "EFP_pHMC_bank",
            "c_val": float(config.c_val),
            "n_steps": T,
            "n_particles": N,
            "l_lf": int(config.l_lf),
            "adapt_end_step": int(adapt_end_t),
            "tail_start_step": int(tail_start_t),
            "tail_count": int(state.tail_count),
            "eps_frozen": float(eps_frozen),
            "eps_final": float(eps_final),
            "mean_tail_accept": mean_tail_acc,
            "final_G_ema": float(history[-1]["G_ema"]),
            "final_nll_val_ema": float(history[-1]["nll_val_ema"]),
            "total_grad_evals": int(total_vg),
            "wall_seconds": float(wall),
            "ms_per_outer_step": 1000.0 * wall / max(float(T), 1.0),
            "peak_gpu_mb": float(mem["peak_bytes_in_use_mb"]),
            "history": history,
            "s_bar": s_bar_np,
            "extra_draw_check": extra_check,
        }
    )
    return bank_metrics


# ---------------------------------------------------------------------------
# Dedicated P-fresh Independent Verification Chains Targeting Frozen E_{s_bar} (§7)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PFreshConfig:
    n_chains: int = 4
    l_lf_warmup: int = 4
    l_lf_prod: int = 8
    warmup_s1_steps: int = 250
    warmup_s2_welford_steps: int = 400
    warmup_s3_retune_steps: int = 200
    prod_chunk_steps: int = 250       # 250 * 8 = 2,000 grad evals / chain / chunk = 8,000 total
    min_prod_steps_per_chain: int = 250
    max_grad_evals_per_chain: int = 100_000  # 4e5 total across 4 chains (§7)
    target_min_ess: float = 100.0
    target_accept: float = 0.65
    eps_init: float = 0.20
    n_draws_eval: int = 512           # 128 per chain
    n_draws_extra_check: int = 0      # 4096 (1,024 per chain) for Tier 1 check (§7.7)


class _PHMCFreshState(NamedTuple):
    q: V2ParamState
    energy: jnp.ndarray
    grad: V2ParamState


def sample_pfresh_phmc(
    bundle: V2ModelBundle,
    dataset: V2Dataset,
    s_bar_f64: np.ndarray,
    c_val: float,
    precond_init: V2DiagPrecond,
    config: PFreshConfig = PFreshConfig(),
    seed: int = 0,
    compute_crps_and_hdr: bool = True,
) -> Dict[str, Any]:
    """Run 4 new independent Metropolis-adjusted pHMC chains on frozen E_{s_bar} (§7)."""
    t0 = time.perf_counter()
    n_chains = int(config.n_chains)
    d_glob = bundle.d_glob
    k_modes = bundle.k_modes
    frozen_g = bundle.frozen_u_glob is not None
    s_bar_j = jnp.asarray(s_bar_f64, dtype=jnp.float64)
    key = jr.key(95_000 + int(seed) * 61 + bundle.M * 19 + int(round(c_val * 100)))

    def pot_only(q: V2ParamState) -> jnp.ndarray:
        e, _ = bundle.potential_pro_with_ell(q, s_bar_j, c_val)
        return e

    vg_fn = jax.value_and_grad(pot_only)

    def _make_step(prec: V2DiagPrecond, l_lf: int):
        def step_one(ch: _PHMCFreshState, k: jax.Array, eps: jnp.ndarray):
            k_mom, k_acc = jr.split(k)
            p0, k0 = sample_diag_momentum_with_ke(k_mom, prec, frozen_globals=frozen_g)
            h0 = ch.energy + k0

            eps64 = eps.astype(jnp.float64)
            eps32 = eps.astype(jnp.float32)
            half64 = 0.5 * eps64
            half32 = jnp.float32(0.5) * eps32

            pg = p0.u_glob if frozen_g else (p0.u_glob - half64 * ch.grad.u_glob)
            pf = (p0.u_field - half32 * ch.grad.u_field.astype(jnp.float32)).astype(jnp.float32)

            def lf_body(carry, idx):
                qc, pgc, pfc = carry
                ug_n = qc.u_glob if frozen_g else (qc.u_glob + eps64 * (pgc * prec.inv_m_glob))
                uf_n = (qc.u_field + eps32 * (pfc * prec.inv_m_field)).astype(jnp.float32)
                qn = V2ParamState(u_glob=ug_n, u_field=uf_n)
                en, gn = vg_fn(qn)
                is_last = idx == (l_lf - 1)
                m64 = jnp.where(is_last, half64, eps64)
                m32 = jnp.where(is_last, half32, eps32)
                pg_n = pgc if frozen_g else (pgc - m64 * gn.u_glob)
                pf_n = (pfc - m32 * gn.u_field.astype(jnp.float32)).astype(jnp.float32)
                return (qn, pg_n, pf_n), (en, gn)

            (qp, pgp, pfp), (e_hist, g_hist) = jax.lax.scan(
                lf_body, (ch.q, pg, pf), jnp.arange(l_lf)
            )
            ep = e_hist[-1]
            gp = V2ParamState(u_glob=g_hist.u_glob[-1], u_field=g_hist.u_field[-1])
            kp = diag_kinetic_energy_f64(
                V2ParamState(u_glob=pgp, u_field=pfp), prec, frozen_globals=frozen_g
            )
            hp = ep + kp

            log_a = h0 - hp
            valid = (
                jnp.isfinite(log_a)
                & jnp.isfinite(ep)
                & jnp.all(jnp.isfinite(qp.u_glob))
                & jnp.all(jnp.isfinite(qp.u_field))
            )
            acc_p = jnp.where(valid, jnp.minimum(1.0, jnp.exp(jnp.minimum(log_a, 0.0))), 0.0)
            accept = jr.uniform(k_acc, dtype=jnp.float64) < acc_p

            q_n = V2ParamState(
                u_glob=jnp.where(accept, qp.u_glob, ch.q.u_glob),
                u_field=jnp.where(accept, qp.u_field, ch.q.u_field),
            )
            e_n = jnp.where(accept, ep, ch.energy)
            g_n = V2ParamState(
                u_glob=jnp.where(accept, gp.u_glob, ch.grad.u_glob),
                u_field=jnp.where(accept, gp.u_field, ch.grad.u_field),
            )
            return _PHMCFreshState(q=q_n, energy=e_n, grad=g_n), acc_p

        return step_one

    def _run_adapt(ch0, prec, l_lf, n_steps, eps_start, rng_k, collect_welford: bool):
        step_one = _make_step(prec, l_lf)
        da0 = init_dual_avg(eps_start)

        @jax.jit
        def _scan(c0, d0, rk):
            wn0 = jnp.float64(0.0)
            wmg0 = jnp.zeros((d_glob,), dtype=jnp.float64)
            wm2g0 = jnp.zeros((d_glob,), dtype=jnp.float64)
            wmf0 = jnp.zeros((k_modes,), dtype=jnp.float64)
            wm2f0 = jnp.zeros((k_modes,), dtype=jnp.float64)

            def body(carry, idx):
                cc, dc, wn, wmg, wm2g, wmf, wm2f = carry
                ks = jr.split(jr.fold_in(rk, idx), n_chains)
                eps_c = jnp.exp(dc.log_eps)
                cn, accs = jax.vmap(lambda c_i, k_i: step_one(c_i, k_i, eps_c))(cc, ks)
                ma = jnp.mean(accs)
                dn = update_dual_avg(dc, ma, target_accept=config.target_accept)

                if collect_welford:
                    bn = jnp.float64(n_chains)
                    wn_n = wn + bn
                    # Globals Welford
                    pg = cn.q.u_glob
                    bg_m = jnp.mean(pg, axis=0)
                    bg_m2 = jnp.sum((pg - bg_m[None, :]) ** 2, axis=0)
                    dg = bg_m - wmg
                    wmg_n = wmg + dg * (bn / wn_n)
                    wm2g_n = wm2g + bg_m2 + (dg * dg) * (wn * bn / wn_n)
                    # Field Welford
                    pf = cn.q.u_field.astype(jnp.float64)
                    bf_m = jnp.mean(pf, axis=0)
                    bf_m2 = jnp.sum((pf - bf_m[None, :]) ** 2, axis=0)
                    df = bf_m - wmf
                    wmf_n = wmf + df * (bn / wn_n)
                    wm2f_n = wm2f + bf_m2 + (df * df) * (wn * bn / wn_n)
                else:
                    wn_n, wmg_n, wm2g_n, wmf_n, wm2f_n = wn, wmg, wm2g, wmf, wm2f

                return (cn, dn, wn_n, wmg_n, wm2g_n, wmf_n, wm2f_n), ma

            fin, acc_h = jax.lax.scan(body, (c0, d0, wn0, wmg0, wm2g0, wmf0, wm2f0), jnp.arange(n_steps))
            return fin, acc_h

        (cf, daf, wnf, _, wm2gf, _, wm2ff), acc_h = _scan(ch0, da0, rng_k)
        jax.block_until_ready(daf.log_eps_bar)
        eps_out = float(jnp.exp(daf.log_eps_bar))
        vg_out = np.asarray(wm2gf / jnp.maximum(wnf - 1.0, 1.0), dtype=np.float64) if collect_welford else None
        vf_out = np.asarray(wm2ff / jnp.maximum(wnf - 1.0, 1.0), dtype=np.float64) if collect_welford else None
        return cf, eps_out, float(np.mean(np.asarray(acc_h[-max(n_steps // 4, 1) :]))), vg_out, vf_out

    # 4 independent chains initialized from masked Kaiser posterior on I_train
    init_q = kaiser_wiener_init_v2(bundle, n_chains=n_chains, seed=seed + 777, jitter_globals=True)
    e0, g0 = jax.jit(jax.vmap(vg_fn))(init_q)
    chains = _PHMCFreshState(q=init_q, energy=e0, grad=g0)
    total_vg = n_chains

    # Stage 1: step-size adaptation
    key, k1 = jr.split(key)
    chains, eps, _, _, _ = _run_adapt(
        chains, precond_init, config.l_lf_warmup, config.warmup_s1_steps, config.eps_init, k1, False
    )
    total_vg += config.warmup_s1_steps * config.l_lf_warmup * n_chains

    # Stage 2: dedicated per-target diagonal Welford mass-matrix adaptation on E_{s_bar}
    key, k2 = jr.split(key)
    chains, eps, _, var_g, var_f = _run_adapt(
        chains, precond_init, config.l_lf_warmup, config.warmup_s2_welford_steps, eps, k2, True
    )
    total_vg += config.warmup_s2_welford_steps * config.l_lf_warmup * n_chains

    lam_kaiser_c = compute_kaiser_lambda_active(bundle, c_val=c_val)
    inv_m_f_ref = 1.0 / np.maximum(lam_kaiser_c, 1.0)
    inv_m_f_adapt = np.clip(var_f, 0.1 * inv_m_f_ref, 10.0 * inv_m_f_ref)
    m_f_adapt = 1.0 / np.maximum(inv_m_f_adapt, 1.0e-8)

    if frozen_g:
        m_g_adapt = np.asarray(precond_init.m_glob, dtype=np.float64)
    else:
        m_g_adapt = 1.0 / np.clip(var_g, 1.0e-5, 10.0)

    precond_adapt = build_v2_diag_precond(
        bundle, c_val=c_val, m_glob=m_g_adapt, m_field=m_f_adapt
    )

    # Stage 3: lock in step size at production L_lf with adapted mass matrix
    key, k3 = jr.split(key)
    chains, eps, acc_w, _, _ = _run_adapt(
        chains, precond_adapt, config.l_lf_prod, config.warmup_s3_retune_steps, eps, k3, False
    )
    total_vg += config.warmup_s3_retune_steps * config.l_lf_prod * n_chains
    warmup_vg = int(total_vg)

    # Production sampling until min ESS >= 100 on globals or max_grad_evals_per_chain (1e5/chain)
    step_prod = _make_step(precond_adapt, config.l_lf_prod)
    eps_prod_j = jnp.float64(eps)
    chunk_steps = int(config.prod_chunk_steps)
    inner_thin = 1 if config.n_draws_extra_check > 0 else 4
    if chunk_steps < inner_thin:
        inner_thin = 1
    n_outer = chunk_steps // inner_thin
    eff_chunk = n_outer * inner_thin

    @jax.jit
    def _prod_chunk(ch0: _PHMCFreshState, rng_k: jax.Array):
        def outer_body(cc, blk_i):
            kb = jr.fold_in(rng_k, blk_i)

            def inner_body(ci, sub_i):
                ks = jr.split(jr.fold_in(kb, sub_i), n_chains)
                cn, accs = jax.vmap(lambda c_c, k_c: step_prod(c_c, k_c, eps_prod_j))(ci, ks)
                return cn, (cn.q.u_glob, jnp.mean(accs))

            c_end, (ug_sub, acc_sub) = jax.lax.scan(inner_body, cc, jnp.arange(inner_thin))
            return c_end, (ug_sub, acc_sub, c_end.q.u_glob, c_end.q.u_field)

        cf, (ug_all, acc_all, snap_ug, snap_uf) = jax.lax.scan(outer_body, ch0, jnp.arange(n_outer))
        return cf, ug_all.reshape((eff_chunk, n_chains, d_glob)), jnp.mean(acc_all), snap_ug, snap_uf

    n_target_pc = max(
        int(math.ceil(config.n_draws_eval / n_chains)),
        int(math.ceil(config.n_draws_extra_check / n_chains)) if config.n_draws_extra_check > 0 else 0,
    )
    thin_buf = _UniformThinBuffer(target_per_chain=n_target_pc)
    glob_chunks: List[np.ndarray] = []
    acc_chunks: List[float] = []
    prod_steps_pc = 0
    prod_vg_pc = 0
    stop_reason = "grad_eval_cap"
    max_vg_pc = int(config.max_grad_evals_per_chain)
    # Track total per-chain grad evals (including warmup) against 10^5 cap, while guaranteeing at least 2 chunks
    warmup_vg_pc = warmup_vg // n_chains

    while (warmup_vg_pc + prod_vg_pc + eff_chunk * config.l_lf_prod <= max_vg_pc) or (
        prod_steps_pc < max(config.min_prod_steps_per_chain, n_target_pc * inner_thin)
        and prod_vg_pc + eff_chunk * config.l_lf_prod <= max_vg_pc
    ):
        key, kc = jr.split(key)
        chains, ug_c, acc_c, s_ug, s_uf = _prod_chunk(chains, kc)
        jax.block_until_ready(acc_c)

        glob_chunks.append(np.asarray(ug_c, dtype=np.float64))
        acc_chunks.append(float(acc_c))
        thin_buf.push_chunk(
            np.asarray(s_ug, dtype=np.float64),
            np.asarray(s_uf, dtype=np.float32),
        )
        prod_steps_pc += eff_chunk
        prod_vg_pc += eff_chunk * config.l_lf_prod
        total_vg += eff_chunk * config.l_lf_prod * n_chains

        if prod_steps_pc >= config.min_prod_steps_per_chain and len(thin_buf.u_glob) >= n_target_pc:
            if frozen_g:
                stop_reason = "frozen_globals_done"
                break
            u_all = np.concatenate(glob_chunks, axis=0)
            phys_c = u_glob_batch_to_physical_np_v2(u_all).transpose(1, 0, 2)
            diag = compute_global_rhat_ess_v2(phys_c, pair=bundle.pair)
            if math.isfinite(diag["min_ess"]) and diag["min_ess"] >= config.target_min_ess:
                stop_reason = "ess_converged"
                break

    u_all_prod = np.concatenate(glob_chunks, axis=0)
    phys_chains = u_glob_batch_to_physical_np_v2(u_all_prod).transpose(1, 0, 2)
    diag = compute_global_rhat_ess_v2(phys_chains, pair=bundle.pair)

    n_pc_eval = int(config.n_draws_eval) // n_chains
    ug_512, uf_512 = thin_buf.extract_uniform(n_pc_eval)
    ev = V2StreamingEvaluator(bundle=bundle, dataset=dataset, nll_only=False)
    ev.add_batch(ug_512.reshape(-1, d_glob), uf_512.reshape(-1, k_modes))
    metrics = ev.finalize(
        s_bar_for_fp=s_bar_f64,
        compute_crps_and_hdr=compute_crps_and_hdr,
        seed=32345 + int(seed),
    )

    extra_check = None
    if config.n_draws_extra_check > 0 and len(thin_buf.u_glob) >= (config.n_draws_extra_check // n_chains):
        n_pc_ext = int(config.n_draws_extra_check) // n_chains
        ug_ext, uf_ext = thin_buf.extract_uniform(n_pc_ext)
        ev_ext = V2StreamingEvaluator(bundle=bundle, dataset=dataset, nll_only=True)
        ev_ext.add_batch(ug_ext.reshape(-1, d_glob), uf_ext.reshape(-1, k_modes))
        extra_check = ev_ext.finalize_nll_only()

    wall = time.perf_counter() - t0
    mem = get_gpu_memory_stats_mb()
    metrics.update(
        {
            "sampler": "pHMC_fresh",
            "c_val": float(c_val),
            "n_chains": n_chains,
            "eps_prod": float(eps),
            "l_lf_prod": int(config.l_lf_prod),
            "mean_accept": float(np.mean(acc_chunks)) if acc_chunks else float("nan"),
            "prod_steps_per_chain": int(prod_steps_pc),
            "warmup_grad_evals": int(warmup_vg),
            "total_grad_evals": int(total_vg),
            "stop_reason": stop_reason,
            "hit_eval_cap": bool(stop_reason == "grad_eval_cap"),
            "wall_seconds": float(wall),
            "peak_gpu_mb": float(mem["peak_bytes_in_use_mb"]),
            "mcmc_diagnostics": diag,
            "extra_draw_check": extra_check,
        }
    )
    return metrics
