"""Full-Batch Persistent-Particle Entropic Fictitious Play (EFP) engine (§5.2 - §5.5).

Strictly enforces:
  - Zero stale coordinates: every outer step updates all M^3 dual coordinates synchronously.
  - N = 8 persistent particles across all grids.
  - Zero persistent N x M^3 feature arrays: state holds only 4 float64 full-mesh arrays
    (`s`, `s_tail`, `s_ema`, `log_mu_bank`) plus the float32 particle bank.
  - Exact disjoint tail-averaged horizon checkpoints (`10k, 20k, 50k, 100k`) using one
    `s_tail` GPU buffer, saving `checkpoint_s_bar_{tau}.npy` and streaming S_traj = 128
    trajectory-bank draws across each averaging window W_tau.
  - Zero-cost online diagnostics every 250 steps: G_ema(z_t), NLL_val^{dual}(t),
    NLL_val^{ema}(t), effective tilt weight mean/p99, MH accept rate, wall time, vg count.
  - Automatic OOM fallback at 128^3 (`vmap` -> `map4` -> `scan`) preserving exact N = 8
    synchronous updates.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from pathlib import Path
import time
from typing import Any, Callable, Dict, List, NamedTuple, Optional, Tuple

import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np

from pro_efp.field_level.jax_setup import get_gpu_memory_stats_mb
from pro_efp.field_level.metrics import StreamingFieldEvaluator
from pro_efp.field_level.model import (
    FieldLevelModelBundle,
    KaiserPrecond,
    ParamState,
    SyntheticDataset,
    apply_inv_mass,
    kinetic_energy_f64,
    sample_momentum_with_ke,
)
from pro_efp.field_level.samplers import init_dual_avg, update_dual_avg


def tail_window_bounds(tau: int) -> Tuple[int, int]:
    """Exact disjoint tail averaging window W_tau = [round(2*tau/3), tau] (§5.3.3).

    Produces exact spec windows:
      10k -> [6667, 10000], 20k -> [13333, 20000],
      50k -> [33333, 50000], 100k -> [66667, 100000].
    """
    t_start = int(round((2.0 * float(tau)) / 3.0))
    t_start = max(1, min(t_start, int(tau)))
    return t_start, int(tau)


@dataclass(frozen=True)
class EFPConfig:
    c_val: float
    n_steps: int = 100_000
    n_particles: int = 8
    n_warmup_steps: int = 500
    l_lf: int = 2
    gain_a: float = 2.0
    gain_b: float = 500.0
    ema_window: float = 200.0
    log_every: int = 250
    target_accept: float = 0.70
    eps_init: float = 0.15
    checkpoints: Tuple[int, ...] = (10_000, 20_000, 50_000, 100_000)
    s_traj_target: int = 128
    exec_mode: str = "auto"  # "auto", "vmap", "map4", "scan"


class EFPState(NamedTuple):
    """Persistent GPU state: float32 particle bank + exactly 4 float64 M^3 dual arrays (§5.5)."""

    bank: ParamState           # u_glob: (N, 6) f64, xi: (N, M, M, M) f32
    s: jnp.ndarray             # (M, M, M) float64 dual log-expectation s_t = log z_t
    s_tail: jnp.ndarray        # (M, M, M) float64 active disjoint tail-average buffer
    s_ema: jnp.ndarray         # (M, M, M) float64 short-window EMA tilde_s_t (W = 200)
    log_mu_bank: jnp.ndarray   # (M, M, M) float64 latest bank log-mean
    step_t: jnp.ndarray        # int64 outer step counter (0..T)
    tail_count: jnp.ndarray    # int64 number of iterates accumulated in active s_tail


def compute_bank_log_mu_no_alloc(
    bundle: FieldLevelModelBundle,
    bank: ParamState,
    exec_mode: str,
) -> jnp.ndarray:
    """Compute log_mu_bank = logsumexp_m ell(q^{(m)}) - log(N) in float64."""
    N = int(bank.u_glob.shape[0])
    M = bundle.M
    log_N = math.log(float(N))

    if exec_mode == "vmap":
        @jax.jit
        def _eval_vmap(b: ParamState) -> jnp.ndarray:
            ells = jax.vmap(bundle.ell_only_tv)(b)
            return jax.scipy.special.logsumexp(ells, axis=0) - log_N
        return _eval_vmap(bank)

    @jax.jit
    def _eval_scan(b: ParamState) -> jnp.ndarray:
        def body(acc_lse, q_i):
            ell_i = bundle.ell_only_tv(q_i)
            return jnp.logaddexp(acc_lse, ell_i), None

        init = jnp.full((M, M, M), -jnp.inf, dtype=jnp.float64)
        lse, _ = jax.lax.scan(body, init, b)
        return lse - log_N

    return _eval_scan(bank)


def init_efp_state_safe(
    bundle: FieldLevelModelBundle,
    init_bank: ParamState,
    exec_mode: str,
) -> EFPState:
    """Safe interior dual initialization s_0 (§5.3.1) and EMA initialization tilde_s_0 (§5.4)."""
    log_mu0 = compute_bank_log_mu_no_alloc(bundle, init_bank, exec_mode=exec_mode)
    log_half = math.log(0.5)
    floor_term = log_half + bundle.ell_max - math.log(100.0)
    s0 = jnp.logaddexp(log_half + log_mu0, floor_term)
    return EFPState(
        bank=init_bank,
        s=s0,
        s_tail=s0,
        s_ema=log_mu0,
        log_mu_bank=log_mu0,
        step_t=jnp.int64(0),
        tail_count=jnp.int64(0),
    )


def _make_efp_particle_step(
    bundle: FieldLevelModelBundle,
    precond: KaiserPrecond,
    c_val: float,
    l_lf: int,
):
    """Build single-particle inner pHMC transition against frozen s_t (1 + L_lf = 3 vg calls, §5.2)."""
    M = bundle.M

    def pot_aux(q: ParamState, s_f64: jnp.ndarray):
        return bundle.potential_pro_with_ell(q, s_f64, c_val)

    vg_aux = jax.value_and_grad(pot_aux, argnums=0, has_aux=True)

    def step_one_particle(
        q_cur: ParamState,
        key: jax.Array,
        s_f64: jnp.ndarray,
        eps: jnp.ndarray,
    ) -> Tuple[ParamState, jnp.ndarray, jnp.ndarray]:
        k_mom, k_acc = jr.split(key)
        p0, k0 = sample_momentum_with_ke(k_mom, precond, M)

        # Initial value_and_grad at current particle against fresh s_t (gives E_0, g_0, ell_0)
        (e0, ell0), g0 = vg_aux(q_cur, s_f64)
        h0 = e0 + k0

        eps64 = eps.astype(jnp.float64)
        eps32 = eps.astype(jnp.float32)
        half_eps64 = 0.5 * eps64
        half_eps32 = jnp.float32(0.5) * eps32

        p_g = p0.u_glob - half_eps64 * g0.u_glob
        p_x = (p0.xi - half_eps32 * g0.xi.astype(jnp.float32)).astype(jnp.float32)

        def lf_body(carry, step_idx):
            q_c, pg_c, px_c = carry
            v_c = apply_inv_mass(ParamState(u_glob=pg_c, xi=px_c), precond)
            q_n = ParamState(
                u_glob=q_c.u_glob + eps64 * v_c.u_glob,
                xi=(q_c.xi + eps32 * v_c.xi).astype(jnp.float32),
            )
            (e_n, ell_n), g_n = vg_aux(q_n, s_f64)
            is_last = step_idx == (l_lf - 1)
            mult64 = jnp.where(is_last, half_eps64, eps64)
            mult32 = jnp.where(is_last, half_eps32, eps32)
            pg_n = pg_c - mult64 * g_n.u_glob
            px_n = (px_c - mult32 * g_n.xi.astype(jnp.float32)).astype(jnp.float32)
            return (q_n, pg_n, px_n), (e_n, ell_n)

        # Avoid allocating (l_lf, M, M, M) by running unrolled loop (l_lf == 2)
        q_p, pg_p, px_p = q_cur, p_g, p_x
        e_p, ell_p = e0, ell0
        for step_idx in range(l_lf):
            (q_p, pg_p, px_p), (e_p, ell_p) = lf_body((q_p, pg_p, px_p), step_idx)

        k_p = kinetic_energy_f64(ParamState(u_glob=pg_p, xi=px_p), precond)
        h_p = e_p + k_p

        log_a = h0 - h_p
        valid = jnp.isfinite(log_a) & jnp.isfinite(e_p) & jnp.all(jnp.isfinite(q_p.u_glob))
        acc_prob = jnp.where(valid, jnp.minimum(1.0, jnp.exp(jnp.minimum(log_a, 0.0))), 0.0)
        accept = jr.uniform(k_acc, dtype=jnp.float64) < acc_prob

        q_next = ParamState(
            u_glob=jnp.where(accept, q_p.u_glob, q_cur.u_glob),
            xi=jnp.where(accept, q_p.xi, q_cur.xi),
        )
        ell_next = jnp.where(accept, ell_p, ell0)
        return q_next, ell_next, acc_prob

    return step_one_particle


def _build_bank_transition(
    step_one_particle: Callable,
    M: int,
    n_particles: int,
    exec_mode: str,
):
    """Advance all N particles synchronously against frozen s_t and reduce to log_mu_bank."""
    log_N = math.log(float(n_particles))

    if exec_mode == "vmap":
        def step_bank(bank: ParamState, key: jax.Array, s_f64: jnp.ndarray, eps: jnp.ndarray):
            ks = jr.split(key, n_particles)
            q_next, ells_next, accs = jax.vmap(
                lambda q_i, k_i: step_one_particle(q_i, k_i, s_f64, eps)
            )(bank, ks)
            log_mu = jax.scipy.special.logsumexp(ells_next, axis=0) - log_N
            return q_next, log_mu, jnp.mean(accs)
        return step_bank

    if exec_mode == "map4":
        if n_particles % 4 != 0:
            raise ValueError(f"map4 requires n_particles divisible by 4, got {n_particles}")
        n_mb = n_particles // 4

        def step_bank(bank: ParamState, key: jax.Array, s_f64: jnp.ndarray, eps: jnp.ndarray):
            ks = jr.split(key, n_particles).reshape((n_mb, 4))
            u_mb = bank.u_glob.reshape((n_mb, 4, -1))
            xi_mb = bank.xi.reshape((n_mb, 4, M, M, M))

            def body(acc_carry, inp):
                acc_lse, acc_sum = acc_carry
                u_b, xi_b, k_b = inp
                q_b, ell_b, a_b = jax.vmap(
                    lambda u_i, x_i, k_i: step_one_particle(
                        ParamState(u_glob=u_i, xi=x_i), k_i, s_f64, eps
                    )
                )(u_b, xi_b, k_b)
                lse_b = jax.scipy.special.logsumexp(ell_b, axis=0)
                return (jnp.logaddexp(acc_lse, lse_b), acc_sum + jnp.sum(a_b)), q_b

            init_carry = (jnp.full((M, M, M), -jnp.inf, dtype=jnp.float64), jnp.float64(0.0))
            (lse_tot, acc_tot), q_out = jax.lax.scan(body, init_carry, (u_mb, xi_mb, ks))
            q_next = ParamState(
                u_glob=q_out.u_glob.reshape((n_particles, -1)),
                xi=q_out.xi.reshape((n_particles, M, M, M)),
            )
            return q_next, lse_tot - log_N, acc_tot / float(n_particles)
        return step_bank

    if exec_mode == "scan":
        def step_bank(bank: ParamState, key: jax.Array, s_f64: jnp.ndarray, eps: jnp.ndarray):
            ks = jr.split(key, n_particles)

            def body(acc_carry, inp):
                acc_lse, acc_sum = acc_carry
                q_i, k_i = inp
                q_n, ell_n, a_n = step_one_particle(q_i, k_i, s_f64, eps)
                return (jnp.logaddexp(acc_lse, ell_n), acc_sum + a_n), q_n

            init_carry = (jnp.full((M, M, M), -jnp.inf, dtype=jnp.float64), jnp.float64(0.0))
            (lse_tot, acc_tot), q_next = jax.lax.scan(body, init_carry, (bank, ks))
            return q_next, lse_tot - log_N, acc_tot / float(n_particles)
        return step_bank

    raise ValueError(f"Unknown exec_mode={exec_mode!r}")


def _build_online_diag_fn(bundle: FieldLevelModelBundle, c_val: float):
    """Build zero-cost online diagnostic kernel (§5.4)."""
    mask_tr = bundle.train_view.mask_train
    mask_val = bundle.train_view.mask_val
    inv_ntr = 1.0 / float(bundle.train_view.n_train)
    inv_nval = 1.0 / float(bundle.train_view.n_val)
    c64 = jnp.float64(c_val)

    @jax.jit
    def compute_diag(state: EFPState) -> Tuple[jnp.ndarray, ...]:
        # 1. Two-timescale EMA Bregman drift G_ema(z_t) on I_train
        diff_ema = jnp.where(mask_tr, state.s_ema - state.s, 0.0)
        breg = jnp.where(mask_tr, jnp.expm1(jnp.clip(diff_ema, -500.0, 500.0)) - diff_ema, 0.0)
        g_ema = jnp.sum(breg) * inv_ntr

        # 2. Online validation NLL (dual s_t and s_ema) on I_val
        nll_val_dual = -jnp.sum(jnp.where(mask_val, state.s, 0.0)) * inv_nval
        nll_val_ema = -jnp.sum(jnp.where(mask_val, state.s_ema, 0.0)) * inv_nval

        # 3. Effective tilt weight summary on I_train: c * exp(log_mu_bank - s_t)
        diff_w = jnp.where(mask_tr, state.log_mu_bank - state.s, -1000.0)
        w_tr = jnp.where(mask_tr, c64 * jnp.exp(jnp.clip(diff_w, -500.0, 500.0)), 0.0)
        w_mean = jnp.sum(w_tr) * inv_ntr
        # Extract training weights for exact p50/p99
        w_valid = jnp.where(mask_tr, w_tr, jnp.nan)
        w_p50 = jnp.nanpercentile(w_valid, 50.0)
        w_p99 = jnp.nanpercentile(w_valid, 99.0)
        return g_ema, nll_val_dual, nll_val_ema, w_mean, w_p50, w_p99

    return compute_diag


def _resolve_chunk_size(n_steps: int, log_every: int, checkpoints: Tuple[int, ...]) -> int:
    """Choose a single static chunk size that evenly divides n_steps, log_every, and checkpoints."""
    g = math.gcd(int(n_steps), int(log_every))
    for tau in checkpoints:
        if tau <= n_steps:
            g = math.gcd(g, int(tau))
    # Cap chunk size at 125 so every W_tau (even 10k: len 3334) has >= 26 boundaries for 16 snapshots
    for cand in (125, 100, 50, 25, 20, 10, 5, 2, 1):
        if g % cand == 0:
            return cand
    return g


def _choose_snapshot_steps(
    t_start: int,
    tau: int,
    chunk_size: int,
    n_snapshots: int,
) -> List[int]:
    """Select `n_snapshots` uniformly spaced chunk-aligned steps inside [t_start, tau]."""
    first_mult = ((t_start + chunk_size - 1) // chunk_size) * chunk_size
    cands = list(range(first_mult, tau + 1, chunk_size))
    if not cands or cands[-1] != tau:
        cands.append(tau)
    if len(cands) <= n_snapshots:
        return cands
    idx = np.unique(np.round(np.linspace(0, len(cands) - 1, n_snapshots)).astype(int))
    return [cands[i] for i in idx]


def run_efp(
    bundle: FieldLevelModelBundle,
    dataset: SyntheticDataset,
    init_bank: ParamState,
    precond: KaiserPrecond,
    config: EFPConfig,
    seed: int = 0,
    checkpoint_dir: Optional[Path] = None,
    evaluate_traj_bank: bool = True,
    compute_crps_and_hdr_traj: bool = True,
    progress_cb: Optional[Callable[[Dict[str, Any]], None]] = None,
) -> Dict[str, Any]:
    """Execute full-batch persistent-particle EFP with frozen-s_0 warmup and disjoint checkpoints.

    Returns dictionary containing:
      - `config`, `exec_mode_used`, `eps_frozen`, `warmup_accept`, `warmup_vg_calls`
      - `history`: list of online diagnostic dicts logged every `config.log_every` steps
      - `checkpoints`: dict mapping `tau` -> `{s_bar_path, traj_metrics, online_at_tau, ...}`
      - `final_bank`: ParamState at T
      - `total_vg_calls`, `wall_seconds`, `peak_gpu_mb`
    """
    t_total_0 = time.perf_counter()
    M = bundle.M
    N = int(config.n_particles)
    if int(init_bank.u_glob.shape[0]) != N:
        raise ValueError(f"Expected init_bank with N={N} particles, got {init_bank.u_glob.shape[0]}")

    # Determine execution mode with deterministic OOM fallback (§5.5)
    if config.exec_mode == "auto":
        candidate_modes = ["vmap"] if M <= 64 else ["scan", "map4", "vmap"]
        # Note: at M=128 our Phase 0 profiling showed `scan` is 1.7x faster AND zero 8xM^3 VRAM!
    else:
        candidate_modes = [config.exec_mode]
        if config.exec_mode == "vmap":
            candidate_modes.extend(["map4", "scan"])
        elif config.exec_mode == "map4":
            candidate_modes.append("scan")

    active_checkpoints = tuple(sorted(tau for tau in config.checkpoints if tau <= config.n_steps))
    if not active_checkpoints or active_checkpoints[-1] != config.n_steps:
        active_checkpoints = active_checkpoints + (config.n_steps,)

    windows = {tau: tail_window_bounds(tau) for tau in active_checkpoints}
    # Verify strict disjointness of averaging windows
    win_list = [windows[tau] for tau in active_checkpoints]
    for i in range(len(win_list) - 1):
        if win_list[i][1] >= win_list[i + 1][0]:
            raise ValueError(
                f"Overlapping tail averaging windows {win_list[i]} and {win_list[i+1]} "
                f"for checkpoints={active_checkpoints}. Single s_tail buffer requires disjoint windows."
            )

    chunk_size = _resolve_chunk_size(config.n_steps, config.log_every, active_checkpoints)
    n_snaps_target = max(1, int(math.ceil(config.s_traj_target / float(N))))
    snapshot_schedule: Dict[int, set] = {
        tau: set(_choose_snapshot_steps(windows[tau][0], tau, chunk_size, n_snaps_target))
        for tau in active_checkpoints
    }

    if checkpoint_dir is not None:
        checkpoint_dir = Path(checkpoint_dir)
        checkpoint_dir.mkdir(parents=True, exist_ok=True)

    step_one = _make_efp_particle_step(bundle, precond, config.c_val, config.l_lf)
    diag_fn = _build_online_diag_fn(bundle, config.c_val)
    beta_ema = 1.0 / float(config.ema_window)
    log_beta_ema = math.log(beta_ema)
    log_1m_beta_ema = math.log1p(-beta_ema)

    key = jr.key(200_000 + int(seed) * 53 + M * 7 + int(round(config.c_val * 100)))

    # Select mode and initialize state + frozen-s_0 warmup (with OOM fallback)
    exec_mode_used = None
    efp_state = None
    step_bank = None
    eps_frozen = config.eps_init
    warmup_accept = float("nan")
    warmup_vg_calls = 0

    last_err = None
    for mode in candidate_modes:
        try:
            state0 = init_efp_state_safe(bundle, init_bank, exec_mode=mode)
            jax.block_until_ready(state0.s)
            sb = _build_bank_transition(step_one, M, N, exec_mode=mode)

            # Frozen-s_0 dual-averaging warmup (§5.2.4)
            key, k_warm = jr.split(key)
            if config.n_warmup_steps > 0:
                da0 = init_dual_avg(config.eps_init)

                @jax.jit
                def _warm_scan(bank0, s0_frozen, da_init, rng_k):
                    def body_lean(carry, idx):
                        b_c, da_c, _ = carry
                        eps_c = jnp.exp(da_c.log_eps)
                        b_n, lmu_n, mean_a = sb(b_c, jr.fold_in(rng_k, idx), s0_frozen, eps_c)
                        da_n = update_dual_avg(da_c, mean_a, target_accept=config.target_accept)
                        return (b_n, da_n, lmu_n), mean_a

                    (b_f, da_f, lmu_f), acc_hist = jax.lax.scan(
                        body_lean, (bank0, da_init, state0.log_mu_bank), jnp.arange(config.n_warmup_steps)
                    )
                    return b_f, da_f, lmu_f, acc_hist

                bank_w, da_f, lmu_w, acc_w = _warm_scan(state0.bank, state0.s, da0, k_warm)
                jax.block_until_ready(da_f.log_eps_bar)
                eps_frozen = float(jnp.exp(da_f.log_eps_bar))
                warmup_accept = float(jnp.mean(acc_w[-max(config.n_warmup_steps // 4, 1) :]))
                warmup_vg_calls = config.n_warmup_steps * N * (1 + config.l_lf)
                # Refresh s_ema to warmed-up bank while keeping safe interior s_0 frozen before t=0
                state0 = state0._replace(bank=bank_w, log_mu_bank=lmu_w, s_ema=lmu_w)

            exec_mode_used = mode
            efp_state = state0
            step_bank = sb
            break
        except Exception as exc:
            msg = str(exc)
            if "RESOURCE_EXHAUSTED" in msg or "Out of memory" in msg:
                last_err = exc
                continue
            raise

    if exec_mode_used is None or efp_state is None or step_bank is None:
        raise RuntimeError(f"All EFP execution modes {candidate_modes} failed OOM: {last_err}")

    # Build single compiled outer chunk kernel (fixed chunk_size, zero recompilations!)
    eps_frozen_j = jnp.float64(eps_frozen)
    gain_a_j = jnp.float64(config.gain_a)
    gain_b_j = jnp.float64(config.gain_b)

    @jax.jit
    def _run_chunk(
        st0: EFPState,
        rng_k: jax.Array,
        win_start: jnp.ndarray,
        win_end: jnp.ndarray,
    ) -> Tuple[EFPState, jnp.ndarray]:
        def outer_body(st: EFPState, idx):
            k_t = jr.fold_in(rng_k, idx)
            bank_n, log_mu_n, mean_a = step_bank(st.bank, k_t, st.s, eps_frozen_j)

            # Harmonic step size alpha_t = a / (t + b) (§5.3.2)
            t_f = st.step_t.astype(jnp.float64)
            alpha_t = jnp.minimum(gain_a_j / (t_f + gain_b_j), 1.0)
            log_alpha = jnp.log(alpha_t)
            log_1m_alpha = jnp.where(alpha_t >= 1.0, -jnp.inf, jnp.log1p(-alpha_t))
            s_n = jnp.where(
                alpha_t >= 1.0,
                log_mu_n,
                jnp.logaddexp(log_1m_alpha + st.s, log_alpha + log_mu_n),
            )

            # Short-window EMA (§5.4)
            s_ema_n = jnp.logaddexp(log_1m_beta_ema + st.s_ema, log_beta_ema + log_mu_n)

            # Disjoint tail-averaging buffer update (§5.3.3)
            t_after = st.step_t + jnp.int64(1)
            is_win_start = t_after == win_start
            in_win_after = (t_after > win_start) & (t_after <= win_end)
            k_win = jnp.where(is_win_start, jnp.int64(1), st.tail_count + jnp.int64(1))
            k_f = jnp.maximum(k_win.astype(jnp.float64), 2.0)
            s_tail_upd = jnp.logaddexp(
                jnp.log(k_f - 1.0) - jnp.log(k_f) + st.s_tail,
                -jnp.log(k_f) + s_n,
            )
            s_tail_n = jnp.where(
                is_win_start,
                s_n,
                jnp.where(in_win_after, s_tail_upd, st.s_tail),
            )
            tail_cnt_n = jnp.where(
                is_win_start,
                jnp.int64(1),
                jnp.where(in_win_after, k_win, st.tail_count),
            )

            st_next = EFPState(
                bank=bank_n,
                s=s_n,
                s_tail=s_tail_n,
                s_ema=s_ema_n,
                log_mu_bank=log_mu_n,
                step_t=t_after,
                tail_count=tail_cnt_n,
            )
            return st_next, mean_a

        st_f, accs = jax.lax.scan(outer_body, st0, jnp.arange(chunk_size))
        return st_f, jnp.mean(accs)

    # Create streaming trajectory-bank evaluators for each active checkpoint
    traj_evaluators: Dict[int, StreamingFieldEvaluator] = {}
    if evaluate_traj_bank:
        for tau in active_checkpoints:
            traj_evaluators[tau] = StreamingFieldEvaluator(
                table=bundle.table,
                grid=bundle.grid,
                dataset=dataset,
                is_b2=False,
                expected_draws=len(snapshot_schedule[tau]) * N,
            )

    # Log t = 0 baseline online diagnostics
    history: List[Dict[str, Any]] = []
    vg_per_outer_step = N * (1 + config.l_lf)
    total_vg_calls = warmup_vg_calls

    g0, nvd0, nve0, wm0, wp50_0, wp99_0 = diag_fn(efp_state)
    history.append(
        {
            "step": 0,
            "G_ema": float(g0),
            "nll_val_dual": float(nvd0),
            "nll_val_ema": float(nve0),
            "tilt_w_mean": float(wm0),
            "tilt_w_p50": float(wp50_0),
            "tilt_w_p99": float(wp99_0),
            "accept_rate": float(warmup_accept),
            "wall_seconds": float(time.perf_counter() - t_total_0),
            "vg_calls": int(total_vg_calls),
        }
    )

    checkpoints_out: Dict[int, Dict[str, Any]] = {}
    n_chunks = config.n_steps // chunk_size
    acc_window_buf: List[float] = []

    def _active_window_for_chunk(step_before: int, step_after: int) -> Tuple[int, int]:
        for tau in active_checkpoints:
            ws, we = windows[tau]
            if not (step_after < ws or (step_before + 1) > we):
                return ws, we
        return -1, -1

    for chunk_idx in range(n_chunks):
        step_before = chunk_idx * chunk_size
        step_after = (chunk_idx + 1) * chunk_size
        ws, we = _active_window_for_chunk(step_before, step_after)

        key, k_chk = jr.split(key)
        efp_state, chunk_acc = _run_chunk(
            efp_state, k_chk, jnp.int64(ws), jnp.int64(we)
        )
        jax.block_until_ready(chunk_acc)
        acc_window_buf.append(float(chunk_acc))
        total_vg_calls += chunk_size * vg_per_outer_step

        # Stream trajectory-bank snapshot if scheduled inside active W_tau
        if evaluate_traj_bank:
            for tau in active_checkpoints:
                if step_after in snapshot_schedule[tau]:
                    traj_evaluators[tau].add_bank_snapshot(efp_state.bank)

        # Log online diagnostics every `config.log_every` steps (or at checkpoints)
        need_log = (step_after % config.log_every == 0) or (step_after in active_checkpoints)
        latest_diag = None
        if need_log:
            g_e, nvd, nve, wm, wp50, wp99 = diag_fn(efp_state)
            latest_diag = {
                "step": int(step_after),
                "G_ema": float(g_e),
                "nll_val_dual": float(nvd),
                "nll_val_ema": float(nve),
                "tilt_w_mean": float(wm),
                "tilt_w_p50": float(wp50),
                "tilt_w_p99": float(wp99),
                "accept_rate": float(np.mean(acc_window_buf)),
                "wall_seconds": float(time.perf_counter() - t_total_0),
                "vg_calls": int(total_vg_calls),
            }
            acc_window_buf.clear()
            if step_after % config.log_every == 0:
                history.append(latest_diag)
            if progress_cb is not None:
                progress_cb(latest_diag)

        # Save disjoint tail-averaged checkpoint at t = tau
        if step_after in active_checkpoints:
            tau = int(step_after)
            s_bar_np = np.asarray(efp_state.s_tail, dtype=np.float64)
            tail_cnt = int(efp_state.tail_count)
            s_bar_path = None
            if checkpoint_dir is not None:
                s_bar_path = checkpoint_dir / f"checkpoint_s_bar_{tau}.npy"
                tmp_p = checkpoint_dir / f"checkpoint_s_bar_{tau}.tmp.npy"
                np.save(tmp_p, s_bar_np)
                tmp_p.replace(s_bar_path)

            traj_metrics = None
            if evaluate_traj_bank:
                traj_metrics = traj_evaluators[tau].finalize(
                    s_bar_for_fp=s_bar_np,
                    compute_crps_and_hdr=compute_crps_and_hdr_traj,
                    seed=54321 + int(seed) + tau,
                )
                # Drop raw draw arrays from JSON-friendly checkpoint summary
                traj_metrics.pop("phys_draws", None)
                traj_metrics.pop("bandpower_5_draws", None)

            checkpoints_out[tau] = {
                "tau": tau,
                "window": list(windows[tau]),
                "tail_count": tail_cnt,
                "s_bar_path": str(s_bar_path) if s_bar_path is not None else None,
                "s_bar_array": None if s_bar_path is not None else s_bar_np,
                "online_at_tau": latest_diag,
                "traj_bank_metrics": traj_metrics,
                "wall_seconds_at_tau": float(time.perf_counter() - t_total_0),
                "vg_calls_at_tau": int(total_vg_calls),
            }

    wall_total = time.perf_counter() - t_total_0
    mem = get_gpu_memory_stats_mb()
    return {
        "c_val": float(config.c_val),
        "n_steps": int(config.n_steps),
        "n_particles": N,
        "exec_mode_used": exec_mode_used,
        "chunk_size": int(chunk_size),
        "eps_frozen": float(eps_frozen),
        "warmup_accept": float(warmup_accept),
        "warmup_vg_calls": int(warmup_vg_calls),
        "total_vg_calls": int(total_vg_calls),
        "wall_seconds": float(wall_total),
        "ms_per_outer_step": 1000.0 * wall_total / max(float(config.n_steps), 1.0),
        "peak_gpu_mb": float(mem["peak_bytes_in_use_mb"]),
        "history": history,
        "checkpoints": checkpoints_out,
        "final_bank": efp_state.bank,
        "final_s": np.asarray(efp_state.s, dtype=np.float64),
    }
