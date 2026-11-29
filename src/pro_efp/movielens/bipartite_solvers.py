"""Equal-wall-time & step-checkpointed solvers for MovieLens-1M PrO-EFP follow-up experiments:
  1. Bipartite-EFP: Per-user (I x 11D) & per-item (J x 11D) Block-HMC inside PrO-EFP,
     with per-node dual-averaged step sizes, rotation-invariant within-particle Welford RMS
     metric, symmetric step-size jitter, and zero-cost gauge Moves 3--4.
  2. PS-MCMC-Bipartite-PiG: Exact 1-to-1 matched-kernel Particle-in-Gibbs targeting Pi_{n,N},
     using the identical 11D per-user/per-item Block-HMC, per-node dual averaging, Welford RMS,
     jitter, and gauge Moves 3--4.
  3. Timed equal-budget runners for canonical EFP-HMC-Only and PS-MCMC-Joint.

All solvers share `_PrefixWindowTracker`, guaranteeing identical wall-clock exclusion of JIT
compilation, identical frozen adaptation deadlines, identical last-third [2B/3, B] cloud windows,
and exports of z_bar (last third), z_short_avg (last 10%), z_final (last iterate), and final bank.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
import math
import time
from typing import Any, Dict, List, NamedTuple, Optional, Sequence, Tuple

import numpy as np

from pro_efp.movielens import configure_jax_movielens

configure_jax_movielens()

import jax
import jax.numpy as jnp
import jax.random as jr

from pro_efp.movielens.data import MovieLensDataset
from pro_efp.movielens.kernels import (
    DualAvgState,
    WelfordPerParticleState,
    _pytree_dot,
    _sample_unit_momenta,
    bipartite_block_hmc_step_pro_tilt,
    bipartite_block_hmc_step_ps_cond,
    finalize_welford_sigma,
    gauge_move3_shift_and_translations,
    gauge_move4_per_factor_scale,
    hmc_step_pro_tilt,
    init_dual_avg,
    init_dual_avg_vec,
    init_welford_per_particle,
    update_dual_avg,
    update_dual_avg_vec,
    update_welford_per_particle,
)
from pro_efp.movielens.model import (
    INV_SQRT2PI,
    DeviceEdges,
    OrdinalParams,
    PriorSpec,
    build_train_val_test_edges,
    latent_scores,
    log_prior,
    ordinal_all_class_probs,
    ordinal_prob_from_scores,
    sample_prior,
    sparse_backprop_from_edge_weights,
)


# ---------------------------------------------------------------------------
# Exact Prefix-Sum Checkpoint Tracker (Wall-Clock or Step-Count Windows)
# ---------------------------------------------------------------------------


class _PrefixWindowTracker:
    """Extracts exact [2/3 * B, B] last-third cloud averages and [0.90 * B, B] short-window z
    averages for multiple checkpoints B inside a single continuous run via prefix sums.
    """

    def __init__(self, targets: Sequence[float], mode: str = "wall"):
        assert mode in ("wall", "steps")
        self.mode = mode
        self.targets = sorted(float(t) for t in targets)
        self.third_snaps: Dict[float, Dict[str, Any]] = {}
        self.short_snaps: Dict[float, Dict[str, Any]] = {}
        self.completed: Dict[float, Dict[str, Any]] = {}

    @property
    def max_target(self) -> float:
        return self.targets[-1]

    @property
    def all_done(self) -> bool:
        return len(self.completed) == len(self.targets)

    def update(
        self,
        metric_val: float,
        step: int,
        elapsed_s: float,
        P_val_cum: np.ndarray,
        P_test_cum: np.ndarray,
        pred_cnt: int,
        z_cum: np.ndarray,
        z_cnt: int,
        z_cur: np.ndarray,
        bank_np: Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
        extra: Optional[Dict[str, Any]] = None,
    ) -> List[float]:
        newly_done: List[float] = []
        for B in self.targets:
            lo_third = (2.0 / 3.0) * B
            lo_short = 0.90 * B
            if (B not in self.third_snaps) and (metric_val >= lo_third):
                self.third_snaps[B] = {
                    "P_val": P_val_cum.copy(),
                    "P_test": P_test_cum.copy(),
                    "pred_cnt": int(pred_cnt),
                    "z_cum": z_cum.copy(),
                    "z_cnt": int(z_cnt),
                    "step": int(step),
                    "elapsed_s": float(elapsed_s),
                }
            if (B not in self.short_snaps) and (metric_val >= lo_short):
                self.short_snaps[B] = {
                    "z_cum": z_cum.copy(),
                    "z_cnt": int(z_cnt),
                    "step": int(step),
                    "elapsed_s": float(elapsed_s),
                }
            if (B not in self.completed) and (metric_val >= B):
                s3 = self.third_snaps.get(B)
                ss = self.short_snaps.get(B)
                if s3 is not None and (pred_cnt > s3["pred_cnt"]):
                    dp = float(pred_cnt - s3["pred_cnt"])
                    P_val = (P_val_cum - s3["P_val"]) / dp
                    P_test = (P_test_cum - s3["P_test"]) / dp
                    step_lo = s3["step"]
                    wall_lo = s3["elapsed_s"]
                    n_pred = int(pred_cnt - s3["pred_cnt"])
                else:
                    # Fallback if window had 0 ticks (should not happen)
                    dp = float(max(1, pred_cnt))
                    P_val = P_val_cum / dp
                    P_test = P_test_cum / dp
                    step_lo = 0
                    wall_lo = 0.0
                    n_pred = int(pred_cnt)

                if s3 is not None and (z_cnt > s3["z_cnt"]):
                    z_bar = (z_cum - s3["z_cum"]) / float(z_cnt - s3["z_cnt"])
                    n_z_third = int(z_cnt - s3["z_cnt"])
                else:
                    z_bar = z_cur.copy()
                    n_z_third = 1

                if ss is not None and (z_cnt > ss["z_cnt"]):
                    z_short = (z_cum - ss["z_cum"]) / float(z_cnt - ss["z_cnt"])
                    n_z_short = int(z_cnt - ss["z_cnt"])
                else:
                    z_short = z_cur.copy()
                    n_z_short = 1

                rec = {
                    "target": float(B),
                    "mode": self.mode,
                    "step_start": int(step_lo),
                    "step_end": int(step),
                    "wall_start": float(wall_lo),
                    "wall_end": float(elapsed_s),
                    "n_pred_evals": int(n_pred),
                    "n_z_third": int(n_z_third),
                    "n_z_short": int(n_z_short),
                    "P_val": P_val,
                    "P_test": P_test,
                    "z_bar": z_bar,
                    "z_short_avg": z_short,
                    "z_final": z_cur.copy(),
                    "bank": tuple(arr.copy() for arr in bank_np),
                }
                if extra:
                    rec.update(extra)
                self.completed[B] = rec
                newly_done.append(B)
        return newly_done


def _eval_bank_probs(bank: OrdinalParams, edges: DeviceEdges, sigma0: float, N: int) -> jnp.ndarray:
    def body(acc, th):
        return acc + ordinal_all_class_probs(latent_scores(th, edges), sigma0=sigma0), None

    P_sum, _ = jax.lax.scan(body, jnp.zeros((edges.n, 5), dtype=jnp.float64), bank)
    return P_sum / float(N)


def _init_mp_bank(bank: OrdinalParams, tr: DeviceEdges, sigma0: float) -> Tuple[jnp.ndarray, jnp.ndarray]:
    def body(_, th):
        m = latent_scores(th, tr)
        p = ordinal_prob_from_scores(m, tr, sigma0=sigma0)
        return None, (m, p)

    _, (m_bank, p_bank) = jax.lax.scan(body, None, bank)
    return m_bank, p_bank


def _compute_z0_prior(key: jax.Array, I: int, J: int, prior: PriorSpec, tr: DeviceEdges, n_draws: int, z_floor: float) -> jnp.ndarray:
    @jax.jit
    def _fn(k_in: jax.Array) -> jnp.ndarray:
        def body(acc, idx):
            th = sample_prior(jr.fold_in(k_in, idx), I, J, prior)
            p = ordinal_prob_from_scores(latent_scores(th, tr), tr, sigma0=prior.sigma0)
            return acc + p, None

        p_sum, _ = jax.lax.scan(body, jnp.zeros((tr.n,), dtype=jnp.float64), jnp.arange(n_draws))
        return jnp.maximum(p_sum / float(n_draws), z_floor)

    return _fn(key)


def _bank_to_numpy(bank: OrdinalParams) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    return (
        np.asarray(bank.a, dtype=np.float64),
        np.asarray(bank.b, dtype=np.float64),
        np.asarray(bank.U, dtype=np.float64),
        np.asarray(bank.V, dtype=np.float64),
    )


def _checkpoint_nlls(rec: Dict[str, Any], ds: MovieLensDataset) -> Tuple[float, float]:
    val_nll = float(-np.mean(np.log(np.maximum(rec["P_val"][np.arange(ds.n_val), ds.val_y - 1], 1e-300))))
    test_nll = float(-np.mean(np.log(np.maximum(rec["P_test"][np.arange(ds.n_test), ds.test_y - 1], 1e-300))))
    return val_nll, test_nll


# ---------------------------------------------------------------------------
# 1. Bipartite-EFP (Per-User & Per-Item 11D Block-HMC inside PrO-EFP)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BipartiteEFPConfig:
    n_particles: int = 8
    lam_over_n: float = 1.0
    lam_ramp_start: float = 0.30
    hmc_leapfrog: int = 3
    jitter: float = 0.15
    k_gauge: int = 4                 # zero-cost Moves 3--4 every k_gauge sweeps
    target_accept: float = 0.65
    eps_init: float = 0.50
    use_welford: bool = True
    welford_emp_weight: float = 0.50
    gain_a: float = 2.0              # gamma_t = 2 / (t + 500)
    gain_b: float = 500.0
    z_floor: float = 1e-4
    z0_n_prior_draws: int = 64
    chunk_size: int = 50
    pred_stride: int = 5
    # Wall-clock mode settings (when mode="wall")
    t_ramp_sec: float = 40.0
    t_metric_sec: float = 130.0
    t_adapt_sec: float = 220.0
    # Step mode settings (when mode="steps", e.g. N=1, T=200k)
    ramp_steps: int = 2_000
    metric_steps: int = 5_000
    adapt_steps: int = 9_000
    seed: int = 0


def run_bipartite_efp(
    ds: MovieLensDataset,
    prior: PriorSpec,
    sigma_map: OrdinalParams,
    config: BipartiteEFPConfig,
    checkpoints: Sequence[float],
    mode: str = "wall",
    label: str = "Bipartite-EFP",
) -> Dict[str, Any]:
    """Run Bipartite-EFP (per-user & per-item 11D Block-HMC) with exact wall-clock or step checkpoints."""
    assert mode in ("wall", "steps")
    tr, va, te = build_train_val_test_edges(ds)
    I, J = ds.I, ds.J
    N = int(config.n_particles)
    chunk_size = int(config.chunk_size)
    z_floor = float(config.z_floor)
    lam_target = float(config.lam_over_n)

    root_key = jr.key(800_000 + int(config.seed) * 1000 + N * 17 + int(round(lam_target * 100)))
    k_init, k_z0, k_loop = jr.split(root_key, 3)

    bank0 = sample_prior(k_init, I, J, prior, batch=N)
    m_bank0, p_bank0 = jax.jit(lambda b: _init_mp_bank(b, tr, prior.sigma0))(bank0)
    z0 = _compute_z0_prior(k_z0, I, J, prior, tr, config.z0_n_prior_draws, z_floor)

    class _Carry(NamedTuple):
        bank: OrdinalParams
        m_bank: jnp.ndarray            # (N, n_train)
        p_bank: jnp.ndarray            # (N, n_train)
        z: jnp.ndarray                 # (n_train,)
        z_cum: jnp.ndarray             # (n_train,)
        z_cnt: jnp.ndarray             # int64
        P_val_cum: jnp.ndarray         # (n_val, 5)
        P_test_cum: jnp.ndarray        # (n_test, 5)
        pred_cnt: jnp.ndarray          # int64
        da_u: DualAvgState             # (I,)
        da_v: DualAvgState             # (J,)
        eps_u_frozen: jnp.ndarray      # (I,)
        eps_v_frozen: jnp.ndarray      # (J,)
        welford: WelfordPerParticleState
        sigma_active: OrdinalParams
        step_t: jnp.ndarray            # int64

    @jax.jit
    def run_chunk(
        carry0: _Carry,
        lam_start: jnp.ndarray,
        lam_end: jnp.ndarray,
        adapt_da: jnp.ndarray,
        update_welford: jnp.ndarray,
        collect_pred: jnp.ndarray,
        key_chunk: jax.Array,
    ):
        def step_body(c: _Carry, local_i):
            t = c.step_t
            k_step = jr.fold_in(key_chunk, local_i)
            frac_c = local_i.astype(jnp.float64) / float(max(1, chunk_size))
            lam_t = lam_start + (lam_end - lam_start) * frac_c
            inv_z_sc = lam_t / jnp.maximum(c.z, z_floor)

            eps_u_use = jnp.where(adapt_da, jnp.exp(c.da_u.log_eps), c.eps_u_frozen)
            eps_v_use = jnp.where(adapt_da, jnp.exp(c.da_v.log_eps), c.eps_v_frozen)
            do_gauge = ((t + 1) % config.k_gauge) == 0

            ks_p = jr.split(k_step, N)

            def one_particle(_, inp):
                th_i, m_i, p_i, ki = inp
                k_hmc, k_g3, k_g4 = jr.split(ki, 3)
                th_n, m_n, p_n, ap_u, ap_v = bipartite_block_hmc_step_pro_tilt(
                    th_i, m_i, p_i, inv_z_sc, c.sigma_active, eps_u_use, eps_v_use,
                    tr, prior, k_hmc, n_leapfrog=config.hmc_leapfrog, jitter=config.jitter,
                )

                def apply_gauge(th_in):
                    th_g = gauge_move3_shift_and_translations(th_in, prior, k_g3)
                    th_g, _ = gauge_move4_per_factor_scale(th_g, prior, k_g4)
                    return th_g

                th_n = jax.lax.cond(do_gauge, apply_gauge, lambda x: x, th_n)
                return None, (th_n, m_n, p_n, ap_u, ap_v)

            _, (bank_n, m_bank_n, p_bank_n, ap_u_all, ap_v_all) = jax.lax.scan(
                one_particle, None, (c.bank, c.m_bank, c.p_bank, ks_p)
            )
            mu_hat = jnp.mean(p_bank_n, axis=0)
            ap_u_mean = jnp.mean(ap_u_all, axis=0)  # (I,)
            ap_v_mean = jnp.mean(ap_v_all, axis=0)  # (J,)

            gamma_t = config.gain_a / (t.astype(jnp.float64) + config.gain_b)
            z_n = (1.0 - gamma_t) * c.z + gamma_t * mu_hat

            da_u_upd = update_dual_avg_vec(c.da_u, ap_u_mean, target_accept=config.target_accept)
            da_v_upd = update_dual_avg_vec(c.da_v, ap_v_mean, target_accept=config.target_accept)
            da_u_n = jax.tree_util.tree_map(lambda a, b: jnp.where(adapt_da, a, b), da_u_upd, c.da_u)
            da_v_n = jax.tree_util.tree_map(lambda a, b: jnp.where(adapt_da, a, b), da_v_upd, c.da_v)

            wf_upd = update_welford_per_particle(c.welford, bank_n)
            wf_n = jax.tree_util.tree_map(lambda a, b: jnp.where(update_welford, a, b), wf_upd, c.welford)

            t_next = t + 1
            z_cum_n = c.z_cum + z_n
            z_cnt_n = c.z_cnt + jnp.int64(1)

            do_pred = collect_pred & ((t_next % config.pred_stride) == 0)
            P_val_n, P_test_n = jax.lax.cond(
                do_pred,
                lambda x: (
                    x[0] + _eval_bank_probs(x[2], va, prior.sigma0, N),
                    x[1] + _eval_bank_probs(x[2], te, prior.sigma0, N),
                ),
                lambda x: (x[0], x[1]),
                (c.P_val_cum, c.P_test_cum, bank_n),
            )
            pred_cnt_n = c.pred_cnt + jnp.where(do_pred, jnp.int64(1), jnp.int64(0))

            return (
                _Carry(
                    bank=bank_n, m_bank=m_bank_n, p_bank=p_bank_n,
                    z=z_n, z_cum=z_cum_n, z_cnt=z_cnt_n,
                    P_val_cum=P_val_n, P_test_cum=P_test_n, pred_cnt=pred_cnt_n,
                    da_u=da_u_n, da_v=da_v_n,
                    eps_u_frozen=c.eps_u_frozen, eps_v_frozen=c.eps_v_frozen,
                    welford=wf_n, sigma_active=c.sigma_active, step_t=t_next,
                ),
                (jnp.mean(ap_u_mean), jnp.mean(ap_v_mean)),
            )

        c_f, (apu_s, apv_s) = jax.lax.scan(step_body, carry0, jnp.arange(chunk_size))
        return c_f, jnp.mean(apu_s), jnp.mean(apv_s)

    carry = _Carry(
        bank=bank0,
        m_bank=m_bank0,
        p_bank=p_bank0,
        z=z0,
        z_cum=jnp.zeros((tr.n,), dtype=jnp.float64),
        z_cnt=jnp.int64(0),
        P_val_cum=jnp.zeros((va.n, 5), dtype=jnp.float64),
        P_test_cum=jnp.zeros((te.n, 5), dtype=jnp.float64),
        pred_cnt=jnp.int64(0),
        da_u=init_dual_avg_vec(config.eps_init, (I,)),
        da_v=init_dual_avg_vec(config.eps_init, (J,)),
        eps_u_frozen=jnp.full((I,), config.eps_init, dtype=jnp.float64),
        eps_v_frozen=jnp.full((J,), config.eps_init, dtype=jnp.float64),
        welford=init_welford_per_particle(bank0),
        sigma_active=sigma_map,
        step_t=jnp.int64(0),
    )

    # JIT compile once (excluded from wall-clock budget)
    t_jit0 = time.perf_counter()
    _compiled_dummy, _au0, _av0 = run_chunk(
        carry,
        jnp.float64(lam_target * config.lam_ramp_start),
        jnp.float64(lam_target * config.lam_ramp_start),
        jnp.bool_(True),
        jnp.bool_(False),
        jnp.bool_(True),
        jr.fold_in(k_loop, 999_999),
    )
    jax.block_until_ready(_au0)
    jit_sec = time.perf_counter() - t_jit0
    print(f"  [{label}] JIT compiled in {jit_sec:.1f}s (excluded from compute budget)", flush=True)

    tracker = _PrefixWindowTracker(checkpoints, mode=mode)
    metric_finalized = False
    adapt_frozen = False
    da_reset_post_ramp = False

    t_start = time.perf_counter()
    ch = 0
    last_log_t = 0.0
    ap_u_tail: List[float] = []
    ap_v_tail: List[float] = []

    while not tracker.all_done:
        elapsed_before = time.perf_counter() - t_start
        cur_step = int(carry.step_t)

        if mode == "wall":
            prog = elapsed_before
            t_ramp = config.t_ramp_sec
            t_metric = config.t_metric_sec
            t_adapt = config.t_adapt_sec
            # Estimate chunk span for smooth linear ramp
            dt_est = (elapsed_before / max(ch, 1)) if ch > 0 else 2.0
            f0 = min(1.0, prog / max(t_ramp, 1e-6))
            f1 = min(1.0, (prog + dt_est) / max(t_ramp, 1e-6))
        else:
            prog = float(cur_step)
            t_ramp = float(config.ramp_steps)
            t_metric = float(config.metric_steps)
            t_adapt = float(config.adapt_steps)
            f0 = min(1.0, prog / max(t_ramp, 1.0))
            f1 = min(1.0, (prog + chunk_size) / max(t_ramp, 1.0))

        lam0 = lam_target * (config.lam_ramp_start + (1.0 - config.lam_ramp_start) * f0)
        lam1 = lam_target * (config.lam_ramp_start + (1.0 - config.lam_ramp_start) * f1)

        if (not da_reset_post_ramp) and (prog >= t_ramp):
            carry = carry._replace(
                da_u=init_dual_avg_vec(jnp.exp(carry.da_u.log_eps), (I,)),
                da_v=init_dual_avg_vec(jnp.exp(carry.da_v.log_eps), (J,)),
            )
            da_reset_post_ramp = True

        if (not metric_finalized) and (prog >= t_metric):
            if config.use_welford and float(carry.welford.count) > 20.0:
                sig_new = finalize_welford_sigma(
                    carry.welford, sigma_map, emp_weight=config.welford_emp_weight
                )
                carry = carry._replace(
                    sigma_active=sig_new,
                    da_u=init_dual_avg_vec(jnp.exp(carry.da_u.log_eps), (I,)),
                    da_v=init_dual_avg_vec(jnp.exp(carry.da_v.log_eps), (J,)),
                )
                print(
                    f"  [{label}] metric finalized @ step={cur_step} ({elapsed_before:.1f}s) | "
                    f"med(sig_a/map)={float(jnp.median(sig_new.a / sigma_map.a)):.3f} "
                    f"med(sig_u/map)={float(jnp.median(sig_new.U[:,0] / sigma_map.U[:,0])):.3f} "
                    f"med(sig_v/map)={float(jnp.median(sig_new.V[:,0] / sigma_map.V[:,0])):.3f}",
                    flush=True,
                )
            metric_finalized = True

        if (not adapt_frozen) and (prog >= t_adapt):
            eu_f = jnp.exp(carry.da_u.log_eps_bar)
            ev_f = jnp.exp(carry.da_v.log_eps_bar)
            carry = carry._replace(eps_u_frozen=eu_f, eps_v_frozen=ev_f)
            adapt_frozen = True
            print(
                f"  [{label}] eps FROZEN @ step={cur_step} ({elapsed_before:.1f}s) | "
                f"eps_u med={float(jnp.median(eu_f)):.4f} [p10={float(jnp.percentile(eu_f,10)):.4f}, p90={float(jnp.percentile(eu_f,90)):.4f}] | "
                f"eps_v med={float(jnp.median(ev_f)):.4f} [p10={float(jnp.percentile(ev_f,10)):.4f}, p90={float(jnp.percentile(ev_f,90)):.4f}]",
                flush=True,
            )

        in_adapt_da = not adapt_frozen
        in_welford = config.use_welford and da_reset_post_ramp and (not metric_finalized)
        collect_pred = adapt_frozen

        carry, apu, apv = run_chunk(
            carry,
            jnp.float64(lam0),
            jnp.float64(lam1),
            jnp.bool_(in_adapt_da),
            jnp.bool_(in_welford),
            jnp.bool_(collect_pred),
            jr.fold_in(k_loop, ch),
        )
        jax.block_until_ready(apu)
        ch += 1
        elapsed = time.perf_counter() - t_start
        step_now = int(carry.step_t)
        if adapt_frozen:
            ap_u_tail.append(float(apu))
            ap_v_tail.append(float(apv))

        metric_now = elapsed if mode == "wall" else float(step_now)
        # Only pull cumulative arrays to CPU when crossing a boundary!
        need_pull = False
        for B in tracker.targets:
            if (B not in tracker.third_snaps and metric_now >= (2.0 / 3.0) * B) or (
                B not in tracker.short_snaps and metric_now >= 0.90 * B
            ) or (B not in tracker.completed and metric_now >= B):
                need_pull = True
                break

        if need_pull:
            done_Bs = tracker.update(
                metric_val=metric_now,
                step=step_now,
                elapsed_s=elapsed,
                P_val_cum=np.asarray(carry.P_val_cum, dtype=np.float64),
                P_test_cum=np.asarray(carry.P_test_cum, dtype=np.float64),
                pred_cnt=int(carry.pred_cnt),
                z_cum=np.asarray(carry.z_cum, dtype=np.float64),
                z_cnt=int(carry.z_cnt),
                z_cur=np.asarray(carry.z, dtype=np.float64),
                bank_np=_bank_to_numpy(carry.bank),
                extra={
                    "eps_u_med": float(jnp.median(carry.eps_u_frozen)),
                    "eps_v_med": float(jnp.median(carry.eps_v_frozen)),
                    "acc_u_tail": float(np.mean(ap_u_tail)) if ap_u_tail else float(apu),
                    "acc_v_tail": float(np.mean(ap_v_tail)) if ap_v_tail else float(apv),
                },
            )
            for B in done_Bs:
                rec = tracker.completed[B]
                vn, tn = _checkpoint_nlls(rec, ds)
                rec["val_nll"] = vn
                rec["test_nll"] = tn
                print(
                    f"  [{label}] CKPT {mode}={B:g} | step={step_now} ({elapsed:.1f}s) | "
                    f"val={vn:.5f} test={tn:.5f} | acc_u={rec['acc_u_tail']:.3f} acc_v={rec['acc_v_tail']:.3f} | "
                    f"min_zbar={float(rec['z_bar'].min()):.3e}",
                    flush=True,
                )

        if elapsed - last_log_t >= 60.0:
            last_log_t = elapsed
            ms_iter = 1000.0 * elapsed / max(step_now, 1)
            print(
                f"  [{label}] step={step_now:6d} | t={elapsed:6.1f}s ({ms_iter:.2f} ms/iter) | "
                f"acc_u={float(apu):.3f} acc_v={float(apv):.3f}",
                flush=True,
            )

    return {
        "method": label,
        "N": N,
        "lam_over_n": lam_target,
        "mode": mode,
        "hmc_leapfrog": config.hmc_leapfrog,
        "jitter": config.jitter,
        "use_welford": config.use_welford,
        "jit_seconds": float(jit_sec),
        "total_wall_seconds": float(time.perf_counter() - t_start),
        "total_steps": int(carry.step_t),
        "eps_u_frozen": np.asarray(carry.eps_u_frozen, dtype=np.float64),
        "eps_v_frozen": np.asarray(carry.eps_v_frozen, dtype=np.float64),
        "sigma_frozen": _bank_to_numpy(carry.sigma_active),
        "checkpoints": tracker.completed,
    }


# ---------------------------------------------------------------------------
# 2. PS-MCMC-Bipartite-PiG (Exact 1-to-1 Matched-Kernel Control on Pi_{n,N})
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PSMCMCBipartiteConfig:
    n_particles: int = 8
    lam_over_n: float = 1.0
    hmc_leapfrog: int = 3
    jitter: float = 0.15
    k_gauge: int = 4
    target_accept: float = 0.65
    eps_init: float = 0.50
    use_welford: bool = True
    welford_emp_weight: float = 0.50
    chunk_size: int = 25
    pred_stride: int = 5
    t_burn_pre_metric_sec: float = 40.0
    t_metric_sec: float = 130.0
    t_adapt_sec: float = 220.0
    seed: int = 0


def run_ps_mcmc_bipartite_pig_timed(
    ds: MovieLensDataset,
    prior: PriorSpec,
    sigma_map: OrdinalParams,
    config: PSMCMCBipartiteConfig,
    budgets_sec: Sequence[float],
    label: str = "PS-MCMC-Bipartite-PiG",
) -> Dict[str, Any]:
    """Exact Particle-in-Gibbs targeting Pi_{n,N} using the exact same 11D per-user/per-item
    Block-HMC, per-node dual averaging, within-particle Welford RMS, jitter, and Moves 3--4.
    """
    tr, va, te = build_train_val_test_edges(ds)
    I, J = ds.I, ds.J
    N = int(config.n_particles)
    chunk_size = int(config.chunk_size)
    coeff = float(N) * float(config.lam_over_n)

    root_key = jr.key(850_000 + int(config.seed) * 1000 + N * 17 + int(round(config.lam_over_n * 100)))
    k_init, k_loop = jr.split(root_key, 2)

    bank0 = sample_prior(k_init, I, J, prior, batch=N)
    m_bank0, p_bank0 = jax.jit(lambda b: _init_mp_bank(b, tr, prior.sigma0))(bank0)
    S0 = jnp.sum(p_bank0, axis=0)

    class _Carry(NamedTuple):
        bank: OrdinalParams
        m_bank: jnp.ndarray            # (N, n_train)
        p_bank: jnp.ndarray            # (N, n_train)
        S_all: jnp.ndarray             # (n_train,)
        z_cum: jnp.ndarray             # (n_train,)
        z_cnt: jnp.ndarray             # int64
        P_val_cum: jnp.ndarray         # (n_val, 5)
        P_test_cum: jnp.ndarray        # (n_test, 5)
        pred_cnt: jnp.ndarray          # int64
        da_u: DualAvgState             # (I,)
        da_v: DualAvgState             # (J,)
        eps_u_frozen: jnp.ndarray      # (I,)
        eps_v_frozen: jnp.ndarray      # (J,)
        welford: WelfordPerParticleState
        sigma_active: OrdinalParams
        step_t: jnp.ndarray            # int64

    @jax.jit
    def run_chunk(
        carry0: _Carry,
        adapt_da: jnp.ndarray,
        update_welford: jnp.ndarray,
        collect_pred: jnp.ndarray,
        key_chunk: jax.Array,
    ):
        def sweep_body(c: _Carry, local_i):
            t = c.step_t
            k_sw = jr.fold_in(key_chunk, local_i)
            eps_u_use = jnp.where(adapt_da, jnp.exp(c.da_u.log_eps), c.eps_u_frozen)
            eps_v_use = jnp.where(adapt_da, jnp.exp(c.da_v.log_eps), c.eps_v_frozen)
            do_gauge = ((t + 1) % config.k_gauge) == 0

            def particle_body(p_carry, p_idx):
                bank_c, m_bank_c, p_bank_c, S_c = p_carry
                th_p = jax.tree_util.tree_map(lambda x: x[p_idx], bank_c)
                m_old = m_bank_c[p_idx]
                p_old = p_bank_c[p_idx]
                S_other = jnp.maximum(S_c - p_old, 0.0)
                k_hmc, k_g3, k_g4 = jr.split(jr.fold_in(k_sw, p_idx), 3)

                th_n, m_n, p_n, ap_u, ap_v = bipartite_block_hmc_step_ps_cond(
                    th_p, m_old, p_old, S_other, coeff, c.sigma_active, eps_u_use, eps_v_use,
                    tr, prior, k_hmc, n_leapfrog=config.hmc_leapfrog, jitter=config.jitter,
                )

                def apply_gauge(th_in):
                    th_g = gauge_move3_shift_and_translations(th_in, prior, k_g3)
                    th_g, _ = gauge_move4_per_factor_scale(th_g, prior, k_g4)
                    return th_g

                th_n = jax.lax.cond(do_gauge, apply_gauge, lambda x: x, th_n)
                bank_u = jax.tree_util.tree_map(lambda arr, val: arr.at[p_idx].set(val), bank_c, th_n)
                m_bank_u = m_bank_c.at[p_idx].set(m_n)
                p_bank_u = p_bank_c.at[p_idx].set(p_n)
                S_u = S_other + p_n
                return (bank_u, m_bank_u, p_bank_u, S_u), (ap_u, ap_v)

            (bank_n, m_bank_n, p_bank_n, _), (ap_u_all, ap_v_all) = jax.lax.scan(
                particle_body, (c.bank, c.m_bank, c.p_bank, c.S_all), jnp.arange(N)
            )
            # Exact recomputation every sweep to avoid any floating-point drift in S_all
            S_n = jnp.sum(p_bank_n, axis=0)
            mu_n = S_n / float(N)
            ap_u_mean = jnp.mean(ap_u_all, axis=0)
            ap_v_mean = jnp.mean(ap_v_all, axis=0)

            da_u_upd = update_dual_avg_vec(c.da_u, ap_u_mean, target_accept=config.target_accept)
            da_v_upd = update_dual_avg_vec(c.da_v, ap_v_mean, target_accept=config.target_accept)
            da_u_n = jax.tree_util.tree_map(lambda a, b: jnp.where(adapt_da, a, b), da_u_upd, c.da_u)
            da_v_n = jax.tree_util.tree_map(lambda a, b: jnp.where(adapt_da, a, b), da_v_upd, c.da_v)

            wf_upd = update_welford_per_particle(c.welford, bank_n)
            wf_n = jax.tree_util.tree_map(lambda a, b: jnp.where(update_welford, a, b), wf_upd, c.welford)

            t_next = t + 1
            z_cum_n = c.z_cum + mu_n
            z_cnt_n = c.z_cnt + jnp.int64(1)

            do_pred = collect_pred & ((t_next % config.pred_stride) == 0)
            P_val_n, P_test_n = jax.lax.cond(
                do_pred,
                lambda x: (
                    x[0] + _eval_bank_probs(x[2], va, prior.sigma0, N),
                    x[1] + _eval_bank_probs(x[2], te, prior.sigma0, N),
                ),
                lambda x: (x[0], x[1]),
                (c.P_val_cum, c.P_test_cum, bank_n),
            )
            pred_cnt_n = c.pred_cnt + jnp.where(do_pred, jnp.int64(1), jnp.int64(0))

            return (
                _Carry(
                    bank=bank_n, m_bank=m_bank_n, p_bank=p_bank_n, S_all=S_n,
                    z_cum=z_cum_n, z_cnt=z_cnt_n,
                    P_val_cum=P_val_n, P_test_cum=P_test_n, pred_cnt=pred_cnt_n,
                    da_u=da_u_n, da_v=da_v_n,
                    eps_u_frozen=c.eps_u_frozen, eps_v_frozen=c.eps_v_frozen,
                    welford=wf_n, sigma_active=c.sigma_active, step_t=t_next,
                ),
                (jnp.mean(ap_u_mean), jnp.mean(ap_v_mean)),
            )

        c_f, (apu_s, apv_s) = jax.lax.scan(sweep_body, carry0, jnp.arange(chunk_size))
        return c_f, jnp.mean(apu_s), jnp.mean(apv_s)

    carry = _Carry(
        bank=bank0, m_bank=m_bank0, p_bank=p_bank0, S_all=S0,
        z_cum=jnp.zeros((tr.n,), dtype=jnp.float64), z_cnt=jnp.int64(0),
        P_val_cum=jnp.zeros((va.n, 5), dtype=jnp.float64),
        P_test_cum=jnp.zeros((te.n, 5), dtype=jnp.float64),
        pred_cnt=jnp.int64(0),
        da_u=init_dual_avg_vec(config.eps_init, (I,)),
        da_v=init_dual_avg_vec(config.eps_init, (J,)),
        eps_u_frozen=jnp.full((I,), config.eps_init, dtype=jnp.float64),
        eps_v_frozen=jnp.full((J,), config.eps_init, dtype=jnp.float64),
        welford=init_welford_per_particle(bank0),
        sigma_active=sigma_map,
        step_t=jnp.int64(0),
    )

    t_jit0 = time.perf_counter()
    _, _au0, _ = run_chunk(carry, jnp.bool_(True), jnp.bool_(False), jnp.bool_(True), jr.fold_in(k_loop, 999_999))
    jax.block_until_ready(_au0)
    jit_sec = time.perf_counter() - t_jit0
    print(f"  [{label}] JIT compiled in {jit_sec:.1f}s (excluded from compute budget)", flush=True)

    tracker = _PrefixWindowTracker(budgets_sec, mode="wall")
    da_reset_post_burn = False
    metric_finalized = False
    adapt_frozen = False

    t_start = time.perf_counter()
    ch = 0
    last_log_t = 0.0
    ap_u_tail: List[float] = []
    ap_v_tail: List[float] = []

    while not tracker.all_done:
        elapsed_before = time.perf_counter() - t_start
        cur_step = int(carry.step_t)

        if (not da_reset_post_burn) and (elapsed_before >= config.t_burn_pre_metric_sec):
            carry = carry._replace(
                da_u=init_dual_avg_vec(jnp.exp(carry.da_u.log_eps), (I,)),
                da_v=init_dual_avg_vec(jnp.exp(carry.da_v.log_eps), (J,)),
            )
            da_reset_post_burn = True

        if (not metric_finalized) and (elapsed_before >= config.t_metric_sec):
            if config.use_welford and float(carry.welford.count) > 20.0:
                sig_new = finalize_welford_sigma(
                    carry.welford, sigma_map, emp_weight=config.welford_emp_weight
                )
                carry = carry._replace(
                    sigma_active=sig_new,
                    da_u=init_dual_avg_vec(jnp.exp(carry.da_u.log_eps), (I,)),
                    da_v=init_dual_avg_vec(jnp.exp(carry.da_v.log_eps), (J,)),
                )
                print(
                    f"  [{label}] metric finalized @ sweep={cur_step} ({elapsed_before:.1f}s) | "
                    f"med(sig_a/map)={float(jnp.median(sig_new.a / sigma_map.a)):.3f} "
                    f"med(sig_u/map)={float(jnp.median(sig_new.U[:,0] / sigma_map.U[:,0])):.3f} "
                    f"med(sig_v/map)={float(jnp.median(sig_new.V[:,0] / sigma_map.V[:,0])):.3f}",
                    flush=True,
                )
            metric_finalized = True

        if (not adapt_frozen) and (elapsed_before >= config.t_adapt_sec):
            eu_f = jnp.exp(carry.da_u.log_eps_bar)
            ev_f = jnp.exp(carry.da_v.log_eps_bar)
            carry = carry._replace(eps_u_frozen=eu_f, eps_v_frozen=ev_f)
            adapt_frozen = True
            print(
                f"  [{label}] eps FROZEN @ sweep={cur_step} ({elapsed_before:.1f}s) | "
                f"eps_u med={float(jnp.median(eu_f)):.4f} | eps_v med={float(jnp.median(ev_f)):.4f}",
                flush=True,
            )

        in_adapt_da = not adapt_frozen
        in_welford = config.use_welford and da_reset_post_burn and (not metric_finalized)
        collect_pred = adapt_frozen

        carry, apu, apv = run_chunk(
            carry, jnp.bool_(in_adapt_da), jnp.bool_(in_welford), jnp.bool_(collect_pred), jr.fold_in(k_loop, ch)
        )
        jax.block_until_ready(apu)
        ch += 1
        elapsed = time.perf_counter() - t_start
        step_now = int(carry.step_t)
        if adapt_frozen:
            ap_u_tail.append(float(apu))
            ap_v_tail.append(float(apv))

        need_pull = False
        for B in tracker.targets:
            if (B not in tracker.third_snaps and elapsed >= (2.0 / 3.0) * B) or (
                B not in tracker.short_snaps and elapsed >= 0.90 * B
            ) or (B not in tracker.completed and elapsed >= B):
                need_pull = True
                break

        if need_pull:
            mu_cur = np.asarray(carry.S_all, dtype=np.float64) / float(N)
            done_Bs = tracker.update(
                metric_val=elapsed,
                step=step_now,
                elapsed_s=elapsed,
                P_val_cum=np.asarray(carry.P_val_cum, dtype=np.float64),
                P_test_cum=np.asarray(carry.P_test_cum, dtype=np.float64),
                pred_cnt=int(carry.pred_cnt),
                z_cum=np.asarray(carry.z_cum, dtype=np.float64),
                z_cnt=int(carry.z_cnt),
                z_cur=mu_cur,
                bank_np=_bank_to_numpy(carry.bank),
                extra={
                    "eps_u_med": float(jnp.median(carry.eps_u_frozen)),
                    "eps_v_med": float(jnp.median(carry.eps_v_frozen)),
                    "acc_u_tail": float(np.mean(ap_u_tail)) if ap_u_tail else float(apu),
                    "acc_v_tail": float(np.mean(ap_v_tail)) if ap_v_tail else float(apv),
                },
            )
            for B in done_Bs:
                rec = tracker.completed[B]
                vn, tn = _checkpoint_nlls(rec, ds)
                rec["val_nll"] = vn
                rec["test_nll"] = tn
                print(
                    f"  [{label}] CKPT wall={B:g}s | sweep={step_now} ({elapsed:.1f}s) | "
                    f"val={vn:.5f} test={tn:.5f} | acc_u={rec['acc_u_tail']:.3f} acc_v={rec['acc_v_tail']:.3f}",
                    flush=True,
                )

        if elapsed - last_log_t >= 60.0:
            last_log_t = elapsed
            ms_iter = 1000.0 * elapsed / max(step_now, 1)
            print(
                f"  [{label}] sweep={step_now:6d} | t={elapsed:6.1f}s ({ms_iter:.2f} ms/sweep) | "
                f"acc_u={float(apu):.3f} acc_v={float(apv):.3f}",
                flush=True,
            )

    return {
        "method": label,
        "N": N,
        "lam_over_n": float(config.lam_over_n),
        "mode": "wall",
        "hmc_leapfrog": config.hmc_leapfrog,
        "jitter": config.jitter,
        "use_welford": config.use_welford,
        "jit_seconds": float(jit_sec),
        "total_wall_seconds": float(time.perf_counter() - t_start),
        "total_steps": int(carry.step_t),
        "eps_u_frozen": np.asarray(carry.eps_u_frozen, dtype=np.float64),
        "eps_v_frozen": np.asarray(carry.eps_v_frozen, dtype=np.float64),
        "sigma_frozen": _bank_to_numpy(carry.sigma_active),
        "checkpoints": tracker.completed,
    }


# ---------------------------------------------------------------------------
# 3. Timed Equal-Budget Baselines: EFP-HMC-Only & PS-MCMC-Joint
# ---------------------------------------------------------------------------


def run_efp_hmc_only_timed(
    ds: MovieLensDataset,
    prior: PriorSpec,
    sigma_map: OrdinalParams,
    n_particles: int,
    budgets_sec: Sequence[float],
    lam_over_n: float = 1.0,
    hmc_leapfrog: int = 4,
    k_gauge: int = 4,
    t_ramp_sec: float = 40.0,
    t_adapt_sec: float = 220.0,
    chunk_size: int = 50,
    pred_stride: int = 5,
    seed: int = 0,
    label: str = "EFP-HMC-Only",
) -> Dict[str, Any]:
    """Equal-wall-time EFP-HMC-Only (global 102k-dim HMC + zero-cost Moves 3--4) with exact last-third windows."""
    tr, va, te = build_train_val_test_edges(ds)
    I, J = ds.I, ds.J
    N = int(n_particles)
    z_floor = 1e-4
    lam_target = float(lam_over_n)

    root_key = jr.key(810_000 + int(seed) * 1000 + N * 17 + int(round(lam_target * 100)))
    k_init, k_z0, k_loop = jr.split(root_key, 3)
    bank0 = sample_prior(k_init, I, J, prior, batch=N)
    z0 = _compute_z0_prior(k_z0, I, J, prior, tr, 64, z_floor)

    class _Carry(NamedTuple):
        bank: OrdinalParams
        z: jnp.ndarray
        z_cum: jnp.ndarray
        z_cnt: jnp.ndarray
        P_val_cum: jnp.ndarray
        P_test_cum: jnp.ndarray
        pred_cnt: jnp.ndarray
        da: DualAvgState
        eps_frozen: jnp.ndarray
        step_t: jnp.ndarray

    @jax.jit
    def run_chunk(
        carry0: _Carry,
        lam_start: jnp.ndarray,
        lam_end: jnp.ndarray,
        adapt_da: jnp.ndarray,
        collect_pred: jnp.ndarray,
        key_chunk: jax.Array,
    ):
        def step_body(c: _Carry, local_i):
            t = c.step_t
            k_step = jr.fold_in(key_chunk, local_i)
            frac_c = local_i.astype(jnp.float64) / float(max(1, chunk_size))
            lam_t = lam_start + (lam_end - lam_start) * frac_c
            inv_z_sc = lam_t / jnp.maximum(c.z, z_floor)
            eps_use = jnp.where(adapt_da, jnp.exp(c.da.log_eps), c.eps_frozen)
            do_gauge = ((t + 1) % k_gauge) == 0

            ks_p = jr.split(k_step, N)

            def one_p(p_sum_acc, inp):
                th_i, ki = inp
                k_h, k_g3, k_g4 = jr.split(ki, 3)
                th_n, _, _, _, p_n, _, ap = hmc_step_pro_tilt(
                    th_i, inv_z_sc, sigma_map, eps_use, tr, prior, k_h, n_leapfrog=hmc_leapfrog, init_cache=None
                )

                def apply_g(th_in):
                    th_g = gauge_move3_shift_and_translations(th_in, prior, k_g3)
                    th_g, _ = gauge_move4_per_factor_scale(th_g, prior, k_g4)
                    return th_g

                th_n = jax.lax.cond(do_gauge, apply_g, lambda x: x, th_n)
                return p_sum_acc + p_n, (th_n, ap)

            p_sum, (bank_n, aps) = jax.lax.scan(one_p, jnp.zeros((tr.n,), dtype=jnp.float64), (c.bank, ks_p))
            mu_hat = p_sum / float(N)
            ap_mean = jnp.mean(aps)

            gamma_t = 2.0 / (t.astype(jnp.float64) + 500.0)
            z_n = (1.0 - gamma_t) * c.z + gamma_t * mu_hat

            da_upd = update_dual_avg(c.da, ap_mean, target_accept=0.65)
            da_n = jax.tree_util.tree_map(lambda a, b: jnp.where(adapt_da, a, b), da_upd, c.da)

            t_next = t + 1
            z_cum_n = c.z_cum + z_n
            z_cnt_n = c.z_cnt + jnp.int64(1)
            do_pred = collect_pred & ((t_next % pred_stride) == 0)
            P_val_n, P_test_n = jax.lax.cond(
                do_pred,
                lambda x: (
                    x[0] + _eval_bank_probs(x[2], va, prior.sigma0, N),
                    x[1] + _eval_bank_probs(x[2], te, prior.sigma0, N),
                ),
                lambda x: (x[0], x[1]),
                (c.P_val_cum, c.P_test_cum, bank_n),
            )
            pred_cnt_n = c.pred_cnt + jnp.where(do_pred, jnp.int64(1), jnp.int64(0))
            return (
                _Carry(
                    bank=bank_n, z=z_n, z_cum=z_cum_n, z_cnt=z_cnt_n,
                    P_val_cum=P_val_n, P_test_cum=P_test_n, pred_cnt=pred_cnt_n,
                    da=da_n, eps_frozen=c.eps_frozen, step_t=t_next,
                ),
                ap_mean,
            )

        c_f, aps = jax.lax.scan(step_body, carry0, jnp.arange(chunk_size))
        return c_f, jnp.mean(aps)

    carry = _Carry(
        bank=bank0, z=z0,
        z_cum=jnp.zeros((tr.n,), dtype=jnp.float64), z_cnt=jnp.int64(0),
        P_val_cum=jnp.zeros((va.n, 5), dtype=jnp.float64),
        P_test_cum=jnp.zeros((te.n, 5), dtype=jnp.float64),
        pred_cnt=jnp.int64(0),
        da=init_dual_avg(0.25),
        eps_frozen=jnp.float64(0.25),
        step_t=jnp.int64(0),
    )

    t_jit0 = time.perf_counter()
    _, _ap0 = run_chunk(
        carry, jnp.float64(lam_target * 0.3), jnp.float64(lam_target * 0.3),
        jnp.bool_(True), jnp.bool_(True), jr.fold_in(k_loop, 999_999)
    )
    jax.block_until_ready(_ap0)
    jit_sec = time.perf_counter() - t_jit0
    print(f"  [{label}] JIT compiled in {jit_sec:.1f}s (excluded from compute budget)", flush=True)

    tracker = _PrefixWindowTracker(budgets_sec, mode="wall")
    da_reset_post_ramp = False
    adapt_frozen = False
    t_start = time.perf_counter()
    ch = 0
    last_log_t = 0.0
    ap_tail: List[float] = []

    while not tracker.all_done:
        elapsed_before = time.perf_counter() - t_start
        dt_est = (elapsed_before / max(ch, 1)) if ch > 0 else 2.0
        f0 = min(1.0, elapsed_before / max(t_ramp_sec, 1e-6))
        f1 = min(1.0, (elapsed_before + dt_est) / max(t_ramp_sec, 1e-6))
        lam0 = lam_target * (0.30 + 0.70 * f0)
        lam1 = lam_target * (0.30 + 0.70 * f1)

        if (not da_reset_post_ramp) and (elapsed_before >= t_ramp_sec):
            carry = carry._replace(da=init_dual_avg(jnp.exp(carry.da.log_eps)))
            da_reset_post_ramp = True
        if (not adapt_frozen) and (elapsed_before >= t_adapt_sec):
            ef = jnp.exp(carry.da.log_eps_bar)
            carry = carry._replace(eps_frozen=ef)
            adapt_frozen = True
            print(f"  [{label}] eps FROZEN @ step={int(carry.step_t)} ({elapsed_before:.1f}s) | eps={float(ef):.4f}", flush=True)

        carry, ap = run_chunk(
            carry, jnp.float64(lam0), jnp.float64(lam1),
            jnp.bool_(not adapt_frozen), jnp.bool_(adapt_frozen), jr.fold_in(k_loop, ch)
        )
        jax.block_until_ready(ap)
        ch += 1
        elapsed = time.perf_counter() - t_start
        step_now = int(carry.step_t)
        if adapt_frozen:
            ap_tail.append(float(ap))

        need_pull = any(
            (B not in tracker.third_snaps and elapsed >= (2.0 / 3.0) * B)
            or (B not in tracker.short_snaps and elapsed >= 0.90 * B)
            or (B not in tracker.completed and elapsed >= B)
            for B in tracker.targets
        )
        if need_pull:
            done_Bs = tracker.update(
                metric_val=elapsed,
                step=step_now,
                elapsed_s=elapsed,
                P_val_cum=np.asarray(carry.P_val_cum, dtype=np.float64),
                P_test_cum=np.asarray(carry.P_test_cum, dtype=np.float64),
                pred_cnt=int(carry.pred_cnt),
                z_cum=np.asarray(carry.z_cum, dtype=np.float64),
                z_cnt=int(carry.z_cnt),
                z_cur=np.asarray(carry.z, dtype=np.float64),
                bank_np=_bank_to_numpy(carry.bank),
                extra={
                    "eps_frozen": float(carry.eps_frozen),
                    "acc_tail": float(np.mean(ap_tail)) if ap_tail else float(ap),
                },
            )
            for B in done_Bs:
                rec = tracker.completed[B]
                vn, tn = _checkpoint_nlls(rec, ds)
                rec["val_nll"] = vn
                rec["test_nll"] = tn
                print(
                    f"  [{label}] CKPT wall={B:g}s | step={step_now} ({elapsed:.1f}s) | "
                    f"val={vn:.5f} test={tn:.5f} | eps={rec['eps_frozen']:.4f} acc={rec['acc_tail']:.3f}",
                    flush=True,
                )

        if elapsed - last_log_t >= 60.0:
            last_log_t = elapsed
            print(
                f"  [{label}] step={step_now:6d} | t={elapsed:6.1f}s ({1000.0*elapsed/max(step_now,1):.2f} ms/iter) | acc={float(ap):.3f}",
                flush=True,
            )

    return {
        "method": label,
        "N": N,
        "lam_over_n": lam_target,
        "mode": "wall",
        "jit_seconds": float(jit_sec),
        "total_wall_seconds": float(time.perf_counter() - t_start),
        "total_steps": int(carry.step_t),
        "eps_frozen": float(carry.eps_frozen),
        "checkpoints": tracker.completed,
    }


def run_ps_mcmc_joint_timed(
    ds: MovieLensDataset,
    prior: PriorSpec,
    sigma_map: OrdinalParams,
    n_particles: int,
    budgets_sec: Sequence[float],
    lam_over_n: float = 1.0,
    hmc_leapfrog: int = 4,
    target_accept: float = 0.75,
    eps_init: float = 0.10,
    particle_block: int = 4,
    t_adapt_sec: float = 220.0,
    chunk_size: int = 50,
    pred_stride: int = 5,
    seed: int = 0,
    label: str = "PS-MCMC-Joint",
) -> Dict[str, Any]:
    """Equal-wall-time canonical PS-MCMC-Joint (McLatchie et al. 2026) with exact last-third windows."""
    tr, va, te = build_train_val_test_edges(ds)
    I, J = ds.I, ds.J
    N = int(n_particles)
    coeff = float(N) * float(lam_over_n)
    inv_s0 = 1.0 / prior.sigma0
    p_blk = math.gcd(N, max(1, min(N, int(particle_block))))
    n_p_blks = N // p_blk

    def _joint_val_and_grad(bank: OrdinalParams) -> Tuple[jnp.ndarray, jnp.ndarray, OrdinalParams]:
        bank_blks = jax.tree_util.tree_map(lambda x: x.reshape((n_p_blks, p_blk) + x.shape[1:]), bank)

        def p1_body(acc, b_th):
            p_acc, lp_acc = acc

            def one_p(th):
                m = latent_scores(th, tr)
                return ordinal_prob_from_scores(m, tr, sigma0=prior.sigma0), log_prior(th, prior)

            ps, lps = jax.vmap(one_p)(b_th)
            return (p_acc + jnp.sum(ps, axis=0), lp_acc + jnp.sum(lps)), None

        (p_sum, lpri_sum), _ = jax.lax.scan(
            p1_body, (jnp.zeros((tr.n,), dtype=jnp.float64), jnp.float64(0.0)), bank_blks
        )
        mu_hat = p_sum / float(N)
        lq = coeff * jnp.sum(jnp.log(jnp.maximum(mu_hat, 1e-300))) + lpri_sum
        inv_mu_sc = float(lam_over_n) / jnp.maximum(mu_hat, 1e-300)

        def p2_body(_, b_th):
            def one_g(th):
                m = latent_scores(th, tr)
                u_hi = (tr.tau_hi - m) * inv_s0
                u_lo = (tr.tau_lo - m) * inv_s0
                phi_hi = jnp.where(tr.is_c5, 0.0, INV_SQRT2PI * jnp.exp(-0.5 * u_hi * u_hi))
                phi_lo = jnp.where(tr.is_c1, 0.0, INV_SQRT2PI * jnp.exp(-0.5 * u_lo * u_lo))
                w = -(inv_mu_sc * inv_s0) * (phi_hi - phi_lo)
                return sparse_backprop_from_edge_weights(w, th, tr, prior)

            return None, jax.vmap(one_g)(b_th)

        _, g_blks = jax.lax.scan(p2_body, None, bank_blks)
        g_bank = jax.tree_util.tree_map(lambda x: x.reshape((N,) + x.shape[2:]), g_blks)
        return lq, mu_hat, g_bank

    class _Carry(NamedTuple):
        bank: OrdinalParams
        lq: jnp.ndarray
        mu_hat: jnp.ndarray
        grad: OrdinalParams
        z_cum: jnp.ndarray
        z_cnt: jnp.ndarray
        P_val_cum: jnp.ndarray
        P_test_cum: jnp.ndarray
        pred_cnt: jnp.ndarray
        da: DualAvgState
        eps_frozen: jnp.ndarray
        step_t: jnp.ndarray

    sigma_b = jax.tree_util.tree_map(lambda s: s[None, ...], sigma_map)

    @jax.jit
    def run_chunk(carry0: _Carry, adapt_da: jnp.ndarray, collect_pred: jnp.ndarray, key_chunk: jax.Array):
        def step_body(c: _Carry, local_i):
            t = c.step_t
            k_u, k_acc = jr.split(jr.fold_in(key_chunk, local_i))
            eps = jnp.where(adapt_da, jnp.exp(c.da.log_eps), c.eps_frozen)
            half_eps = 0.5 * eps

            u0 = _sample_unit_momenta(k_u, c.bank)
            h0 = -c.lq + 0.5 * _pytree_dot(u0, u0)
            u = jax.tree_util.tree_map(lambda ui, si, gi: ui + half_eps * (si * gi), u0, sigma_b, c.grad)
            th = c.bank

            def lf_body(carry, idx):
                tc, uc = carry
                tn = jax.tree_util.tree_map(lambda ti, si, ui: ti + eps * (si * ui), tc, sigma_b, uc)
                lqn, mun, gn = _joint_val_and_grad(tn)
                sm = jnp.where(idx == (hmc_leapfrog - 1), half_eps, eps)
                un = jax.tree_util.tree_map(lambda ui, si, gi: ui + sm * (si * gi), uc, sigma_b, gn)
                return (tn, un), (lqn, mun, gn)

            (th_p, u_p), (lqs, mus, gs) = jax.lax.scan(lf_body, (th, u), jnp.arange(hmc_leapfrog))
            lq_p = lqs[-1]
            mu_p = mus[-1]
            g_p = jax.tree_util.tree_map(lambda x: x[-1], gs)
            h_p = -lq_p + 0.5 * _pytree_dot(u_p, u_p)
            log_a = h0 - h_p
            valid = jnp.isfinite(log_a) & jnp.isfinite(lq_p)
            ap = jnp.where(valid, jnp.minimum(1.0, jnp.exp(jnp.minimum(log_a, 0.0))), 0.0)
            acc = jr.uniform(k_acc, dtype=jnp.float64) < ap

            bank_n = jax.tree_util.tree_map(lambda a, b: jnp.where(acc, a, b), th_p, c.bank)
            lq_n = jnp.where(acc, lq_p, c.lq)
            mu_n = jnp.where(acc, mu_p, c.mu_hat)
            g_n = jax.tree_util.tree_map(lambda a, b: jnp.where(acc, a, b), g_p, c.grad)

            da_upd = update_dual_avg(c.da, ap, target_accept=target_accept)
            da_n = jax.tree_util.tree_map(lambda a, b: jnp.where(adapt_da, a, b), da_upd, c.da)

            t_next = t + 1
            z_cum_n = c.z_cum + mu_n
            z_cnt_n = c.z_cnt + jnp.int64(1)
            do_pred = collect_pred & ((t_next % pred_stride) == 0)
            P_val_n, P_test_n = jax.lax.cond(
                do_pred,
                lambda x: (
                    x[0] + _eval_bank_probs(x[2], va, prior.sigma0, N),
                    x[1] + _eval_bank_probs(x[2], te, prior.sigma0, N),
                ),
                lambda x: (x[0], x[1]),
                (c.P_val_cum, c.P_test_cum, bank_n),
            )
            pred_cnt_n = c.pred_cnt + jnp.where(do_pred, jnp.int64(1), jnp.int64(0))
            return (
                _Carry(
                    bank=bank_n, lq=lq_n, mu_hat=mu_n, grad=g_n,
                    z_cum=z_cum_n, z_cnt=z_cnt_n,
                    P_val_cum=P_val_n, P_test_cum=P_test_n, pred_cnt=pred_cnt_n,
                    da=da_n, eps_frozen=c.eps_frozen, step_t=t_next,
                ),
                ap,
            )

        c_f, aps = jax.lax.scan(step_body, carry0, jnp.arange(chunk_size))
        return c_f, jnp.mean(aps)

    root_key = jr.key(820_000 + int(seed) * 1000 + N * 17 + int(round(lam_over_n * 100)))
    k_init, k_loop = jr.split(root_key, 2)
    bank0 = sample_prior(k_init, I, J, prior, batch=N)
    lq0, mu0_hat, g0 = jax.jit(_joint_val_and_grad)(bank0)

    carry = _Carry(
        bank=bank0, lq=lq0, mu_hat=mu0_hat, grad=g0,
        z_cum=jnp.zeros((tr.n,), dtype=jnp.float64), z_cnt=jnp.int64(0),
        P_val_cum=jnp.zeros((va.n, 5), dtype=jnp.float64),
        P_test_cum=jnp.zeros((te.n, 5), dtype=jnp.float64),
        pred_cnt=jnp.int64(0),
        da=init_dual_avg(eps_init),
        eps_frozen=jnp.float64(eps_init),
        step_t=jnp.int64(0),
    )

    t_jit0 = time.perf_counter()
    _, _ap0 = run_chunk(carry, jnp.bool_(True), jnp.bool_(True), jr.fold_in(k_loop, 999_999))
    jax.block_until_ready(_ap0)
    jit_sec = time.perf_counter() - t_jit0
    print(f"  [{label}] JIT compiled in {jit_sec:.1f}s (excluded from compute budget)", flush=True)

    tracker = _PrefixWindowTracker(budgets_sec, mode="wall")
    da_reset_post_burn = False
    adapt_frozen = False
    t_start = time.perf_counter()
    ch = 0
    last_log_t = 0.0
    ap_tail: List[float] = []

    while not tracker.all_done:
        elapsed_before = time.perf_counter() - t_start
        if (not da_reset_post_burn) and (elapsed_before >= 40.0):
            carry = carry._replace(da=init_dual_avg(jnp.exp(carry.da.log_eps)))
            da_reset_post_burn = True
        if (not adapt_frozen) and (elapsed_before >= t_adapt_sec):
            ef = jnp.exp(carry.da.log_eps_bar)
            carry = carry._replace(eps_frozen=ef)
            adapt_frozen = True
            print(f"  [{label}] eps FROZEN @ step={int(carry.step_t)} ({elapsed_before:.1f}s) | eps={float(ef):.4f}", flush=True)

        carry, ap = run_chunk(carry, jnp.bool_(not adapt_frozen), jnp.bool_(adapt_frozen), jr.fold_in(k_loop, ch))
        jax.block_until_ready(ap)
        ch += 1
        elapsed = time.perf_counter() - t_start
        step_now = int(carry.step_t)
        if adapt_frozen:
            ap_tail.append(float(ap))

        need_pull = any(
            (B not in tracker.third_snaps and elapsed >= (2.0 / 3.0) * B)
            or (B not in tracker.short_snaps and elapsed >= 0.90 * B)
            or (B not in tracker.completed and elapsed >= B)
            for B in tracker.targets
        )
        if need_pull:
            done_Bs = tracker.update(
                metric_val=elapsed,
                step=step_now,
                elapsed_s=elapsed,
                P_val_cum=np.asarray(carry.P_val_cum, dtype=np.float64),
                P_test_cum=np.asarray(carry.P_test_cum, dtype=np.float64),
                pred_cnt=int(carry.pred_cnt),
                z_cum=np.asarray(carry.z_cum, dtype=np.float64),
                z_cnt=int(carry.z_cnt),
                z_cur=np.asarray(carry.mu_hat, dtype=np.float64),
                bank_np=_bank_to_numpy(carry.bank),
                extra={
                    "eps_frozen": float(carry.eps_frozen),
                    "acc_tail": float(np.mean(ap_tail)) if ap_tail else float(ap),
                },
            )
            for B in done_Bs:
                rec = tracker.completed[B]
                vn, tn = _checkpoint_nlls(rec, ds)
                rec["val_nll"] = vn
                rec["test_nll"] = tn
                print(
                    f"  [{label}] CKPT wall={B:g}s | step={step_now} ({elapsed:.1f}s) | "
                    f"val={vn:.5f} test={tn:.5f} | eps={rec['eps_frozen']:.4f} acc={rec['acc_tail']:.3f}",
                    flush=True,
                )

        if elapsed - last_log_t >= 60.0:
            last_log_t = elapsed
            print(
                f"  [{label}] step={step_now:6d} | t={elapsed:6.1f}s ({1000.0*elapsed/max(step_now,1):.2f} ms/iter) | acc={float(ap):.3f}",
                flush=True,
            )

    return {
        "method": label,
        "N": N,
        "lam_over_n": float(lam_over_n),
        "mode": "wall",
        "jit_seconds": float(jit_sec),
        "total_wall_seconds": float(time.perf_counter() - t_start),
        "total_steps": int(carry.step_t),
        "eps_frozen": float(carry.eps_frozen),
        "checkpoints": tracker.completed,
    }
