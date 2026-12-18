#!/usr/bin/env python3
"""Generate all 6 Seed-0 Roll-Call Model-Fit Visualizations for Senate and/or House
under `reports/figures/rollcall_model_fit/`.

Figures generated per chamber (`senate`, `house`):
  01_{ch}_ideology_attribution.{png,pdf}        - 2D DW-NOMINATE ΔNLL attribution & bill polarization
  02_{ch}_vote_matrix_and_dual_weights.{png,pdf}- Sorted vote matrix, PrO dual weight 1/z_bar & surprise pockets
  03_{ch}_logodds_deformation.{png,pdf}         - Log-odds hedging deformation, tail CCDF & 1/z_bar mechanism
  04_{ch}_legislator_coverage_repair.{png,pdf}  - Legislator held-out Yea-count coverage & interval width repair
  05_{ch}_latent_ideal_points_and_dim2.{png,pdf}- Latent x_i caterpillar, maverick densities & Dim-2 discovery
  06_{ch}_mixture_of_1d_worlds_pca.{png,pdf}    - Sign-invariant posterior spectrum & mixture-of-1D-worlds PCA
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Tuple

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import pro_efp.config  # noqa: F401
import jax
import jax.numpy as jnp
import jax.random as jr
import matplotlib
matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.special import logit, ndtr
from scipy.stats import gaussian_kde, spearmanr

from pro_efp.plot_labels import apply_pub_style, style_for
from pro_efp.rollcall.baselines import run_or_load_pscl_ideal
from pro_efp.rollcall.block_gibbs import (
    BlockGridSpec,
    build_floored_flat_target,
    exact_block_sweep,
)
from pro_efp.rollcall.data import RollcallDataset, load_rollcall_dataset
from pro_efp.rollcall.qz_samplers import unpack_theta_jnp


RESULTS_MS_ROOT = ROOT_DIR / "results/rollcall_multiseed"
OUT_FIG_DIR = ROOT_DIR / "reports/figures/rollcall_model_fit"


# ---------------------------------------------------------------------------
# 1. Fast cached posterior sampler for frozen Q_{z_bar} (returns thinned draws)
# ---------------------------------------------------------------------------

def sample_or_load_qz_draws(
    ds: RollcallDataset,
    chamber: str,
    log_z_bar_obs: np.ndarray,
    cache_path: Path,
    *,
    n_chains: int = 32,
    n_warmup: int = 120,
    n_keep_per_chain: int = 25,
    thin: int = 4,
    n_grid: int = 256,
    seed: int = 0,
) -> Dict[str, np.ndarray]:
    """Sample K independent prior-initialized Exact 6-Move Block-Gibbs chains from frozen Q_{z_bar}.

    Automatically uses `jax.pmap` across CPU host devices when multiple devices are available,
    or chunked `jax.vmap` on a single GPU.
    """
    if cache_path.exists():
        d = np.load(cache_path)
        print(f"[{chamber}] Loaded cached Q_z draws from {cache_path}: x={d['x_draws'].shape}", flush=True)
        return {k: d[k] for k in d.files}

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    tgt = build_floored_flat_target(ds, log_z_bar_obs, item_prec=1.0, lam_scale=1.0, z_floor=1e-3)
    K = int(n_chains)
    spec = BlockGridSpec(
        n_grid_x=n_grid, x_grid_chunk=64,
        n_grid_b=n_grid, b_grid_chunk=64,
        n_grid_a=n_grid, a_grid_chunk=64,
    )
    tau1 = jnp.float64(1.0)
    n_dev = len(jax.devices())

    def _sweeps_1chain(th, key, n_sw):
        def body(t_c, s_i):
            return exact_block_sweep(
                t_c, tgt.I, tgt.J, tgt.s_mat, tgt.inv_z_mat, tau1, tgt.item_prec, spec, jr.fold_in(key, s_i)
            )
        th_f, acc_h = jax.lax.scan(body, th, jnp.arange(n_sw))
        return th_f, jnp.mean(acc_h, axis=0)

    rng = np.random.default_rng(770_000 + seed)
    th_init_np = rng.standard_normal((K, tgt.dim)).astype(np.float64)
    key = jr.key(780_000 + seed)

    if n_dev > 1 and K % n_dev == 0:
        per_dev = K // n_dev

        def _dev_sweeps(th_d, k_d, n_sw):
            # th_d: (per_dev, dim)
            ks = jr.split(k_d, per_dev)
            def chain_body(_, inp):
                return None, _sweeps_1chain(inp[0], inp[1], n_sw)
            _, (th_out, acc_out) = jax.lax.scan(chain_body, None, (th_d, ks))
            return th_out, jnp.mean(acc_out, axis=0)

        p_warm = jax.pmap(lambda t, k: _dev_sweeps(t, k, n_warmup))
        p_thin = jax.pmap(lambda t, k: _dev_sweeps(t, k, thin))

        th = jnp.asarray(th_init_np.reshape((n_dev, per_dev, tgt.dim)), dtype=jnp.float64)
        key, k_w = jr.split(key)
        print(f"[{chamber}] Sampling frozen Q_{{z_bar}} on {n_dev} devices (K={K} prior-init chains, warmup={n_warmup}, keep={n_keep_per_chain}x{thin}, n_grid={n_grid})...", flush=True)
        th, w_acc = p_warm(th, jr.split(k_w, n_dev))
        jax.block_until_ready(w_acc)
        print(f"  [{chamber}] Warmup done in {time.perf_counter()-t0:.1f}s | acc={np.mean(np.asarray(w_acc), axis=0).round(3)}", flush=True)

        kept_th = []
        for step in range(n_keep_per_chain):
            key, k_s = jr.split(key)
            th, s_acc = p_thin(th, jr.split(k_s, n_dev))
            jax.block_until_ready(s_acc)
            kept_th.append(np.asarray(th, dtype=np.float64).reshape((K, tgt.dim)))
            if (step + 1) % 5 == 0 or step == n_keep_per_chain - 1:
                print(f"  [{chamber}] Kept {(step+1)*K}/{n_keep_per_chain*K} draws ({time.perf_counter()-t0:.1f}s)", flush=True)
    else:
        c_blk = math.gcd(K, 8) if tgt.I * tgt.J > 120_000 else math.gcd(K, 16)

        def _move_all(th_k, key_in, n_sw):
            ks = jr.split(key_in, K)
            if c_blk < K:
                n_cb = K // c_blk
                th_b = th_k.reshape((n_cb, c_blk, tgt.dim))
                k_b = ks.reshape((n_cb, c_blk) + ks.shape[1:])
                def cb_body(_, inp):
                    return None, jax.vmap(lambda t, k: _sweeps_1chain(t, k, n_sw))(inp[0], inp[1])
                _, (th_bm, acc_bm) = jax.lax.scan(cb_body, None, (th_b, k_b))
                return th_bm.reshape((K, tgt.dim)), jnp.mean(acc_bm.reshape((K, 5)), axis=0)
            th_n, acc_n = jax.vmap(lambda t, k: _sweeps_1chain(t, k, n_sw))(th_k, ks)
            return th_n, jnp.mean(acc_n, axis=0)

        run_warmup = jax.jit(lambda th0, kw: _move_all(th0, kw, n_warmup))
        run_one_thinned = jax.jit(lambda thc, kt: _move_all(thc, kt, thin))

        th = jnp.asarray(th_init_np, dtype=jnp.float64)
        key, k_w = jr.split(key)
        print(f"[{chamber}] Sampling frozen Q_{{z_bar}} (K={K} prior-init chains, warmup={n_warmup}, keep={n_keep_per_chain}x{thin}, n_grid={n_grid})...", flush=True)
        th, w_acc = run_warmup(th, k_w)
        jax.block_until_ready(w_acc)
        print(f"  [{chamber}] Warmup done in {time.perf_counter()-t0:.1f}s | acc={np.asarray(w_acc).round(3)}", flush=True)

        kept_th = []
        for step in range(n_keep_per_chain):
            key, k_s = jr.split(key)
            th, s_acc = run_one_thinned(th, k_s)
            jax.block_until_ready(s_acc)
            kept_th.append(np.asarray(th, dtype=np.float64))
            if (step + 1) % 5 == 0 or step == n_keep_per_chain - 1:
                print(f"  [{chamber}] Kept {(step+1)*K}/{n_keep_per_chain*K} draws ({time.perf_counter()-t0:.1f}s)", flush=True)

    # Shape (n_keep_per_chain, K, D) -> (S, D)
    th_all = np.concatenate(kept_th, axis=0)  # (S, D)
    I, J = ds.I, ds.J
    x_draws = th_all[:, :I]
    b_draws = th_all[:, I:I + J]
    a_draws = th_all[:, I + J:]

    # Verify predictive NLL & dual gap of these frozen Q_z draws
    S = x_draws.shape[0]
    pi_te_sum = np.zeros(ds.n_test, dtype=np.float64)
    p_tr_sum = np.zeros(ds.n_train, dtype=np.float64)
    blk = 64
    for i0 in range(0, S, blk):
        i1 = min(S, i0 + blk)
        xb = x_draws[i0:i1]
        bb = b_draws[i0:i1]
        ab = a_draws[i0:i1]
        m_te = xb[:, ds.test_i] * bb[:, ds.test_j] - ab[:, ds.test_j]
        pi_te_sum += np.sum(ndtr(m_te), axis=0)
        m_tr = xb[:, ds.train_i] * bb[:, ds.train_j] - ab[:, ds.train_j]
        p_tr_sum += np.sum(ndtr(ds.train_s[None, :] * m_tr), axis=0)

    pi_te = np.clip(pi_te_sum / S, 1e-15, 1.0 - 1e-15)
    p_true_te = np.where(ds.test_y == 1, pi_te, 1.0 - pi_te)
    qz_nll = float(-np.mean(np.log(p_true_te)))
    mu_tr = np.clip(p_tr_sum / S, 1e-15, 1.0)
    z_tr = np.exp(log_z_bar_obs)
    gap_est = float(np.mean(mu_tr / np.maximum(z_tr, 1e-3) - 1.0 - np.log(mu_tr / np.maximum(z_tr, 1e-3))))
    wall = time.perf_counter() - t0
    print(f"  [{chamber}] Done in {wall:.1f}s | S={S} draws | Frozen Q_z NLL={qz_nll:.5f} | est D_L gap={gap_est:.3e}", flush=True)

    out = {
        "x_draws": x_draws.astype(np.float32),
        "b_draws": b_draws.astype(np.float32),
        "a_draws": a_draws.astype(np.float32),
        "pi_hat_test_qz": pi_te,
        "qz_nll": np.array(qz_nll),
        "gap_est": np.array(gap_est),
        "wall_seconds": np.array(wall),
    }
    np.savez_compressed(cache_path, **out)
    return out


# ---------------------------------------------------------------------------
# 2. Metadata & helper calculations
# ---------------------------------------------------------------------------

def load_member_metadata(ds: RollcallDataset, chamber: str) -> pd.DataFrame:
    prefix = "S106" if chamber == "senate" else "H106"
    ch_norm = "Senate" if chamber == "senate" else "House"
    mem = pd.read_csv(ROOT_DIR / f"data/rollcall/{prefix}_members.csv")
    mem = mem[(mem["congress"] == 106) & (mem["chamber"] == ch_norm)].copy()
    mem = mem.drop_duplicates(subset=["icpsr"]).set_index("icpsr")
    df = mem.loc[ds.icpsr_ids].reset_index()

    # Clean short surname label e.g. "Jeffords (R-VT)"
    def _short_name(row):
        bio = str(row["bioname"])
        sur = bio.split(",")[0].strip().title()
        pcode = int(row["party_code"])
        ptag = "D" if pcode == 100 else ("R" if pcode == 200 else "I")
        st = str(row["state_abbrev"]).strip()
        return f"{sur} ({ptag}-{st})"

    df["short_name"] = df.apply(_short_name, axis=1)
    df["party_str"] = df["party_code"].map(lambda p: "D" if int(p) == 100 else ("R" if int(p) == 200 else "I"))
    # Fill any missing nominate_dim1/2 defensively
    df["nominate_dim1"] = df["nominate_dim1"].fillna(0.0).astype(float)
    df["nominate_dim2"] = df["nominate_dim2"].fillna(0.0).astype(float)
    return df


def party_color(p_str: str) -> str:
    if p_str == "D":
        return "#1f77b4"  # Democrat blue
    if p_str == "R":
        return "#d62728"  # Republican red
    return "#2ca02c"      # Independent green


def poisson_binomial_pmf(probs: np.ndarray) -> np.ndarray:
    m = len(probs)
    dp = np.zeros(m + 1, dtype=np.float64)
    dp[0] = 1.0
    for p in probs:
        dp[1:] = dp[1:] * (1.0 - p) + dp[:-1] * p
        dp[0] *= (1.0 - p)
    return dp


def pb_central_interval(probs: np.ndarray, alpha: float = 0.10) -> Tuple[int, int]:
    pmf = poisson_binomial_pmf(probs)
    cdf = np.cumsum(pmf)
    lo = int(np.searchsorted(cdf, 0.5 * alpha, side="left"))
    hi = int(np.searchsorted(cdf, 1.0 - 0.5 * alpha, side="left"))
    return lo, min(hi, len(probs))


def align_draws_to_dim1(x_draws: np.ndarray, b_draws: np.ndarray, dim1: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Align global sign flip (x, beta) -> (-x, -beta) so each draw correlates positively with dim1."""
    d1_c = dim1 - np.mean(dim1)
    dots = x_draws @ d1_c
    signs = np.where(dots >= 0.0, 1.0, -1.0)[:, None]
    return x_draws * signs, b_draws * signs


# ---------------------------------------------------------------------------
# 3. The 6 Visualizations
# ---------------------------------------------------------------------------

def plot_01_ideology_attribution(
    ds: RollcallDataset,
    mem: pd.DataFrame,
    pi_id1: np.ndarray,
    lpt_id1: np.ndarray,
    pi_str: np.ndarray,
    lpt_str: np.ndarray,
    chamber: str,
) -> Path:
    """Fig 01: Who & Which Bills Drive STRIDE's Gain (2D DW-NOMINATE attribution + bill polarization)."""
    apply_pub_style(font_size=9.5)
    ch_title = "106th U.S. Senate" if chamber == "senate" else "106th U.S. House"
    nll_id1 = -lpt_id1
    nll_str = -lpt_str
    dnll = nll_str - nll_id1  # negative = STRIDE better

    # Per-legislator mean ΔNLL
    leg_dnll = np.zeros(ds.I)
    leg_cnt = np.zeros(ds.I)
    np.add.at(leg_dnll, ds.test_i, dnll)
    np.add.at(leg_cnt, ds.test_i, 1.0)
    leg_dnll /= np.maximum(leg_cnt, 1.0)

    # Per-bill mean ΔNLL & partisan polarization |Yea_R - Yea_D| on full observed votes
    bill_dnll = np.zeros(ds.J)
    bill_cnt = np.zeros(ds.J)
    np.add.at(bill_dnll, ds.test_j, dnll)
    np.add.at(bill_cnt, ds.test_j, 1.0)
    bill_dnll /= np.maximum(bill_cnt, 1.0)

    is_d = (mem["party_str"].to_numpy() == "D")
    is_r = (mem["party_str"].to_numpy() == "R")
    bill_pol = np.zeros(ds.J)
    for j in range(ds.J):
        y_col = ds.y_full[:, j]
        yd = y_col[is_d & (y_col >= 0)]
        yr = y_col[is_r & (y_col >= 0)]
        bill_pol[j] = abs(float(np.mean(yr)) - float(np.mean(yd))) if (len(yd) > 0 and len(yr) > 0) else 0.0

    fig, axes = plt.subplots(
        1, 3, figsize=(19.8, 5.7), dpi=220,
        gridspec_kw={"width_ratios": [1.18, 1.0, 0.96], "wspace": 0.46},
    )
    fig.subplots_adjust(top=0.84, bottom=0.14, left=0.05, right=0.985)

    # Panel A: 2D DW-NOMINATE colored by per-legislator ΔNLL
    ax = axes[0]
    d1 = mem["nominate_dim1"].to_numpy()
    d2 = mem["nominate_dim2"].to_numpy()
    vmax = float(np.percentile(np.abs(leg_dnll), 98))
    norm = mcolors.TwoSlopeNorm(vmin=-vmax, vcenter=0.0, vmax=vmax * 0.45)
    sc = ax.scatter(
        d1, d2, c=leg_dnll, cmap="RdBu_r", norm=norm,
        s=58 if chamber == "senate" else 24, edgecolor="#222222", lw=0.45, alpha=0.92, zorder=4,
    )
    cb = fig.colorbar(sc, ax=ax, pad=0.025, fraction=0.045)
    cb.set_label("ΔNLL (blue = STRIDE better)", fontsize=8.0)

    # Annotate top 7 winning legislators cleanly with quadrant-aware placement inside axis frame
    top_idx = np.argsort(leg_dnll)[:7]
    # Add small padding to xlim/ylim so labels never clip edges
    ax.set_xlim(float(np.min(d1)) - 0.14, float(np.max(d1)) + 0.14)
    ax.set_ylim(float(np.min(d2)) - 0.12, float(np.max(d2)) + 0.12)
    y_shifts = [10, -13, 12, -14, 8, -10, 14]
    for k, i_leg in enumerate(top_idx):
        x0, y0 = float(d1[i_leg]), float(d2[i_leg])
        go_left = (x0 > 0.28)
        ox = -10 if go_left else 10
        ha = "right" if go_left else "left"
        oy = y_shifts[k % len(y_shifts)]
        if y0 > 0.82:
            oy = -11
        elif y0 < -0.82:
            oy = 10
        ax.annotate(
            mem.loc[i_leg, "short_name"],
            xy=(x0, y0),
            xytext=(ox, oy),
            textcoords="offset points",
            ha=ha, va="center",
            fontsize=6.9, fontweight="bold", color="#003B73",
            arrowprops=dict(arrowstyle="-", color="#005AB5", lw=0.75, alpha=0.75),
            zorder=7,
        )

    ax.axhline(0.0, color="#888888", ls=":", lw=0.8)
    ax.axvline(0.0, color="#888888", ls=":", lw=0.8)
    ax.set_xlabel("DW-NOMINATE Dim 1 (Liberal ← → Conservative)")
    ax.set_ylabel("DW-NOMINATE Dim 2 (Cross-Cutting / Regional)")
    n_win_leg = int(np.sum(leg_dnll < 0.0))
    ax.set_title(f"A. Legislator Gain on 2D Ideology ({n_win_leg}/{ds.I} improved)")
    ax.grid(True, ls=":", alpha=0.30)

    # Panel B: Per-bill ΔNLL vs Partisan Polarization
    ax = axes[1]
    ax.axhline(0.0, color="#222222", ls=":", lw=1.1, zorder=2)
    ax.scatter(
        bill_pol, bill_dnll,
        c=np.where(bill_dnll < 0, "#005AB5", "#D55E00"),
        s=18 if chamber == "senate" else 12, alpha=0.45, edgecolors="none", zorder=3,
    )
    # Binned mean ± SE trend
    edges = np.linspace(0.0, 1.0, 9)
    bx, by, bse = [], [], []
    for e0, e1 in zip(edges[:-1], edges[1:]):
        mask = (bill_pol >= e0) & (bill_pol < e1 + (1e-9 if e1 == 1.0 else 0.0))
        if np.sum(mask) >= 5:
            bx.append(float(np.mean(bill_pol[mask])))
            by.append(float(np.mean(bill_dnll[mask])))
            bse.append(float(np.std(bill_dnll[mask], ddof=1) / math.sqrt(np.sum(mask))))
    ax.errorbar(bx, by, yerr=bse, color="#003B73", marker="o", ms=5.5, lw=2.2, capsize=3.0, zorder=6, label="Binned mean ± SE")
    rho_b, _ = spearmanr(bill_pol, bill_dnll)
    n_win_b = int(np.sum(bill_dnll < 0.0))
    ax.set_xlabel("Bill Partisan Polarization |Yea_R − Yea_D|")
    ax.set_ylabel("Per-Bill ΔNLL (STRIDE − IDEAL-1D, ↓ better)")
    ax.set_title(f"B. Roll-Call Gain vs Polarization ({n_win_b}/{ds.J} improved, ρ={rho_b:+.2f})")
    ax.set_ylim(float(np.percentile(bill_dnll, 1)) * 1.15, float(np.percentile(bill_dnll, 99.5)) * 1.35 + 0.01)
    ax.grid(True, ls=":", alpha=0.30)
    ax.legend(loc="lower right", fontsize=8.0)

    # Panel C: Top-12 Biggest Winning Legislators
    ax = axes[2]
    top12 = np.argsort(leg_dnll)[:12]
    ys = np.arange(len(top12))
    cols = [party_color(mem.loc[i, "party_str"]) for i in top12]
    vals = leg_dnll[top12]
    ax.barh(ys, vals, height=0.68, color=cols, alpha=0.85, edgecolor="#222222", lw=0.6, zorder=3)
    ax.axvline(0.0, color="#222222", ls=":", lw=1.0)
    lbls = [f"{mem.loc[i, 'short_name']}  (|d2|={abs(d2[i]):.2f})" for i in top12]
    ax.set_yticks(ys)
    ax.set_yticklabels(lbls, fontsize=7.6)
    ax.invert_yaxis()
    ax.set_xlabel("Per-Legislator ΔNLL (STRIDE − IDEAL-1D)")
    ax.set_title("C. Top-12 Rescued Legislators (Party-Colored)")
    ax.grid(axis="x", ls=":", alpha=0.30)

    fig.suptitle(
        f"{ch_title} (Seed 0): Where STRIDE (N=16) Beats Standard Bayes (IDEAL-1D)",
        fontsize=12.2, fontweight="bold", y=0.955,
    )
    out_png = OUT_FIG_DIR / f"01_{chamber}_ideology_attribution.png"
    fig.savefig(out_png, dpi=220)
    fig.savefig(out_png.with_suffix(".pdf"))
    plt.close(fig)
    return out_png


def plot_02_vote_matrix_and_dual_weights(
    ds: RollcallDataset,
    mem: pd.DataFrame,
    z_bar_obs: np.ndarray,
    lpt_id1: np.ndarray,
    lpt_str: np.ndarray,
    chamber: str,
) -> Path:
    """Fig 02: Sorted Roll-Call Matrix, PrO Dual Attention 1/z_bar & Held-Out Surprise Pockets."""
    apply_pub_style(font_size=9.2)
    ch_title = "106th U.S. Senate" if chamber == "senate" else "106th U.S. House"

    # Sort legislators by DW-NOMINATE dim1 (liberal -> conservative)
    leg_order = np.argsort(mem["nominate_dim1"].to_numpy())
    inv_leg = np.empty(ds.I, dtype=int)
    inv_leg[leg_order] = np.arange(ds.I)

    # Orient each bill so Republican-leaning Yea appears positive, then sort bills by (Yea_R - Yea_D)
    is_d = (mem["party_str"].to_numpy() == "D")
    is_r = (mem["party_str"].to_numpy() == "R")
    bill_signed_pol = np.zeros(ds.J)
    for j in range(ds.J):
        yc = ds.y_full[:, j]
        yd = yc[is_d & (yc >= 0)]
        yr = yc[is_r & (yc >= 0)]
        bill_signed_pol[j] = (float(np.mean(yr)) - float(np.mean(yd))) if (len(yd) > 0 and len(yr) > 0) else 0.0
    # Sort bills by signed partisan lean (Dem-Yea -> bipartisan/cross-cutting -> Rep-Yea)
    bill_order = np.argsort(bill_signed_pol)
    inv_bill = np.empty(ds.J, dtype=int)
    inv_bill[bill_order] = np.arange(ds.J)

    # Build 4 matrices in sorted coordinates (I x J)
    mat_y = ds.y_full[np.ix_(leg_order, bill_order)].astype(np.float64)
    mat_y[mat_y < 0] = np.nan

    # Training dual weight log10(1/z_bar)
    mat_w = np.full((ds.I, ds.J), np.nan)
    mat_w[inv_leg[ds.train_i], inv_bill[ds.train_j]] = np.log10(1.0 / np.maximum(z_bar_obs, 1e-3))

    # Held-out IDEAL-1D log-loss & Δlog-loss (STRIDE - IDEAL-1D)
    # Coarsen slightly into spatial bins ONLY for panels C & D if House is very dense so sparse 20% test dots are clearly visible
    mat_loss1 = np.full((ds.I, ds.J), np.nan)
    mat_loss1[inv_leg[ds.test_i], inv_bill[ds.test_j]] = -lpt_id1

    mat_dloss = np.full((ds.I, ds.J), np.nan)
    mat_dloss[inv_leg[ds.test_i], inv_bill[ds.test_j]] = (-lpt_str) - (-lpt_id1)

    # For clean visibility of sparse 20% test mask, pool into block averages (2x4 Senate, 4x6 House) for Panels B, C, D
    bi, bj = (2, 4) if chamber == "senate" else (4, 6)
    def _pool_nanmean(M: np.ndarray) -> np.ndarray:
        ni, nj = M.shape[0] // bi, M.shape[1] // bj
        M_c = M[:ni * bi, :nj * bj].reshape(ni, bi, nj, bj)
        with np.errstate(all="ignore"):
            return np.nanmean(M_c, axis=(1, 3))

    w_pool = _pool_nanmean(mat_w)
    l1_pool = _pool_nanmean(mat_loss1)
    dl_pool = _pool_nanmean(mat_dloss)

    fig, axes = plt.subplots(2, 2, figsize=(15.4, 9.2), dpi=220)
    fig.subplots_adjust(hspace=0.30, wspace=0.18, top=0.90, bottom=0.07, left=0.06, right=0.96)

    # Dem/Rep boundary line in sorted legislator order
    sorted_parties = mem["party_str"].to_numpy()[leg_order]
    n_dem = int(np.sum(sorted_parties == "D"))

    # Panel A: Observed votes
    ax = axes[0, 0]
    cmap_y = mcolors.ListedColormap(["#E8EEF5", "#2B5B84"])
    cmap_y.set_bad("#F7F7F7")
    im = ax.imshow(mat_y, aspect="auto", interpolation="nearest", cmap=cmap_y, vmin=0, vmax=1)
    ax.axhline(n_dem - 0.5, color="#FFD700", ls="--", lw=1.2)
    ax.set_ylabel("Legislators (Dem ↑ / Rep ↓ by DW-NOM1)")
    ax.set_xlabel("Roll Calls (Sorted Dem-Yea → Cross-Cutting → Rep-Yea)")
    ax.set_title("A. Observed Votes (Dark = Yea, Light = Nay)")

    # Panel B: PrO Dual Attention log10(1/z_bar)
    ax = axes[0, 1]
    im = ax.imshow(w_pool, aspect="auto", interpolation="nearest", cmap="magma", vmin=0.0, vmax=float(np.nanpercentile(w_pool, 99.2)))
    ax.axhline((n_dem - 0.5) / bi, color="#00FFFF", ls="--", lw=1.2)
    cb = fig.colorbar(im, ax=ax, pad=0.02, fraction=0.042)
    cb.set_label(r"Mean $\log_{10}(1/\bar{z}_{ij})$", fontsize=8.0)
    ax.set_ylabel("Legislator Blocks (Dem ↑ / Rep ↓)")
    ax.set_xlabel("Roll-Call Blocks (Dem-Yea → Cross-Cutting → Rep-Yea)")
    ax.set_title(r"B. STRIDE PrO Dual Weight $\log_{10}(1/\bar{z}_{ij})$ (Training Attention)")

    # Panel C: IDEAL-1D Held-Out Surprise
    ax = axes[1, 0]
    im = ax.imshow(l1_pool, aspect="auto", interpolation="nearest", cmap="inferno", vmin=0.0, vmax=float(np.nanpercentile(l1_pool, 99.0)))
    ax.axhline((n_dem - 0.5) / bi, color="#00FFFF", ls="--", lw=1.2)
    cb = fig.colorbar(im, ax=ax, pad=0.02, fraction=0.042)
    cb.set_label("Mean Held-Out NLL (nats)", fontsize=8.0)
    ax.set_ylabel("Legislator Blocks (Dem ↑ / Rep ↓)")
    ax.set_xlabel("Roll-Call Blocks (Dem-Yea → Cross-Cutting → Rep-Yea)")
    ax.set_title("C. Standard Bayes (IDEAL-1D) Held-Out Surprise Pockets")

    # Panel D: Held-Out ΔLoss (STRIDE - IDEAL-1D)
    ax = axes[1, 1]
    vlim = float(np.nanpercentile(np.abs(dl_pool), 98.5))
    im = ax.imshow(dl_pool, aspect="auto", interpolation="nearest", cmap="RdBu_r", vmin=-vlim, vmax=vlim)
    ax.axhline((n_dem - 0.5) / bi, color="#222222", ls="--", lw=1.2)
    cb = fig.colorbar(im, ax=ax, pad=0.02, fraction=0.042)
    cb.set_label("ΔNLL (Blue = STRIDE Rescue, Red = Bayes)", fontsize=8.0)
    ax.set_ylabel("Legislator Blocks (Dem ↑ / Rep ↓)")
    ax.set_xlabel("Roll-Call Blocks (Dem-Yea → Cross-Cutting → Rep-Yea)")
    ax.set_title("D. Where STRIDE Rescues Bayes (Held-Out ΔNLL Heatmap)")

    fig.suptitle(
        f"{ch_title} (Seed 0): Vote Structure, PrO Dual Attention (1/z̄), and Held-Out Rescue Map",
        fontsize=12.2, fontweight="bold", y=0.96,
    )
    out_png = OUT_FIG_DIR / f"02_{chamber}_vote_matrix_and_dual_weights.png"
    fig.savefig(out_png, dpi=220)
    fig.savefig(out_png.with_suffix(".pdf"))
    plt.close(fig)
    return out_png


def plot_03_logodds_deformation(
    ds: RollcallDataset,
    pi_id1: np.ndarray,
    lpt_id1: np.ndarray,
    lpt_id2: np.ndarray,
    pi_str: np.ndarray,
    lpt_str: np.ndarray,
    lpt_ppb: np.ndarray,
    z_bar_obs: np.ndarray,
    p_train_id1: np.ndarray,
    chamber: str,
) -> Path:
    """Fig 03: Log-Odds Hedging Deformation, Tail Shock CCDF & PrO Weighting Mechanism."""
    apply_pub_style(font_size=9.5)
    ch_title = "106th U.S. Senate" if chamber == "senate" else "106th U.S. House"

    fig, axes = plt.subplots(1, 3, figsize=(17.6, 5.4), dpi=220)
    fig.subplots_adjust(wspace=0.27, top=0.84, bottom=0.14, left=0.055, right=0.985)

    # Panel A: Log-odds deformation logit(pi_STRIDE) vs logit(pi_IDEAL1D)
    ax = axes[0]
    lo_id1 = logit(np.clip(pi_id1, 1e-6, 1.0 - 1e-6))
    lo_str = logit(np.clip(pi_str, 1e-6, 1.0 - 1e-6))
    # Subsample House points for clean scatter rendering
    rng = np.random.default_rng(0)
    idx_plot = rng.choice(len(lo_id1), size=min(10_000, len(lo_id1)), replace=False)
    y_sub = ds.test_y[idx_plot]
    ax.scatter(lo_id1[idx_plot][y_sub == 1], lo_str[idx_plot][y_sub == 1],
               color="#1f77b4", s=5, alpha=0.18, edgecolors="none", label="True Yea (y=1)")
    ax.scatter(lo_id1[idx_plot][y_sub == 0], lo_str[idx_plot][y_sub == 0],
               color="#d62728", s=5, alpha=0.18, edgecolors="none", label="True Nay (y=0)")

    # Binned median curve
    q_edges = np.percentile(lo_id1, np.linspace(0.5, 99.5, 22))
    qx, qy = [], []
    for a0, a1 in zip(q_edges[:-1], q_edges[1:]):
        m = (lo_id1 >= a0) & (lo_id1 <= a1)
        if np.sum(m) >= 20:
            qx.append(float(np.median(lo_id1[m])))
            qy.append(float(np.median(lo_str[m])))
    ax.plot(qx, qy, color="#003B73", lw=2.3, zorder=6, label="STRIDE median curve")
    lim = 9.0
    ax.plot([-lim, lim], [-lim, lim], color="#111111", ls="--", lw=1.1, alpha=0.7, label="Identity (no change)")
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_xlabel(r"IDEAL-1D Predicted Log-Odds $\mathrm{logit}(\hat{\pi}_{\mathrm{Bayes}})$")
    ax.set_ylabel(r"STRIDE (N=16) Predicted Log-Odds $\mathrm{logit}(\hat{\pi}_{\mathrm{STRIDE}})$")
    ax.set_title("A. Predictive Log-Odds Deformation (Tail Hedging)")
    ax.grid(True, ls=":", alpha=0.35)
    ax.legend(loc="upper left", fontsize=7.6, markerscale=2.2)

    # Panel B: Survival Function (CCDF) of Held-Out Per-Vote Surprises
    ax = axes[1]
    grid = np.linspace(0.5, 10.5, 200)
    curves = [
        ("IDEAL-1D", -lpt_id1, style_for("bayes")),
        ("IDEAL-2D", -lpt_id2, style_for("bayes_d10_flex")),
        ("PP-MCMC-Block (N=16)", -lpt_ppb, style_for("pp_bip")),
        ("STRIDE (N=16)", -lpt_str, style_for("stride")),
    ]
    for lbl, losses, st in curves:
        ccdf = np.array([np.mean(losses > t) for t in grid])
        lw = 2.4 if "STRIDE" in lbl else 1.7
        ax.plot(grid, np.maximum(ccdf, 1e-6), color=st.color, ls=st.linestyle, lw=lw, label=lbl, zorder=6 if "STRIDE" in lbl else 4)
    ax.axvline(5.0, color="#666666", ls=":", lw=1.0)
    ax.set_yscale("log")
    ax.set_ylim(max(0.5 / ds.n_test, 1e-5), 0.35)
    ax.set_xlabel("Held-Out Surprise Threshold τ (nats = −log p_true)")
    ax.set_ylabel("Fraction of Held-Out Votes with Loss > τ")
    ax.set_title("B. Extreme-Surprise Tail CCDF (↓ Safer Tails)")
    ax.grid(True, which="both", ls=":", alpha=0.35)
    ax.legend(loc="upper right", fontsize=7.8)

    # Panel C: PrO Mechanism — Dual Weight 1/z_bar vs IDEAL-1D Training Probability
    ax = axes[2]
    w_tr = 1.0 / np.maximum(z_bar_obs, 1e-3)
    idx_tr = rng.choice(len(w_tr), size=min(12_000, len(w_tr)), replace=False)
    ax.scatter(p_train_id1[idx_tr], w_tr[idx_tr], color="#005AB5", s=6, alpha=0.16, edgecolors="none")
    # Binned median & 90th percentile
    pbins = np.linspace(0.0, 1.0, 21)
    px, pmed, p90 = [], [], []
    for p0, p1 in zip(pbins[:-1], pbins[1:]):
        m = (p_train_id1 >= p0) & (p_train_id1 < p1 + (1e-9 if p1 == 1.0 else 0.0))
        if np.sum(m) >= 20:
            px.append(float(np.mean(p_train_id1[m])))
            pmed.append(float(np.median(w_tr[m])))
            p90.append(float(np.percentile(w_tr[m], 90)))
    ax.plot(px, pmed, color="#003B73", lw=2.3, label="Median PrO weight 1/z̄")
    ax.plot(px, p90, color="#D55E00", ls="--", lw=1.7, label="90th percentile weight")
    ax.plot(px, 1.0 / np.maximum(px, 0.03), color="#555555", ls=":", lw=1.3, label="1 / p_Bayes reference")
    ax.set_yscale("log")
    ax.set_ylim(0.95, max(float(np.percentile(w_tr, 99.8)) * 1.4, 30.0))
    ax.set_xlabel("IDEAL-1D Training Likelihood p_Bayes(y_ij)")
    ax.set_ylabel(r"Fitted STRIDE Dual Weight $1/\bar{z}_{ij}$ (log scale)")
    ax.set_title("C. PrO Mechanism: Automatic Upweighting of Maverick Votes")
    ax.grid(True, which="both", ls=":", alpha=0.35)
    ax.legend(loc="upper right", fontsize=7.6)

    fig.suptitle(
        f"{ch_title} (Seed 0): How STRIDE (N=16) Reshapes Predictions & Protects Against Tail Shocks",
        fontsize=12.2, fontweight="bold", y=0.955,
    )
    out_png = OUT_FIG_DIR / f"03_{chamber}_logodds_deformation.png"
    fig.savefig(out_png, dpi=220)
    fig.savefig(out_png.with_suffix(".pdf"))
    plt.close(fig)
    return out_png


def plot_04_legislator_coverage_repair(
    ds: RollcallDataset,
    mem: pd.DataFrame,
    pi_id1: np.ndarray,
    pi_str: np.ndarray,
    chamber: str,
) -> Path:
    """Fig 04: Legislator Held-Out Yea-Count Coverage Diagnostic (IDEAL-1D vs STRIDE N=16)."""
    apply_pub_style(font_size=9.5)
    ch_title = "106th U.S. Senate" if chamber == "senate" else "106th U.S. House"

    def _leg_stats(pi: np.ndarray):
        z_res = np.zeros(ds.I)
        sd_y = np.zeros(ds.I)
        cov90 = np.zeros(ds.I, dtype=bool)
        for i in range(ds.I):
            mask = (ds.test_i == i)
            p_i = np.clip(pi[mask], 1e-12, 1.0 - 1e-12)
            y_obs = int(np.sum(ds.test_y[mask]))
            mu = float(np.sum(p_i))
            sd = math.sqrt(max(float(np.sum(p_i * (1.0 - p_i))), 1e-12))
            lo, hi = pb_central_interval(p_i, alpha=0.10)
            z_res[i] = (y_obs - mu) / sd
            sd_y[i] = sd
            cov90[i] = (lo <= y_obs <= hi)
        return z_res, sd_y, cov90

    z1, sd1, c1 = _leg_stats(pi_id1)
    zs, sds, cs = _leg_stats(pi_str)
    d1 = mem["nominate_dim1"].to_numpy()
    order = np.argsort(d1)

    fig, axes = plt.subplots(1, 3, figsize=(17.6, 5.4), dpi=220)
    fig.subplots_adjust(wspace=0.27, top=0.84, bottom=0.14, left=0.055, right=0.985)

    # Panel A: Standardized residuals sorted by DW-NOMINATE dim1
    ax = axes[0]
    xs = np.arange(ds.I)
    ax.axhspan(-1.645, 1.645, color="#E8F4E8", alpha=0.55, zorder=1, label="Nominal 90% band (±1.645)")
    ax.axhline(1.645, color="#222222", ls="--", lw=0.9, alpha=0.7)
    ax.axhline(-1.645, color="#222222", ls="--", lw=0.9, alpha=0.7)
    ax.scatter(xs, z1[order], color="#4D4D4D", marker="x", s=22 if chamber == "senate" else 11, alpha=0.75,
               label=f"IDEAL-1D (Cov90={np.mean(c1):.3f})", zorder=3)
    ax.scatter(xs, zs[order], color="#005AB5", marker="o", s=22 if chamber == "senate" else 11, alpha=0.75,
               label=f"STRIDE N=16 (Cov90={np.mean(cs):.3f})", zorder=4)
    # Highlight rescued legislators (missed by IDEAL-1D, covered by STRIDE)
    rescued = (~c1) & cs
    ax.scatter(xs[rescued[order]], z1[order][rescued[order]], facecolors="none", edgecolors="#D55E00",
               s=65 if chamber == "senate" else 34, lw=1.2, zorder=5, label=f"Rescued by STRIDE (n={int(np.sum(rescued))})")
    ax.set_ylim(-5.2, 5.2)
    ax.set_xlabel("Legislators Sorted by DW-NOMINATE Dim 1 (Liberal → Conservative)")
    ax.set_ylabel("Standardized Held-Out Yea-Count Residual (z-score)")
    ax.set_title("A. Legislator Held-Out Vote-Total Residuals")
    ax.grid(True, ls=":", alpha=0.30)
    ax.legend(loc="upper right", fontsize=7.2)

    # Panel B: Predictive SD(Y_i) STRIDE vs IDEAL-1D colored by |DW-NOM1| (moderate vs extreme)
    ax = axes[1]
    ext = np.abs(d1)
    sc = ax.scatter(sd1, sds, c=ext, cmap="viridis_r", s=40 if chamber == "senate" else 16,
                    edgecolor="#222222", lw=0.35, alpha=0.9, zorder=4)
    cb = fig.colorbar(sc, ax=ax, pad=0.02, fraction=0.046)
    cb.set_label("|DW-NOM1| (yellow=moderate, purple=extreme)", fontsize=7.6)
    lo_s, hi_s = min(sd1.min(), sds.min()) * 0.92, max(sd1.max(), sds.max()) * 1.05
    ax.plot([lo_s, hi_s], [lo_s, hi_s], color="#222222", ls="--", lw=1.1, label="Equal SD")
    ax.set_xlim(lo_s, hi_s)
    ax.set_ylim(lo_s, hi_s)
    ax.set_xlabel(r"IDEAL-1D Predictive $\mathrm{SD}(Y_i)$")
    ax.set_ylabel(r"STRIDE (N=16) Predictive $\mathrm{SD}(Y_i)$")
    ax.set_title("B. Adaptive Uncertainty Expansion on Moderates")
    ax.grid(True, ls=":", alpha=0.35)

    # Panel C: 90% Coverage by Ideological Tercile (Moderates vs Mid vs Extreme)
    ax = axes[2]
    q1, q2 = np.quantile(ext, [1/3, 2/3])
    groups = [
        ("Moderates\n(lowest |d1|)", ext <= q1),
        ("Middle\nTercile", (ext > q1) & (ext <= q2)),
        ("Ideologues\n(highest |d1|)", ext > q2),
        ("All\nLegislators", np.ones(ds.I, dtype=bool)),
    ]
    gx = np.arange(len(groups))
    w = 0.34
    v_id1 = [float(np.mean(c1[m])) for _, m in groups]
    v_str = [float(np.mean(cs[m])) for _, m in groups]
    ax.axhline(0.90, color="#222222", ls="--", lw=1.2, label="Nominal 90%")
    ax.bar(gx - w/2, v_id1, width=w, color=style_for("bayes").color, alpha=0.88, edgecolor="#222222", lw=0.7, label="IDEAL-1D (Bayes)")
    ax.bar(gx + w/2, v_str, width=w, color=style_for("stride").color, alpha=0.88, edgecolor="#222222", lw=0.7, label="STRIDE (N=16)")
    for xi, (a, b) in enumerate(zip(v_id1, v_str)):
        ax.text(xi - w/2, a + 0.012, f"{a:.2f}", ha="center", va="bottom", fontsize=7.5)
        ax.text(xi + w/2, b + 0.012, f"{b:.2f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#003B73")
    ax.set_xticks(gx)
    ax.set_xticklabels([g[0] for g in groups], fontsize=8.3)
    ax.set_ylim(0.55, 1.02)
    ax.set_ylabel("Empirical 90% Coverage (PB-Cov90)")
    ax.set_title("C. Coverage Repair Stratified by Ideological Extremity")
    ax.grid(axis="y", ls=":", alpha=0.35)
    ax.legend(loc="lower right", fontsize=7.8)

    fig.suptitle(
        f"{ch_title} (Seed 0): Legislator-Level Held-Out Vote-Total Coverage Repair",
        fontsize=12.2, fontweight="bold", y=0.955,
    )
    out_png = OUT_FIG_DIR / f"04_{chamber}_legislator_coverage_repair.png"
    fig.savefig(out_png, dpi=220)
    fig.savefig(out_png.with_suffix(".pdf"))
    plt.close(fig)
    return out_png


def plot_05_latent_ideal_points_and_dim2(
    ds: RollcallDataset,
    mem: pd.DataFrame,
    x_id1: np.ndarray,
    x_str: np.ndarray,
    chamber: str,
) -> Path:
    """Fig 05: Latent Ideal-Point Caterpillar, Maverick Marginal Densities & Dim-2 Discovery."""
    apply_pub_style(font_size=9.5)
    ch_title = "106th U.S. Senate" if chamber == "senate" else "106th U.S. House"
    d1 = mem["nominate_dim1"].to_numpy()
    d2 = mem["nominate_dim2"].to_numpy()

    # Standardize each posterior's global scale ONLY for clean visual comparison on same x-axis?
    # Better: keep true posterior scale of x_i (prior is N(0,1) for BOTH IDEAL-1D and STRIDE!)
    m_id1 = np.mean(x_id1, axis=0)
    lo_id1, hi_id1 = np.quantile(x_id1, [0.05, 0.95], axis=0)
    sd_id1 = np.std(x_id1, axis=0)

    m_str = np.mean(x_str, axis=0)
    lo_str, hi_str = np.quantile(x_str, [0.05, 0.95], axis=0)
    sd_str = np.std(x_str, axis=0)

    order = np.argsort(m_id1)

    fig = plt.figure(figsize=(18.2, 6.2), dpi=220)
    gs = fig.add_gridspec(2, 3, width_ratios=[1.25, 1.35, 1.05], wspace=0.28, hspace=0.42,
                          top=0.86, bottom=0.11, left=0.048, right=0.985)

    # Panel A (left, spanning 2 rows): Caterpillar plot of IDEAL-1D vs STRIDE Q_{z_bar}
    ax = fig.add_subplot(gs[:, 0])
    # Show all 102 Senators; on House show every 4th legislator (~110 evenly spaced) so bars stay crisp
    step = 1 if chamber == "senate" else 4
    sub_ord = order[::step]
    ys = np.arange(len(sub_ord))
    for k, i_leg in enumerate(sub_ord):
        pcol = party_color(mem.loc[i_leg, "party_str"])
        # STRIDE 90% interval (translucent thick band)
        ax.plot([lo_str[i_leg], hi_str[i_leg]], [k, k], color=pcol, lw=2.3, alpha=0.38, zorder=2)
        ax.scatter(m_str[i_leg], k, color=pcol, s=14, edgecolor="#111111", lw=0.35, zorder=5)
        # IDEAL-1D 90% interval (dark thin tick)
        ax.plot([lo_id1[i_leg], hi_id1[i_leg]], [k, k], color="#111111", lw=1.2, alpha=0.85, zorder=4)

    ax.axvline(0.0, color="#888888", ls=":", lw=0.9)
    ax.set_yticks([])
    ax.set_ylabel(f"Legislators Ranked by IDEAL-1D ({len(sub_ord)} shown)")
    ax.set_xlabel(r"Latent Ideal Point $x_i$ (Sign-Aligned, Prior $\mathcal{N}(0,1)$)")
    ax.set_title(f"A. Posterior 90% Intervals: STRIDE (wide color) vs IDEAL-1D (black)")
    ax.grid(axis="x", ls=":", alpha=0.35)
    h_d = plt.Line2D([0], [0], color="#1f77b4", lw=3, alpha=0.5, label="STRIDE 90% CI (Dem)")
    h_r = plt.Line2D([0], [0], color="#d62728", lw=3, alpha=0.5, label="STRIDE 90% CI (Rep)")
    h_b = plt.Line2D([0], [0], color="#111111", lw=1.4, label="IDEAL-1D 90% CI (Bayes)")
    ax.legend(handles=[h_d, h_r, h_b], loc="lower right", fontsize=7.4)

    # Panel B (middle, 3x2 spotlights): 2 true party-line partisans (low |d2|) + 4 top mavericks
    gs_mid = gs[:, 1].subgridspec(3, 2, wspace=0.22, hspace=0.52)
    is_d_all = (mem["party_str"].to_numpy() == "D")
    is_r_all = (mem["party_str"].to_numpy() == "R")
    d_cut = float(np.quantile(d1[is_d_all], 0.45))
    r_cut = float(np.quantile(d1[is_r_all], 0.55))
    is_solid_d = is_d_all & (d1 <= d_cut) & (np.abs(d2) <= 0.25)
    is_solid_r = is_r_all & (d1 >= r_cut) & (np.abs(d2) <= 0.25)
    if not np.any(is_solid_d):
        is_solid_d = is_d_all & (d1 <= d_cut)
    if not np.any(is_solid_r):
        is_solid_r = is_r_all & (d1 >= r_cut)
    solid_d = int(np.where(is_solid_d)[0][np.argmin(sd_str[is_solid_d])])
    solid_r = int(np.where(is_solid_r)[0][np.argmin(sd_str[is_solid_r])])
    top_mav = [int(i) for i in np.argsort(sd_str)[::-1] if i not in (solid_d, solid_r)][:4]
    spotlights = [(solid_d, "Solid Dem"), (solid_r, "Solid Rep")] + [(idx, "Maverick / Wide Q*") for idx in top_mav]

    lim_x = max(8.5, float(np.percentile(np.abs(x_str), 99.6)) + 0.5)
    x_grid = np.linspace(-lim_x, lim_x, 260)
    for k, (i_leg, role_tag) in enumerate(spotlights):
        ax_m = fig.add_subplot(gs_mid[k // 2, k % 2])
        pcol = party_color(mem.loc[i_leg, "party_str"])
        # KDE for STRIDE
        kde_s = gaussian_kde(x_str[:, i_leg])
        ys_s = kde_s(x_grid)
        ax_m.fill_between(x_grid, ys_s, color=pcol, alpha=0.35, label="STRIDE Q*")
        ax_m.plot(x_grid, ys_s, color=pcol, lw=1.6)
        # Histogram / narrow KDE for IDEAL-1D (scale height to fit nicely with STRIDE)
        kde_b = gaussian_kde(x_id1[:, i_leg])
        ys_b = kde_b(x_grid)
        ys_b_scaled = ys_b * (np.max(ys_s) * 1.15 / max(np.max(ys_b), 1e-9))
        ax_m.plot(x_grid, ys_b_scaled, color="#222222", ls="--", lw=1.2, label="IDEAL-1D (rescaled)")
        ax_m.axvline(m_id1[i_leg], color="#222222", ls=":", lw=0.8, alpha=0.6)
        ax_m.set_title(f"{mem.loc[i_leg, 'short_name']} — {role_tag}\n(SD: {sd_id1[i_leg]:.2f} → {sd_str[i_leg]:.2f}, |d2|={abs(d2[i_leg]):.2f})",
                       fontsize=7.3)
        ax_m.set_yticks([])
        ax_m.tick_params(axis="x", labelsize=7.0)
        if k == 0:
            ax_m.legend(loc="upper right", fontsize=6.3)

    # Panel C (top-right & bottom-right): Does STRIDE discover Dim-2? SD(x_i) vs |DW-NOM2| and vs |DW-NOM1|
    ax_c1 = fig.add_subplot(gs[0, 2])
    cols_p = [party_color(p) for p in mem["party_str"]]
    ax_c1.scatter(np.abs(d2), sd_str, c=cols_p, s=34 if chamber == "senate" else 14,
                  edgecolor="#222222", lw=0.35, alpha=0.82)
    rho2, pval2 = spearmanr(np.abs(d2), sd_str)
    # Linear fit visual guide
    z_fit = np.polyfit(np.abs(d2), sd_str, 1)
    xf = np.linspace(0.0, float(np.max(np.abs(d2))), 50)
    ax_c1.plot(xf, np.polyval(z_fit, xf), color="#111111", ls="--", lw=1.4)
    ax_c1.set_xlabel("|DW-NOMINATE Dim 2| (Off-Axis Ideology)")
    ax_c1.set_ylabel(r"STRIDE Posterior $\mathrm{SD}(x_i)$")
    ax_c1.set_title(f"C1. Off-Axis Discovery: ρ = {rho2:+.2f} (p = {pval2:.1e})")
    ax_c1.grid(True, ls=":", alpha=0.35)

    ax_c2 = fig.add_subplot(gs[1, 2])
    ax_c2.scatter(np.abs(d1), sd_str / np.maximum(sd_id1, 1e-6), c=cols_p,
                  s=34 if chamber == "senate" else 14, edgecolor="#222222", lw=0.35, alpha=0.82)
    rho1, pval1 = spearmanr(np.abs(d1), sd_str / np.maximum(sd_id1, 1e-6))
    ax_c2.axhline(1.0, color="#222222", ls=":", lw=1.0)
    ax_c2.set_yscale("log")
    ax_c2.set_xlabel("|DW-NOMINATE Dim 1| (0 = Moderate, 1 = Extreme)")
    ax_c2.set_ylabel(r"Uncertainty Inflation $\mathrm{SD}_{\mathrm{STRIDE}} / \mathrm{SD}_{\mathrm{Bayes}}$")
    ax_c2.set_title(f"C2. Posterior Spread Ratio (med = {np.median(sd_str/sd_id1):.1f}×, ρ={rho1:+.2f})")
    ax_c2.grid(True, which="both", ls=":", alpha=0.35)

    fig.suptitle(
        f"{ch_title} (Seed 0): Latent Posterior $Q_{{\\bar{{z}}}}(x)$ — Maverick Broadening & Discovery of Missing 2nd Dimension",
        fontsize=12.0, fontweight="bold", y=0.96,
    )
    out_png = OUT_FIG_DIR / f"05_{chamber}_latent_ideal_points_and_dim2.png"
    fig.savefig(out_png, dpi=220)
    fig.savefig(out_png.with_suffix(".pdf"))
    plt.close(fig)
    return out_png


def plot_06_mixture_of_1d_worlds_pca(
    ds: RollcallDataset,
    mem: pd.DataFrame,
    x_id1: np.ndarray,
    b_id1: np.ndarray,
    x_str: np.ndarray,
    b_str: np.ndarray,
    chamber: str,
) -> Path:
    """Fig 06: Mixture of 1D Worlds — Sign-Invariant Subspace Spectrum & Posterior World PCA."""
    apply_pub_style(font_size=9.5)
    ch_title = "106th U.S. Senate" if chamber == "senate" else "106th U.S. House"
    d1 = mem["nominate_dim1"].to_numpy()
    d2 = mem["nominate_dim2"].to_numpy()

    # Sign-invariant second-moment matrix M_x = (1/S) X^T X (exact invariant to x -> -x)
    M_id1 = (x_id1.T @ x_id1) / float(x_id1.shape[0])
    M_str = (x_str.T @ x_str) / float(x_str.shape[0])
    evals_id1, evecs_id1 = np.linalg.eigh(M_id1)
    evals_str, evecs_str = np.linalg.eigh(M_str)
    evals_id1 = evals_id1[::-1]
    evecs_id1 = evecs_id1[:, ::-1]
    evals_str = evals_str[::-1]
    evecs_str = evecs_str[:, ::-1]

    # Normalized spectrum (fraction of total energy) & effective participation rank
    f_id1 = np.maximum(evals_id1, 0.0) / np.sum(np.maximum(evals_id1, 0.0))
    f_str = np.maximum(evals_str, 0.0) / np.sum(np.maximum(evals_str, 0.0))
    erank_id1 = float(1.0 / np.sum(f_id1 ** 2))
    erank_str = float(1.0 / np.sum(f_str ** 2))

    # Align top 2 eigenvectors of STRIDE with dim1 / dim2 for interpretability
    v1 = evecs_str[:, 0] * (1.0 if np.dot(evecs_str[:, 0], d1) >= 0 else -1.0)
    v2 = evecs_str[:, 1] * (1.0 if np.dot(evecs_str[:, 1], d2) >= 0 else -1.0)

    # Project each drawn world x^(s) (oriented with v1) onto (v1, v2)
    def _proj(X):
        p1 = X @ v1
        sgn = np.where(p1 >= 0.0, 1.0, -1.0)
        return p1 * sgn, (X @ v2) * sgn

    u1_s, u2_s = _proj(x_str)
    u1_b, u2_b = _proj(x_id1)

    # Also compute each draw's |corr(x^(s), dim2)|
    d2_c = d2 - np.mean(d2)
    d2_n = np.linalg.norm(d2_c)
    xs_c = x_str - np.mean(x_str, axis=1, keepdims=True)
    corr_d2 = np.abs((xs_c @ d2_c) / (np.linalg.norm(xs_c, axis=1) * d2_n + 1e-12))

    fig, axes = plt.subplots(1, 3, figsize=(17.8, 5.4), dpi=220)
    fig.subplots_adjust(wspace=0.28, top=0.84, bottom=0.14, left=0.055, right=0.985)

    # Panel A: Sign-invariant eigenvalue spectrum (top 15 modes)
    ax = axes[0]
    k_top = 15
    ks = np.arange(1, k_top + 1)
    ax.plot(ks, f_id1[:k_top], color=style_for("bayes").color, marker="x", ls=":", lw=2.0, ms=6.2,
            label=f"IDEAL-1D (eff. rank = {erank_id1:.2f}, λ₁={f_id1[0]*100:.1f}%)")
    ax.plot(ks, f_str[:k_top], color=style_for("stride").color, marker="o", ls="-", lw=2.4, ms=6.0,
            label=f"STRIDE Q* (eff. rank = {erank_str:.2f}, λ₁={f_str[0]*100:.1f}%)")
    ax.set_yscale("log")
    ax.set_ylim(1e-4, 1.3)
    ax.set_xticks(ks)
    ax.set_xlabel("Sign-Invariant Posterior Mode Index k")
    ax.set_ylabel(r"Fraction of Energy $\lambda_k / \sum \lambda_j$ (log scale)")
    ax.set_title("A. Sign-Invariant Spectrum of Drawn Ideal-Point Worlds")
    ax.grid(True, which="both", ls=":", alpha=0.35)
    ax.legend(loc="upper right", fontsize=7.6)

    # Panel B: 2D Posterior World Projection (each dot = one complete 1D Congress world x^(s))
    ax = axes[1]
    sc = ax.scatter(u1_s, u2_s, c=corr_d2, cmap="plasma", s=16, alpha=0.68, edgecolors="none",
                    label=f"STRIDE Q* draws (S={len(u1_s)})", zorder=4)
    cb = fig.colorbar(sc, ax=ax, pad=0.02, fraction=0.046)
    cb.set_label(r"$|\mathrm{corr}(x^{(s)}, \mathrm{DW\text{-}NOM\ Dim2})|$", fontsize=7.8)
    ax.scatter(u1_b, u2_b, color="#111111", marker="x", s=14, alpha=0.45,
               label=f"IDEAL-1D draws (S={len(u1_b)})", zorder=5)
    ax.set_xlabel(r"Projection onto STRIDE Mode 1 ($v_1$, primary partisan axis)")
    ax.set_ylabel(r"Projection onto STRIDE Mode 2 ($v_2$, secondary coalition axis)")
    ax.set_title("B. Mixture of 1D Worlds (Each Dot = One Drawn x^(s))")
    ax.grid(True, ls=":", alpha=0.35)
    ax.legend(loc="upper right", fontsize=7.5)

    # Panel C: What are STRIDE's Top 6 Eigenvectors? Correlation with DW-NOMINATE Dim 1 & Dim 2
    ax = axes[2]
    n_modes = 6
    m_idx = np.arange(1, n_modes + 1)
    c_d1 = [abs(float(np.corrcoef(evecs_str[:, k], d1)[0, 1])) for k in range(n_modes)]
    c_d2 = [abs(float(np.corrcoef(evecs_str[:, k], d2)[0, 1])) for k in range(n_modes)]
    w = 0.35
    ax.bar(m_idx - w/2, c_d1, width=w, color="#005AB5", alpha=0.88, edgecolor="#222222", lw=0.7, label="|corr(v_k, DW-NOM Dim 1)|")
    ax.bar(m_idx + w/2, c_d2, width=w, color="#D55E00", alpha=0.88, edgecolor="#222222", lw=0.7, label="|corr(v_k, DW-NOM Dim 2)|")
    for k in range(n_modes):
        ax.text(m_idx[k] - w/2, c_d1[k] + 0.02, f"{c_d1[k]:.2f}", ha="center", va="bottom", fontsize=7.2)
        ax.text(m_idx[k] + w/2, c_d2[k] + 0.02, f"{c_d2[k]:.2f}", ha="center", va="bottom", fontsize=7.2)
    ax.set_xticks(m_idx)
    ax.set_xticklabels([f"Mode {k}\n({f_str[k-1]*100:.1f}%)" for k in m_idx], fontsize=7.8)
    ax.set_ylim(0.0, 1.12)
    ax.set_ylabel("Absolute Correlation with Voteview 2D Axes")
    ax.set_title("C. Substantive Meaning of STRIDE's Top Posterior Modes")
    ax.grid(axis="y", ls=":", alpha=0.35)
    ax.legend(loc="upper right", fontsize=7.6)

    fig.suptitle(
        f"{ch_title} (Seed 0): Why 1D STRIDE Beats 2D Bayes — A Multi-Axis Mixture of 1D Coalition Worlds",
        fontsize=12.0, fontweight="bold", y=0.955,
    )
    out_png = OUT_FIG_DIR / f"06_{chamber}_mixture_of_1d_worlds_pca.png"
    fig.savefig(out_png, dpi=220)
    fig.savefig(out_png.with_suffix(".pdf"))
    plt.close(fig)
    return out_png


# ---------------------------------------------------------------------------
# Main runner
# ---------------------------------------------------------------------------

def run_chamber(chamber: str, skip_sampling: bool = False) -> Dict[str, Any]:
    OUT_FIG_DIR.mkdir(parents=True, exist_ok=True)
    sdir = RESULTS_MS_ROOT / f"{chamber}_bpv1p0/seed0"
    ds = load_rollcall_dataset(chamber=chamber, seed=0)
    mem = load_member_metadata(ds, chamber)

    ideal1d = run_or_load_pscl_ideal(ds, sdir / "pscl_ideal_1d", d=1, bpv=1.0, seed=0)
    ideal2d = run_or_load_pscl_ideal(ds, sdir / "pscl_ideal_2d", d=2, bpv=1.0, seed=0)
    stride16 = np.load(sdir / "stride_N16_T20k.npz")
    ppb16 = np.load(sdir / "pp_block_N16_T20k.npz")

    # IDEAL-1D training likelihood p_Bayes(y_ij) for Fig 03 Panel C
    x_id1_raw = ideal1d["x_draws"][:, :, 0]        # (S_b, I)
    b_id1_raw = ideal1d["beta_disc"][:, :, 0]      # (S_b, J)
    a_id1_raw = ideal1d["alpha_diff"]              # (S_b, J)
    S_b = x_id1_raw.shape[0]
    p_tr_sum = np.zeros(ds.n_train, dtype=np.float64)
    for i0 in range(0, S_b, 64):
        i1 = min(S_b, i0 + 64)
        m_tr = x_id1_raw[i0:i1][:, ds.train_i] * b_id1_raw[i0:i1][:, ds.train_j] - a_id1_raw[i0:i1][:, ds.train_j]
        p_tr_sum += np.sum(ndtr(ds.train_s[None, :] * m_tr), axis=0)
    p_train_id1 = p_tr_sum / float(S_b)

    # Sample or load frozen Q_{z_bar} draws for Figs 05 & 06
    cache_p = sdir / "fit_viz_draws/stride_N16_qz_draws.npz"
    qz = sample_or_load_qz_draws(
        ds, chamber, stride16["log_z_bar_obs"], cache_p,
        n_chains=32, n_warmup=120, n_keep_per_chain=25,
        thin=(4 if chamber == "senate" else 3), n_grid=256, seed=0,
    )

    d1 = mem["nominate_dim1"].to_numpy()
    x_id1, b_id1 = align_draws_to_dim1(x_id1_raw, b_id1_raw, d1)
    x_str, b_str = align_draws_to_dim1(qz["x_draws"].astype(np.float64), qz["b_draws"].astype(np.float64), d1)

    p1 = plot_01_ideology_attribution(
        ds, mem, ideal1d["pi_hat_test"], ideal1d["log_p_true_test"],
        stride16["bank_pi_hat_test"], stride16["bank_log_p_true_test"], chamber,
    )
    p2 = plot_02_vote_matrix_and_dual_weights(
        ds, mem, stride16["z_bar_obs"], ideal1d["log_p_true_test"], stride16["bank_log_p_true_test"], chamber,
    )
    p3 = plot_03_logodds_deformation(
        ds, ideal1d["pi_hat_test"], ideal1d["log_p_true_test"], ideal2d["log_p_true_test"],
        stride16["bank_pi_hat_test"], stride16["bank_log_p_true_test"], ppb16["bank_log_p_true_test"],
        stride16["z_bar_obs"], p_train_id1, chamber,
    )
    p4 = plot_04_legislator_coverage_repair(
        ds, mem, ideal1d["pi_hat_test"], stride16["bank_pi_hat_test"], chamber,
    )
    p5 = plot_05_latent_ideal_points_and_dim2(ds, mem, x_id1, x_str, chamber)
    p6 = plot_06_mixture_of_1d_worlds_pca(ds, mem, x_id1, b_id1, x_str, b_str, chamber)

    # Print compact quantitative summary of latent fit findings
    sd_id1 = np.std(x_id1, axis=0)
    sd_str = np.std(x_str, axis=0)
    M_id1 = (x_id1.T @ x_id1) / len(x_id1)
    M_str = (x_str.T @ x_str) / len(x_str)
    ev1 = np.linalg.eigvalsh(M_id1)[::-1]; f1 = np.maximum(ev1, 0) / np.sum(np.maximum(ev1, 0))
    ev2, evec2 = np.linalg.eigh(M_str); ev2 = ev2[::-1]; evec2 = evec2[:, ::-1]; f2 = np.maximum(ev2, 0) / np.sum(np.maximum(ev2, 0))
    d2 = mem["nominate_dim2"].to_numpy()
    rho2, p2_val = spearmanr(np.abs(d2), sd_str)
    summary = {
        "chamber": chamber,
        "qz_nll": float(qz["qz_nll"]),
        "qz_gap_est": float(qz["gap_est"]),
        "median_sd_ratio": float(np.median(sd_str / np.maximum(sd_id1, 1e-6))),
        "rho_sd_vs_abs_dim2": float(rho2),
        "p_sd_vs_abs_dim2": float(p2_val),
        "erank_ideal1d": float(1.0 / np.sum(f1 ** 2)),
        "erank_stride_qz": float(1.0 / np.sum(f2 ** 2)),
        "top3_energy_ideal1d": [float(x) for x in f1[:3]],
        "top3_energy_stride_qz": [float(x) for x in f2[:3]],
        "mode1_corr_dim1": float(abs(np.corrcoef(evec2[:, 0], d1)[0, 1])),
        "mode2_corr_dim2": float(abs(np.corrcoef(evec2[:, 1], d2)[0, 1])),
        "figures": [str(p) for p in (p1, p2, p3, p4, p5, p6)],
    }
    print(f"\n[{chamber.upper()} MODEL-FIT SUMMARY] {json.dumps(summary, indent=2)}", flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--chambers", nargs="+", default=["senate", "house"], choices=["senate", "house"])
    args = parser.parse_args()
    all_s = {}
    for ch in args.chambers:
        all_s[ch] = run_chamber(ch)
    (OUT_FIG_DIR / "model_fit_viz_summary.json").write_text(json.dumps(all_s, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
