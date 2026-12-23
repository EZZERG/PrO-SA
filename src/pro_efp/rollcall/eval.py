"""Held-out evaluation metrics (NLL, Brier, ECE), paired bootstrap, results table, and reliability plot."""

from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.special import logsumexp
from scipy.stats import norm


def exact_pit_cov(y: np.ndarray, pi: np.ndarray, alpha: float) -> float:
    """Exact (Rao-Blackwellized non-randomized) PIT central (1 - alpha) coverage for binary y in {0, 1}."""
    lo, hi = 0.5 * alpha, 1.0 - 0.5 * alpha
    f_lo = np.where(y == 1, 1.0 - pi, 0.0)
    f_hi = np.where(y == 1, 1.0, 1.0 - pi)
    p_true = np.maximum(f_hi - f_lo, 1e-300)
    ov = np.maximum(0.0, np.minimum(f_hi, hi) - np.maximum(f_lo, lo))
    return float(np.mean(ov / p_true))


def exact_pit_ece(y: np.ndarray, pi: np.ndarray) -> float:
    """Exact (non-randomized) PIT ECE over 19 uniform quantiles 0.05..0.95."""
    grid = np.arange(1, 20, dtype=np.float64) * 0.05
    f_lo = np.where(y == 1, 1.0 - pi, 0.0)[:, None]
    f_hi = np.where(y == 1, 1.0, 1.0 - pi)[:, None]
    p_true = np.maximum(f_hi - f_lo, 1e-300)
    cdf = np.clip((grid[None, :] - f_lo) / p_true, 0.0, 1.0)
    return float(np.mean(np.abs(np.mean(cdf, axis=0) - grid)))


def exact_poisson_binomial_group_cov(
    y_te: np.ndarray,
    pi_te: np.ndarray,
    grp_idx: np.ndarray,
    n_grp: int,
    alphas: Sequence[float] = (0.20, 0.10),
) -> Dict[float, float]:
    """Exact Poisson-Binomial central (1 - alpha) interval coverage of held-out Yea totals per group."""
    hits: Dict[float, List[float]] = {a: [] for a in alphas}
    for g in range(n_grp):
        m = grp_idx == g
        if not np.any(m):
            continue
        ps = pi_te[m]
        k_obs = int(np.sum(y_te[m]))
        pmf = np.array([1.0], dtype=np.float64)
        for p in ps:
            p_c = float(np.clip(p, 0.0, 1.0))
            pmf = np.pad(pmf, (0, 1)) * (1.0 - p_c) + np.pad(pmf, (1, 0)) * p_c
        cdf = np.cumsum(pmf)
        for a in alphas:
            k_lo = int(np.searchsorted(cdf, 0.5 * a))
            k_hi = int(np.searchsorted(cdf, 1.0 - 0.5 * a))
            hits[a].append(1.0 if (k_lo <= k_obs <= k_hi) else 0.0)
    return {a: float(np.mean(hits[a])) if hits[a] else float("nan") for a in alphas}


def contested_consensus_masks(ds: Any) -> Tuple[np.ndarray, np.ndarray]:
    """Top-quartile (contested) and bottom-quartile (consensus) bills by training vote variance p(1-p)."""
    tr_p = np.zeros(ds.J, dtype=np.float64)
    for j in range(ds.J):
        m = ds.train_j == j
        tr_p[j] = float(np.mean(ds.train_y[m])) if np.any(m) else 0.5
    tr_var = tr_p * (1.0 - tr_p)
    q75 = float(np.quantile(tr_var, 0.75))
    q25 = float(np.quantile(tr_var, 0.25))
    return (tr_var >= q75)[ds.test_j], (tr_var <= q25)[ds.test_j]


def compute_full_stage1_metrics(
    ds: Any,
    pi_hat: np.ndarray,
    log_pi_yea: np.ndarray,
    log_pi_nay: np.ndarray,
    log_p_true: np.ndarray,
    ref_nll_vec: np.ndarray,
    is_contested: np.ndarray,
    is_consensus: np.ndarray,
    boot_seed: int = 0,
) -> Dict[str, Any]:
    """Compute complete NLL, calibration, PIT coverage, and Poisson-Binomial group coverage metrics."""
    base = compute_test_metrics(ds.test_y, pi_hat, log_pi_yea, log_pi_nay, log_p_true, n_bins=20)
    nll_vec = base.pop("nll_vec")
    boot = paired_bootstrap_nll_diff(nll_vec, ref_nll_vec, n_resamples=1_000, seed=boot_seed)

    y = ds.test_y
    pi = np.asarray(pi_hat, dtype=np.float64)
    n_gt_5 = int(np.sum(nll_vec > 5.0))
    n_gt_10 = int(np.sum(nll_vec > 10.0))

    pit_cov80_all = exact_pit_cov(y, pi, 0.20)
    pit_cov90_all = exact_pit_cov(y, pi, 0.10)
    pit_cov80_cont = exact_pit_cov(y[is_contested], pi[is_contested], 0.20)
    pit_cov80_cons = exact_pit_cov(y[is_consensus], pi[is_consensus], 0.20)
    pit_ece_all = exact_pit_ece(y, pi)
    pit_ece_cont = exact_pit_ece(y[is_contested], pi[is_contested])

    nll_cont = float(np.mean(nll_vec[is_contested]))
    nll_cons = float(np.mean(nll_vec[is_consensus]))

    pmax = np.maximum(pi, 1.0 - pi)
    mask90 = pmax >= 0.90
    if np.any(mask90):
        err_emp90 = float(np.mean(((pi >= 0.5) != (y == 1))[mask90]))
        err_exp90 = float(np.mean((1.0 - pmax)[mask90]))
        sr90 = err_emp90 / max(err_exp90, 1e-12)
        frac90 = float(np.mean(mask90))
    else:
        err_emp90, err_exp90, sr90, frac90 = float("nan"), float("nan"), float("nan"), 0.0

    leg_cov = exact_poisson_binomial_group_cov(y, pi, ds.test_i, ds.I, alphas=(0.20, 0.10))
    rc_cov = exact_poisson_binomial_group_cov(y, pi, ds.test_j, ds.J, alphas=(0.20, 0.10))

    return {
        "nll": float(base["nll"]),
        "nll_contested": nll_cont,
        "nll_consensus": nll_cons,
        "delta_nll_vs_ideal1d": float(boot["diff"]),
        "delta_nll_se": float(boot["se"]),
        "delta_nll_z": float(boot["z_score"]),
        "brier": float(base["brier"]),
        "test_acc": float(base["test_acc"]),
        "ece_20": float(base["ece"]),
        "rpit_ece": pit_ece_all,
        "rpit_ece_contested": pit_ece_cont,
        "pit_cov80": pit_cov80_all,
        "pit_cov80_contested": pit_cov80_cont,
        "pit_cov80_consensus": pit_cov80_cons,
        "pit_cov90": pit_cov90_all,
        "leg_cov80": leg_cov[0.20],
        "leg_cov90": leg_cov[0.10],
        "rc_cov80": rc_cov[0.20],
        "rc_cov90": rc_cov[0.10],
        "sr90": float(sr90),
        "err_emp90": float(err_emp90),
        "err_exp90": float(err_exp90),
        "frac_conf90": float(frac90),
        "max_nll": float(base["max_nll"]),
        "p999_nll": float(base["p999_nll"]),
        "n_gt_5_nats": n_gt_5,
        "n_gt_10_nats": n_gt_10,
        "bins": base["bins"],
    }


def compute_test_metrics(
    y_test: np.ndarray,
    pi_hat: np.ndarray,
    log_pi_yea: np.ndarray,
    log_pi_nay: np.ndarray,
    log_p_true: np.ndarray,
    n_bins: int = 20,
) -> Dict[str, Any]:
    """Compute held-out NLL, Brier, ECE (20 equal-count bins), per-vote NLL, and reliability bins."""
    y = np.asarray(y_test, dtype=np.float64)
    p = np.asarray(pi_hat, dtype=np.float64)
    lpy = np.asarray(log_pi_yea, dtype=np.float64)
    lpn = np.asarray(log_pi_nay, dtype=np.float64)
    lpt = np.asarray(log_p_true, dtype=np.float64)

    nll_vec = -lpt
    nll = float(np.mean(nll_vec))
    brier = float(np.mean((p - y) ** 2))
    acc = float(np.mean((p >= 0.5) == (y == 1.0)))

    # Tail diagnostics (check if rare votes cost tens of nats)
    max_nll = float(np.max(nll_vec))
    p999_nll = float(np.quantile(nll_vec, 0.999))
    n_gt_10_nats = int(np.sum(nll_vec > 10.0))
    n_gt_20_nats = int(np.sum(nll_vec > 20.0))
    top10_share = float(np.sum(np.sort(nll_vec)[-10:]) / np.sum(nll_vec))

    # Sort by exact log-odds (lpy - lpn) so ties near 0 or 1 preserve exact ordering
    log_odds = lpy - lpn
    order = np.argsort(log_odds, kind="mergesort")
    bins = np.array_split(order, n_bins)

    bin_stats = []
    ece = 0.0
    n_tot = float(len(y))
    for b_idx, idx in enumerate(bins):
        cnt = int(len(idx))
        y_bar = float(np.mean(y[idx]))
        pi_bar = float(np.mean(p[idx]))
        ece += (cnt / n_tot) * abs(y_bar - pi_bar)
        # Exact log-mean predicted Yea and Nay probability in bin (avoids 0/1 saturation on logit axis)
        log_cnt = math.log(float(cnt))
        log_pi_bar = float(logsumexp(lpy[idx]) - log_cnt)
        log_1m_pi_bar = float(logsumexp(lpn[idx]) - log_cnt)
        logit_pi_bar = float(log_pi_bar - log_1m_pi_bar)
        if 0.0 < y_bar < 1.0:
            logit_y_bar = float(math.log(y_bar / (1.0 - y_bar)))
            y_bar_saturated = False
        else:
            # Jeffreys fallback purely for optional plotting marker (ECE always uses exact y_bar)
            y_eff = (float(np.sum(y[idx])) + 0.5) / (float(cnt) + 1.0)
            logit_y_bar = float(math.log(y_eff / (1.0 - y_eff)))
            y_bar_saturated = True
        bin_stats.append(
            {
                "bin": b_idx + 1,
                "count": cnt,
                "y_bar": y_bar,
                "pi_bar": pi_bar,
                "logit_pi_bar": logit_pi_bar,
                "logit_y_bar": logit_y_bar,
                "y_bar_saturated": y_bar_saturated,
            }
        )

    return {
        "nll": nll,
        "brier": brier,
        "ece": float(ece),
        "test_acc": acc,
        "nll_vec": nll_vec,
        "max_nll": max_nll,
        "p999_nll": p999_nll,
        "n_gt_10_nats": n_gt_10_nats,
        "n_gt_20_nats": n_gt_20_nats,
        "top10_nll_share": top10_share,
        "bins": bin_stats,
    }


def paired_bootstrap_nll_diff(
    nll_method: np.ndarray,
    nll_ref: np.ndarray,
    n_resamples: int = 1_000,
    seed: int = 0,
) -> Dict[str, float]:
    """Paired bootstrap over test pairs (1,000 resamples) for (nll_method - nll_ref)."""
    d = np.asarray(nll_method, dtype=np.float64) - np.asarray(nll_ref, dtype=np.float64)
    n = int(d.size)
    mean_diff = float(np.mean(d))
    rng = np.random.default_rng(int(seed))
    boot_means = np.empty(int(n_resamples), dtype=np.float64)
    chunk = 100
    for b0 in range(0, int(n_resamples), chunk):
        b1 = min(b0 + chunk, int(n_resamples))
        idx = rng.integers(0, n, size=(b1 - b0, n))
        boot_means[b0:b1] = np.mean(d[idx], axis=1)
    se = float(np.std(boot_means, ddof=1))
    z_score = float(mean_diff / se) if se > 0.0 else float("nan")
    return {
        "diff": mean_diff,
        "se": se,
        "z_score": z_score,
        "ci95_lo": float(np.percentile(boot_means, 2.5)),
        "ci95_hi": float(np.percentile(boot_means, 97.5)),
    }


def write_results_table(rows: List[Dict[str, Any]], csv_path: Path, md_path: Path) -> str:
    """Save the spec results table as both CSV and Markdown."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "method",
        "N",
        "nll",
        "nll_diff_vs_ideal1d",
        "nll_diff_se",
        "nll_diff_z",
        "brier",
        "ece",
        "gap_plugin",
        "plugin_bias_direct",
        "plugin_bias_formula",
        "gap_split_prod",
        "wall_seconds",
        "fresh_eval_wall_seconds",
        "test_acc",
        "max_nll",
    ]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fieldnames})

    lines = [
        "| Method | N | NLL | Diff vs IDEAL-1D (SE) | Brier | ECE | Est. gap G(z)/λ (L.4 bias) | Wall time (s) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in rows:
        n_str = "—" if r["N"] is None else str(int(r["N"]))
        nll_str = f"{r['nll']:.5f}"
        if r["method"] == "IDEAL-1D":
            diff_str = "0.00000 (ref)"
        else:
            diff_str = f"{r['nll_diff_vs_ideal1d']:+.5f} ({r['nll_diff_se']:.5f})"
        brier_str = f"{r['brier']:.5f}"
        ece_str = f"{r['ece']:.5f}"
        if r.get("gap_plugin") is not None and math.isfinite(r["gap_plugin"]):
            gap_str = f"{r['gap_plugin']:.2e} ({r['plugin_bias_direct']:.2e})"
        else:
            gap_str = "—"
        if r.get("wall_seconds") is not None and math.isfinite(r["wall_seconds"]):
            wt_str = f"{r['wall_seconds']:.1f}"
        else:
            wt_str = "—"
        lines.append(
            f"| {r['method']} | {n_str} | {nll_str} | {diff_str} | {brier_str} | {ece_str} | {gap_str} | {wt_str} |"
        )
    md_text = "\n".join(lines) + "\n"
    md_path.write_text(md_text, encoding="utf-8")
    return md_text


def plot_reliability_curves(
    method_metrics: List[Dict[str, Any]],
    title: str,
    out_png: Path,
    out_pdf: Path,
) -> None:
    """Plot 20-equal-count-bin reliability curves on logit-logit axes."""
    out_png.parent.mkdir(parents=True, exist_ok=True)
    out_pdf.parent.mkdir(parents=True, exist_ok=True)

    style_map = {
        "IDEAL-1D": {"color": "#1f77b4", "marker": "o", "ls": "-", "lw": 2.0, "ms": 5.0, "zorder": 3},
        "IDEAL-2D": {"color": "#2ca02c", "marker": "s", "ls": "--", "lw": 1.8, "ms": 4.8, "zorder": 3},
        "DW-NOMINATE*": {"color": "#7f7f7f", "marker": "^", "ls": ":", "lw": 1.6, "ms": 4.8, "zorder": 2},
        "DW-NOMINATE": {"color": "#7f7f7f", "marker": "^", "ls": ":", "lw": 1.6, "ms": 4.8, "zorder": 2},
        "Algorithm 1": {"color": "#d62728", "marker": "D", "ls": "-", "lw": 2.3, "ms": 5.4, "zorder": 5},
        "MFLD (N=8)": {"color": "#ff7f0e", "marker": "v", "ls": "-.", "lw": 1.8, "ms": 5.0, "zorder": 4},
        "MFLD (N=64)": {"color": "#9467bd", "marker": "P", "ls": "--", "lw": 1.9, "ms": 5.4, "zorder": 4},
    }

    fig, ax = plt.subplots(figsize=(7.2, 6.2), dpi=180)
    all_x = []
    all_y = []

    for m in method_metrics:
        name = m["method"]
        bins = m["bins"]
        xs = np.array([b["logit_pi_bar"] for b in bins], dtype=np.float64)
        ys = np.array([b["logit_y_bar"] for b in bins], dtype=np.float64)
        sats = np.array([b["y_bar_saturated"] for b in bins], dtype=bool)
        all_x.append(xs)
        all_y.append(ys)

        st = style_map.get(name, {"color": "black", "marker": "o", "ls": "-", "lw": 1.6, "ms": 4.5, "zorder": 3})
        label = f"{name} (ECE={m['ece']:.4f})"
        ax.plot(
            xs,
            ys,
            color=st["color"],
            linestyle=st["ls"],
            linewidth=st["lw"],
            marker=st["marker"],
            markersize=st["ms"],
            label=label,
            zorder=st["zorder"],
            alpha=0.92,
        )
        # Mark any saturated bin (y_bar in {0, 1}) with a hollow ring
        if np.any(sats):
            ax.scatter(
                xs[sats],
                ys[sats],
                facecolors="none",
                edgecolors=st["color"],
                s=85,
                linewidths=1.4,
                zorder=st["zorder"] + 1,
            )

    lo = min(float(np.min(np.concatenate(all_x))), float(np.min(np.concatenate(all_y)))) - 0.4
    hi = max(float(np.max(np.concatenate(all_x))), float(np.max(np.concatenate(all_y)))) + 0.4
    # Keep plot readable if an extreme model has huge logit prediction (e.g., > 12)
    x_lo = max(lo, -14.0)
    x_hi = min(hi, 14.0)
    y_lo = min(float(np.min(np.concatenate(all_y))) - 0.5, -6.0)
    y_hi = max(float(np.max(np.concatenate(all_y))) + 0.5, 6.0)

    diag_lo = min(x_lo, y_lo)
    diag_hi = max(x_hi, y_hi)
    ax.plot([diag_lo, diag_hi], [diag_lo, diag_hi], color="black", linestyle="-", linewidth=1.2, alpha=0.6, label="Perfect calibration", zorder=1)

    ax.set_xlim(x_lo, x_hi)
    ax.set_ylim(y_lo, y_hi)
    ax.set_xlabel(r"Mean predicted probability $\mathrm{logit}(\bar{\pi}_b)$", fontsize=11)
    ax.set_ylabel(r"Empirical Yea frequency $\mathrm{logit}(\bar{y}_b)$", fontsize=11)
    ax.set_title(title, fontsize=12)
    ax.grid(True, linestyle=":", alpha=0.45)

    # Secondary probability reference ticks on top/right
    prob_ticks = [0.001, 0.01, 0.05, 0.2, 0.5, 0.8, 0.95, 0.99, 0.999]
    logit_ticks = [math.log(p / (1.0 - p)) for p in prob_ticks]
    prob_labels = ["0.1%", "1%", "5%", "20%", "50%", "80%", "95%", "99%", "99.9%"]

    ax_top = ax.twiny()
    ax_top.set_xlim(ax.get_xlim())
    vis_x = [(lt, pl) for lt, pl in zip(logit_ticks, prob_labels) if x_lo <= lt <= x_hi]
    if vis_x:
        ax_top.set_xticks([v[0] for v in vis_x])
        ax_top.set_xticklabels([v[1] for v in vis_x], fontsize=8.5)
        ax_top.set_xlabel("Mean predicted Yea probability", fontsize=9.5, labelpad=6)

    ax_right = ax.twinx()
    ax_right.set_ylim(ax.get_ylim())
    vis_y = [(lt, pl) for lt, pl in zip(logit_ticks, prob_labels) if y_lo <= lt <= y_hi]
    if vis_y:
        ax_right.set_yticks([v[0] for v in vis_y])
        ax_right.set_yticklabels([v[1] for v in vis_y], fontsize=8.5)
        ax_right.set_ylabel("Empirical Yea frequency", fontsize=9.5, labelpad=6)

    ax.legend(loc="upper left", fontsize=8.8, frameon=True, framealpha=0.92)
    fig.tight_layout()
    fig.savefig(out_png, dpi=200)
    fig.savefig(out_pdf)
    plt.close(fig)


def compute_rank_split_rhat_and_bulk_ess(chains_2d: np.ndarray) -> Tuple[float, float]:
    """Compute Vehtari et al. (2021) rank-normalized split-Rhat and Geyer multi-lag bulk ESS."""
    arr = np.asarray(chains_2d, dtype=np.float64)
    k_ch, m_dr = arr.shape
    half = m_dr // 2
    if half < 4:
        return float("nan"), float("nan")
    split = np.concatenate([arr[:, :half], arr[:, 2 * half - half : 2 * half]], axis=0)
    m_split, n_len = split.shape
    total_n = m_split * n_len

    flat = split.reshape(-1)
    ranks = np.argsort(np.argsort(flat)).astype(np.float64) + 1.0
    z_scores = norm.ppf((ranks - 0.375) / (float(total_n) + 0.25)).reshape(m_split, n_len)

    ch_means = np.mean(z_scores, axis=1)
    ch_vars = np.var(z_scores, axis=1, ddof=1)
    w_var = float(np.mean(ch_vars))
    b_var = float(n_len * np.var(ch_means, ddof=1))
    if w_var <= 1e-30:
        return 1.0, float(total_n)
    var_hat = ((n_len - 1.0) / float(n_len)) * w_var + (1.0 / float(n_len)) * b_var
    rhat = math.sqrt(max(var_hat / w_var, 0.0))

    centered = z_scores - ch_means[:, None]
    n_fft = 1 << (2 * n_len - 1).bit_length()
    fft_c = np.fft.rfft(centered, n=n_fft, axis=1)
    acov = np.fft.irfft(fft_c * np.conj(fft_c), n=n_fft, axis=1)[:, :n_len] / float(n_len)
    mean_acov = np.mean(acov, axis=0)
    rho_hat = 1.0 - (w_var - mean_acov) / max(var_hat, 1e-30)

    max_pairs = (n_len - 1) // 2
    tau_sum = -1.0
    prev_p = float("inf")
    for p_idx in range(max_pairs):
        pair_val = float(rho_hat[2 * p_idx] + rho_hat[2 * p_idx + 1])
        if pair_val <= 0.0:
            break
        pair_val = min(pair_val, prev_p)
        tau_sum += 2.0 * pair_val
        prev_p = pair_val

    tau_act = max(tau_sum, 1.0 / float(total_n))
    ess = float(total_n) / tau_act
    return float(rhat), float(min(ess, float(total_n)))
