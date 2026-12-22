"""Held-out evaluation, calibration, tail-safety, paired bootstrap, and collaborative-filtering anatomy (§4.2).

Saves and evaluates full 5-class probability arrays P_hat in R^{n_test x 5}:
  1. Proper Scoring Rules: Ordinal NLL (primary), Ranked Probability Score (RPS / Discrete CRPS),
     Multiclass Brier Score.
  2. Randomized PIT Calibration: ECE_rPIT (with simulated Uniform(0,1) noise floor) & Central
     50% and 80% PIT Interval Coverage, overall AND stratified across polarizing (top quartile of
     empirical rating variance) vs. consensus (bottom quartile) movies.
  3. Confident-Tail Surprise Ratio & Logit Reliability: top 20% and 30% confident bins by both
     p_max = max_c P_{k,c} and P_k(y >= 4), plus 20-bin logit-axis reliability curves.
  4. Exact Paired-Bootstrap SEs (1,000 resamples) across ALL method pairs.
  5. Collaborative-Filtering Anatomy: fraction of users & named movies improved over Bayes-10
     and Bayes-20, plus polarizing vs. consensus case studies.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from pro_efp.movielens.data import MovieLensDataset


def evaluate_predictions(
    P_hat: np.ndarray,           # (n_eval, 5) float64
    y_true: np.ndarray,          # (n_eval,) int32 in {1..5}
    movie_idx: np.ndarray,       # (n_eval,) int32 in 0..J-1
    polarizing_mask: np.ndarray, # (J,) bool
    consensus_mask: np.ndarray,  # (J,) bool
    eval_seed: int = 20261128,
) -> Dict[str, Any]:
    """Compute complete §4.2 proper scoring rules, rPIT calibration, and confident-tail diagnostics."""
    P = np.asarray(P_hat, dtype=np.float64)
    P = np.maximum(P, 1e-300)
    P = P / np.sum(P, axis=1, keepdims=True)
    y = np.asarray(y_true, dtype=np.int32)
    y0 = y - 1
    n = int(len(y))
    ar = np.arange(n)

    # 1. Proper Scoring Rules
    p_true = P[ar, y0]
    nll_vec = -np.log(np.maximum(p_true, 1e-300))
    nll = float(np.mean(nll_vec))

    # Cumulative distribution F_hat(c) = sum_{m=1}^c P_{k,m} for c = 1..4
    F_hat = np.cumsum(P, axis=1)  # (n, 5), F_hat[:, 4] == 1
    Y_cdf = (y[:, None] <= np.arange(1, 5, dtype=np.int32)[None, :]).astype(np.float64)  # (n, 4)
    rps_vec = np.sum((F_hat[:, :4] - Y_cdf) ** 2, axis=1)
    rps = float(np.mean(rps_vec))

    # Multiclass Brier Score: mean_k sum_{c=1}^5 (P_{k,c} - 1{y_k = c})^2
    Y_oh = np.zeros((n, 5), dtype=np.float64)
    Y_oh[ar, y0] = 1.0
    brier_vec = np.sum((P - Y_oh) ** 2, axis=1)
    brier = float(np.mean(brier_vec))

    # Accuracy & expected rating RMSE (secondary diagnostics)
    pred_class = np.argmax(P, axis=1) + 1
    acc = float(np.mean(pred_class == y))
    exp_rating = P @ np.arange(1.0, 6.0, dtype=np.float64)
    rmse = float(np.sqrt(np.mean((exp_rating - y.astype(np.float64)) ** 2)))

    # Extreme NLL tail stats
    max_nll = float(np.max(nll_vec))
    p999_nll = float(np.quantile(nll_vec, 0.999))
    n_gt_5_nats = int(np.sum(nll_vec > 5.0))
    n_gt_8_nats = int(np.sum(nll_vec > 8.0))
    n_gt_10_nats = int(np.sum(nll_vec > 10.0))

    # 2. Randomized PIT Calibration (fixed evaluation seed!)
    rng = np.random.default_rng(int(eval_seed))
    V = rng.uniform(0.0, 1.0, size=n)
    F_prev = np.where(y0 > 0, F_hat[ar, np.maximum(y0 - 1, 0)], 0.0)
    u_pit = np.clip(F_prev + V * p_true, 0.0, 1.0)

    def _pit_stats(u_sub: np.ndarray, seed_nf: int) -> Dict[str, float]:
        m = int(len(u_sub))
        if m == 0:
            return {"count": 0, "ece_rpit": float("nan"), "cov50": float("nan"), "cov80": float("nan"), "cov90": float("nan"), "noise_floor": float("nan")}
        grid = np.arange(1, 20, dtype=np.float64) * 0.05  # 0.05, 0.10, ..., 0.95
        emp_cdf = np.mean(u_sub[:, None] <= grid[None, :], axis=0)
        ece = float(np.mean(np.abs(emp_cdf - grid)))
        cov50 = float(np.mean((u_sub >= 0.25) & (u_sub <= 0.75)))
        cov80 = float(np.mean((u_sub >= 0.10) & (u_sub <= 0.90)))
        cov90 = float(np.mean((u_sub >= 0.05) & (u_sub <= 0.95)))
        # Simulated Uniform(0,1) noise floor (100 Monte Carlo draws of size m)
        rng_nf = np.random.default_rng(seed_nf)
        nf_vals = []
        for _ in range(100):
            u_unif = rng_nf.uniform(0.0, 1.0, size=m)
            ec = np.mean(u_unif[:, None] <= grid[None, :], axis=0)
            nf_vals.append(float(np.mean(np.abs(ec - grid))))
        return {
            "count": m,
            "ece_rpit": ece,
            "cov50": cov50,
            "cov80": cov80,
            "cov90": cov90,
            "noise_floor": float(np.mean(nf_vals)),
        }

    is_pol = polarizing_mask[movie_idx]
    is_con = consensus_mask[movie_idx]

    pit_all = _pit_stats(u_pit, eval_seed + 1)
    pit_pol = _pit_stats(u_pit[is_pol], eval_seed + 2)
    pit_con = _pit_stats(u_pit[is_con], eval_seed + 3)

    # Polarizing vs consensus NLL & RPS
    nll_pol = float(np.mean(nll_vec[is_pol])) if np.any(is_pol) else float("nan")
    nll_con = float(np.mean(nll_vec[is_con])) if np.any(is_con) else float("nan")
    rps_pol = float(np.mean(rps_vec[is_pol])) if np.any(is_pol) else float("nan")
    rps_con = float(np.mean(rps_vec[is_con])) if np.any(is_con) else float("nan")

    # 3. Confident-Tail Surprise Ratio & 20-Bin Logit Reliability (§4.2)
    # 3a. By p_max = max_c P_{k,c} (error = {argmax P_k != y_k}, expected error prob = 1 - p_max)
    p_max = np.max(P, axis=1)
    err_pmax = (pred_class != y).astype(np.float64)
    exp_err_pmax = 1.0 - p_max

    def _confident_tail_stats(conf_score: np.ndarray, exp_err: np.ndarray, obs_err: np.ndarray) -> Dict[str, Any]:
        order_desc = np.argsort(-conf_score, kind="mergesort")
        res = {}
        for pct in (20, 30):
            k_top = max(1, int(round((pct / 100.0) * len(conf_score))))
            idx = order_desc[:k_top]
            exp_cnt = float(np.sum(exp_err[idx]))
            obs_cnt = float(np.sum(obs_err[idx]))
            res[f"top{pct}"] = {
                "count": k_top,
                "mean_conf": float(np.mean(conf_score[idx])),
                "expected_errors": exp_cnt,
                "observed_errors": obs_cnt,
                "surprise_ratio": float(obs_cnt / max(exp_cnt, 1e-12)),
                "expected_err_rate": exp_cnt / k_top,
                "observed_err_rate": obs_cnt / k_top,
            }
        return res

    tail_pmax = _confident_tail_stats(p_max, exp_err_pmax, err_pmax)

    # 3b. By P_k(y >= 4) = P_{k,4} + P_{k,5} (binary high-rating event y >= 4!)
    p_ge4 = np.clip(P[:, 3] + P[:, 4], 1e-15, 1.0 - 1e-15)
    y_ge4 = (y >= 4).astype(np.float64)
    # Most confident predictions that y >= 4: error is y < 4, expected error is 1 - p_ge4
    tail_ge4 = _confident_tail_stats(p_ge4, 1.0 - p_ge4, 1.0 - y_ge4)

    # 20-bin logit-axis reliability curve for P(y >= 4) AND for p_max
    def _logit_reliability_bins(prob: np.ndarray, event: np.ndarray, n_bins: int = 20) -> Tuple[float, List[Dict[str, Any]]]:
        p_c = np.clip(prob, 1e-15, 1.0 - 1e-15)
        logits = np.log(p_c) - np.log1p(-p_c)
        order = np.argsort(logits, kind="mergesort")
        bins = np.array_split(order, n_bins)
        out_bins = []
        ece_bin = 0.0
        for b_i, idx in enumerate(bins):
            cnt = int(len(idx))
            p_bar = float(np.mean(p_c[idx]))
            y_bar = float(np.mean(event[idx]))
            ece_bin += (cnt / float(len(prob))) * abs(y_bar - p_bar)
            lp = math.log(max(p_bar, 1e-15) / max(1.0 - p_bar, 1e-15))
            if 0.0 < y_bar < 1.0:
                ly = math.log(y_bar / (1.0 - y_bar))
                sat = False
            else:
                y_eff = (float(np.sum(event[idx])) + 0.5) / (float(cnt) + 1.0)
                ly = math.log(y_eff / (1.0 - y_eff))
                sat = True
            out_bins.append({
                "bin": b_i + 1,
                "count": cnt,
                "p_bar": p_bar,
                "y_bar": y_bar,
                "logit_p_bar": lp,
                "logit_y_bar": ly,
                "saturated": sat,
            })
        return float(ece_bin), out_bins

    ece_ge4, bins_ge4 = _logit_reliability_bins(p_ge4, y_ge4, n_bins=20)
    ece_pmax, bins_pmax = _logit_reliability_bins(p_max, 1.0 - err_pmax, n_bins=20)

    return {
        "n_eval": n,
        "nll": nll,
        "rps": rps,
        "brier": brier,
        "acc": acc,
        "rmse": rmse,
        "max_nll": max_nll,
        "p999_nll": p999_nll,
        "n_gt_5_nats": n_gt_5_nats,
        "n_gt_8_nats": n_gt_8_nats,
        "n_gt_10_nats": n_gt_10_nats,
        "nll_polarizing": nll_pol,
        "nll_consensus": nll_con,
        "rps_polarizing": rps_pol,
        "rps_consensus": rps_con,
        "pit_all": pit_all,
        "pit_polarizing": pit_pol,
        "pit_consensus": pit_con,
        "tail_pmax": tail_pmax,
        "tail_ge4": tail_ge4,
        "ece_ge4": ece_ge4,
        "bins_ge4": bins_ge4,
        "ece_pmax": ece_pmax,
        "bins_pmax": bins_pmax,
        "nll_vec": nll_vec,
        "rps_vec": rps_vec,
        "brier_vec": brier_vec,
    }


def paired_bootstrap_diff(
    score_a: np.ndarray,
    score_b: np.ndarray,
    n_resamples: int = 1_000,
    seed: int = 0,
) -> Dict[str, float]:
    """Exact paired bootstrap (1,000 resamples) for mean(score_a - score_b) (§4.2)."""
    d = np.asarray(score_a, dtype=np.float64) - np.asarray(score_b, dtype=np.float64)
    n = int(d.size)
    mean_diff = float(np.mean(d))
    rng = np.random.default_rng(int(seed))
    boot = np.empty(int(n_resamples), dtype=np.float64)
    chunk = 50
    for b0 in range(0, int(n_resamples), chunk):
        b1 = min(b0 + chunk, int(n_resamples))
        idx = rng.integers(0, n, size=(b1 - b0, n))
        boot[b0:b1] = np.mean(d[idx], axis=1)
    se = float(np.std(boot, ddof=1))
    z = float(mean_diff / se) if se > 0.0 else float("nan")
    return {
        "diff": mean_diff,
        "se": se,
        "z_score": z,
        "ci95_lo": float(np.percentile(boot, 2.5)),
        "ci95_hi": float(np.percentile(boot, 97.5)),
    }


def compute_all_pairs_bootstrap(
    nll_vecs: Dict[str, np.ndarray],
    n_resamples: int = 1_000,
    seed: int = 0,
) -> Dict[str, Dict[str, Dict[str, float]]]:
    """Compute exact paired-bootstrap NLL differences between ALL pairs of methods (§4.2)."""
    names = list(nll_vecs.keys())
    matrix: Dict[str, Dict[str, Dict[str, float]]] = {a: {} for a in names}
    # Share exact bootstrap indices across all pairs for paired coherence
    n = int(next(iter(nll_vecs.values())).size)
    rng = np.random.default_rng(int(seed))
    # Precompute bootstrap weights (Multinomial / integer counts) in chunks to save RAM
    vecs = np.stack([nll_vecs[k] for k in names], axis=0)  # (M, n)
    M = len(names)
    boot_means = np.empty((int(n_resamples), M), dtype=np.float64)
    chunk = 25
    for b0 in range(0, int(n_resamples), chunk):
        b1 = min(b0 + chunk, int(n_resamples))
        for b in range(b0, b1):
            idx = rng.integers(0, n, size=n)
            boot_means[b] = np.mean(vecs[:, idx], axis=1)

    point_means = np.mean(vecs, axis=1)
    for i, a in enumerate(names):
        for j, b in enumerate(names):
            if i == j:
                matrix[a][b] = {"diff": 0.0, "se": 0.0, "z_score": 0.0, "ci95_lo": 0.0, "ci95_hi": 0.0}
            else:
                diff = float(point_means[i] - point_means[j])
                bd = boot_means[:, i] - boot_means[:, j]
                se = float(np.std(bd, ddof=1))
                matrix[a][b] = {
                    "diff": diff,
                    "se": se,
                    "z_score": float(diff / se) if se > 0.0 else float("nan"),
                    "ci95_lo": float(np.percentile(bd, 2.5)),
                    "ci95_hi": float(np.percentile(bd, 97.5)),
                }
    return matrix


def collaborative_filtering_anatomy(
    ds: MovieLensDataset,
    nll_pro: np.ndarray,
    nll_ref: np.ndarray,
    ref_name: str = "Bayes-10",
    min_test_ratings_movie: int = 10,
    min_test_ratings_user: int = 5,
) -> Dict[str, Any]:
    """Fraction of users & named movies with improved held-out NLL over ref, plus top winners/losers (§4.2)."""
    delta = np.asarray(nll_ref, dtype=np.float64) - np.asarray(nll_pro, dtype=np.float64)  # positive => PrO wins!

    # Per-user improvement
    u_cnt = np.bincount(ds.test_i, minlength=ds.I)
    u_gain = np.bincount(ds.test_i, weights=delta, minlength=ds.I)
    u_has = u_cnt > 0
    u_mean_gain = np.where(u_has, u_gain / np.maximum(u_cnt, 1), 0.0)
    u_improved_all = int(np.sum(u_mean_gain[u_has] > 0.0))
    u_total_all = int(np.sum(u_has))
    u_sub = u_cnt >= min_test_ratings_user
    u_improved_sub = int(np.sum(u_mean_gain[u_sub] > 0.0))
    u_total_sub = int(np.sum(u_sub))

    # Per-movie improvement
    m_cnt = np.bincount(ds.test_j, minlength=ds.J)
    m_gain = np.bincount(ds.test_j, weights=delta, minlength=ds.J)
    m_has = m_cnt > 0
    m_mean_gain = np.where(m_has, m_gain / np.maximum(m_cnt, 1), 0.0)
    m_improved_all = int(np.sum(m_mean_gain[m_has] > 0.0))
    m_total_all = int(np.sum(m_has))
    m_sub = m_cnt >= min_test_ratings_movie
    m_improved_sub = int(np.sum(m_mean_gain[m_sub] > 0.0))
    m_total_sub = int(np.sum(m_sub))

    # Top named movies with biggest mean NLL improvement (with >= 25 test ratings for statistical reliability)
    m_rel = np.flatnonzero(m_cnt >= 25)
    top_gain_idx = m_rel[np.argsort(-m_mean_gain[m_rel])[:20]]
    top_total_gain_idx = m_rel[np.argsort(-m_gain[m_rel])[:20]]
    worst_gain_idx = m_rel[np.argsort(m_mean_gain[m_rel])[:10]]

    def _movie_rec(j: int) -> Dict[str, Any]:
        return {
            "j": int(j),
            "movieId": int(ds.orig_movie_ids[j]),
            "title": ds.movie_titles[j],
            "genres": ds.movie_genres[j],
            "test_count": int(m_cnt[j]),
            "train_count": int(ds.movie_train_count[j]),
            "emp_mean": float(ds.movie_emp_mean[j]),
            "emp_var": float(ds.movie_emp_var[j]),
            "polarizing": bool(ds.polarizing_movie_mask[j]),
            "consensus": bool(ds.consensus_movie_mask[j]),
            "mean_nll_gain": float(m_mean_gain[j]),
            "total_nll_gain": float(m_gain[j]),
        }

    # Correlation of per-movie NLL gain with movie empirical variance (do polarizing movies gain more?)
    corr_var = float(np.corrcoef(m_mean_gain[m_rel], ds.movie_emp_var[m_rel])[0, 1]) if len(m_rel) > 2 else float("nan")

    # Top multi-persona users (with >= 20 test ratings)
    u_rel = np.flatnonzero(u_cnt >= 20)
    top_users_idx = u_rel[np.argsort(-u_mean_gain[u_rel])[:15]]
    top_users = [
        {
            "i": int(i),
            "userId": int(ds.orig_user_ids[i]),
            "test_count": int(u_cnt[i]),
            "train_count": int(ds.user_train_count[i]),
            "mean_nll_gain": float(u_mean_gain[i]),
            "total_nll_gain": float(u_gain[i]),
        }
        for i in top_users_idx
    ]

    return {
        "ref_name": ref_name,
        "users_improved": u_improved_all,
        "users_with_test": u_total_all,
        "users_improved_frac": float(u_improved_all / max(u_total_all, 1)),
        "users_improved_ge5": u_improved_sub,
        "users_with_ge5": u_total_sub,
        "users_improved_ge5_frac": float(u_improved_sub / max(u_total_sub, 1)),
        "movies_improved": m_improved_all,
        "movies_with_test": m_total_all,
        "movies_improved_frac": float(m_improved_all / max(m_total_all, 1)),
        "movies_improved_ge10": m_improved_sub,
        "movies_with_ge10": m_total_sub,
        "movies_improved_ge10_frac": float(m_improved_sub / max(m_total_sub, 1)),
        "corr_movie_gain_with_var": corr_var,
        "top_movies_by_mean_gain": [_movie_rec(int(j)) for j in top_gain_idx],
        "top_movies_by_total_gain": [_movie_rec(int(j)) for j in top_total_gain_idx],
        "worst_movies_by_mean_gain": [_movie_rec(int(j)) for j in worst_gain_idx],
        "top_users_by_mean_gain": top_users,
    }


def clean_ordinal_eval(ev: Dict[str, Any]) -> Dict[str, Any]:
    """Strip per-edge arrays and return a JSON-serializable summary dict (including Cov80 & Cov90)."""
    return {
        "nll": float(ev["nll"]),
        "nll_pol": float(ev["nll_polarizing"]),
        "nll_con": float(ev["nll_consensus"]),
        "rps": float(ev["rps"]),
        "rps_pol": float(ev["rps_polarizing"]),
        "rps_con": float(ev["rps_consensus"]),
        "brier": float(ev["brier"]),
        "acc": float(ev["acc"]),
        "rmse": float(ev["rmse"]),
        "ece_rpit": float(ev["pit_all"]["ece_rpit"]),
        "ece_rpit_pol": float(ev["pit_polarizing"]["ece_rpit"]),
        "ece_rpit_con": float(ev["pit_consensus"]["ece_rpit"]),
        "cov50_all": float(ev["pit_all"]["cov50"]),
        "cov80_all": float(ev["pit_all"]["cov80"]),
        "cov80_pol": float(ev["pit_polarizing"]["cov80"]),
        "cov80_con": float(ev["pit_consensus"]["cov80"]),
        "cov90_all": float(ev["pit_all"].get("cov90", float("nan"))),
        "cov90_pol": float(ev["pit_polarizing"].get("cov90", float("nan"))),
        "cov90_con": float(ev["pit_consensus"].get("cov90", float("nan"))),
        "ece_ge4": float(ev["ece_ge4"]),
        "ece_pmax": float(ev["ece_pmax"]),
        "sr_pmax_top20": float(ev["tail_pmax"]["top20"]["surprise_ratio"]),
        "sr_pmax_top30": float(ev["tail_pmax"]["top30"]["surprise_ratio"]),
        "sr_ge4_top20": float(ev["tail_ge4"]["top20"]["surprise_ratio"]),
        "sr_ge4_top30": float(ev["tail_ge4"]["top30"]["surprise_ratio"]),
        "n_gt_5_nats": int(ev["n_gt_5_nats"]),
        "n_gt_8_nats": int(ev["n_gt_8_nats"]),
        "n_gt_10_nats": int(ev["n_gt_10_nats"]),
        "max_nll": float(ev["max_nll"]),
        "p999_nll": float(ev["p999_nll"]),
    }


def quick_ordinal_metrics(
    P_hat: np.ndarray,
    y_true: np.ndarray,
    eval_seed: int = 20261128,
) -> Dict[str, float]:
    """Fast CPU ordinal NLL, RPS, Brier, ECE_rPIT, Cov80, Cov90 for online trace milestones."""
    P = np.maximum(np.asarray(P_hat, dtype=np.float64), 1e-300)
    P = P / np.sum(P, axis=1, keepdims=True)
    y = np.asarray(y_true, dtype=np.int32)
    y0 = y - 1
    n = int(len(y))
    ar = np.arange(n)
    p_true = P[ar, y0]
    nll = float(-np.mean(np.log(np.maximum(p_true, 1e-300))))

    F_hat = np.cumsum(P, axis=1)
    Y_cdf = (y[:, None] <= np.arange(1, 5, dtype=np.int32)[None, :]).astype(np.float64)
    rps = float(np.mean(np.sum((F_hat[:, :4] - Y_cdf) ** 2, axis=1)))
    Y_oh = np.zeros((n, 5), dtype=np.float64)
    Y_oh[ar, y0] = 1.0
    brier = float(np.mean(np.sum((P - Y_oh) ** 2, axis=1)))

    rng = np.random.default_rng(int(eval_seed))
    F_prev = np.where(y0 > 0, F_hat[ar, np.maximum(y0 - 1, 0)], 0.0)
    u = np.clip(F_prev + rng.uniform(0.0, 1.0, size=n) * p_true, 0.0, 1.0)
    grid = np.arange(1, 20, dtype=np.float64) * 0.05
    emp_cdf = np.mean(u[:, None] <= grid[None, :], axis=0)
    ece_rpit = float(np.mean(np.abs(emp_cdf - grid)))
    cov80 = float(np.mean((u >= 0.10) & (u <= 0.90)))
    cov90 = float(np.mean((u >= 0.05) & (u <= 0.95)))
    return {
        "nll": nll,
        "rps": rps,
        "brier": brier,
        "ece_rpit": ece_rpit,
        "cov80": cov80,
        "cov90": cov90,
    }


class OnlineOrdinalTraceTracker:
    """Exact un-thinned online trace & short-window ensemble tracker for MovieLens ordinal solvers.

    Evaluated strictly outside GPU training timers to record held-out NLL, Cov80, Cov90, and
    ECE_rPIT vs. iteration AND pure GPU wall-clock time. Stores every chunk PMF in float32
    (~2 MB/chunk, <=670 MB for 334 tail chunks at T=100k, chunk_size=100) with an O(1) running
    float64 sum so the online tail trace matches the true full-tail ensemble with zero coarsening.
    """

    def __init__(
        self,
        y_test: np.ndarray,
        T: int,
        chunk_size: int,
        *,
        short_window: int = 500,
        extra_steps: Tuple[int, ...] = (),
        eval_seed: int = 20261128,
    ):
        from collections import deque

        self.y_test = np.asarray(y_test, dtype=np.int32)
        self.T = int(T)
        self.chunk_size = int(chunk_size)
        self.eval_seed = int(eval_seed)
        self.short_cap = max(1, int(round(float(short_window) / float(max(chunk_size, 1)))))
        self.short_val_ring: deque = deque(maxlen=self.short_cap)
        self.short_test_ring: deque = deque(maxlen=self.short_cap)
        self.tail_ring: deque = deque()
        self.tail_sum: Optional[np.ndarray] = None
        self._evict_cnt: int = 0
        self.tail_cnt: int = 0
        self.last_pv: Optional[np.ndarray] = None
        self.last_pt: Optional[np.ndarray] = None
        self.rows: List[Dict[str, Any]] = []

        # Build dense-early + regular-late trace milestone set (multiples of chunk_size)
        ms = set()
        for mult in (1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 18, 20, 25, 30, 35, 40):
            s = mult * chunk_size
            if 0 < s <= T:
                ms.add(s)
        for s in range(500, min(T, 20_000) + 1, max(500, chunk_size)):
            if s % chunk_size == 0:
                ms.add(s)
        for s in range(22_000, min(T, 50_000) + 1, max(2_000, chunk_size)):
            if s % chunk_size == 0:
                ms.add(s)
        for s in range(55_000, T + 1, max(5_000, chunk_size)):
            if s % chunk_size == 0:
                ms.add(s)
        ms.add(T)
        for s in extra_steps:
            if 0 < int(s) <= T:
                ms.add(int(s))
        self.milestones = ms

    def _keep_in_tail_ring(self, step: int) -> bool:
        # Never thin or coarsen chunks: every chunk contributes equally to the tail window.
        return True

    def needs_eval(self, step: int, extra_active: bool = False) -> bool:
        """Whether this chunk needs an off-timer prediction eval (always True: zero thinning)."""
        return True

    def record_init(self, P_test_0: np.ndarray) -> None:
        m = quick_ordinal_metrics(P_test_0, self.y_test, eval_seed=self.eval_seed)
        self.rows.append({
            "step": 0,
            "wall_s": 0.0,
            "tail_nll": m["nll"],
            "tail_rps": m["rps"],
            "tail_brier": m["brier"],
            "tail_cov80": m["cov80"],
            "tail_cov90": m["cov90"],
            "tail_ece_rpit": m["ece_rpit"],
            "inst_nll": m["nll"],
            "tail_cnt": 1,
        })

    def update(
        self,
        step: int,
        wall_s: float,
        P_val: np.ndarray,
        P_test: np.ndarray,
        *,
        P_val_last: Optional[np.ndarray] = None,
        P_test_last: Optional[np.ndarray] = None,
    ) -> None:
        pv32 = np.asarray(P_val, dtype=np.float32)
        pt32 = np.asarray(P_test, dtype=np.float32)
        self.last_pv = np.asarray(P_val_last, dtype=np.float64) if P_val_last is not None else np.asarray(P_val, dtype=np.float64)
        self.last_pt = np.asarray(P_test_last, dtype=np.float64) if P_test_last is not None else np.asarray(P_test, dtype=np.float64)
        self.short_val_ring.append(pv32)
        self.short_test_ring.append(pt32)

        pt64 = pt32.astype(np.float64)
        self.tail_ring.append((int(step), pt32))
        if self.tail_sum is None:
            self.tail_sum = pt64.copy()
        else:
            self.tail_sum += pt64

        # Evict entries strictly older than (2 * step) // 3
        cutoff = (2 * int(step)) // 3
        evicted = 0
        while len(self.tail_ring) > 1 and self.tail_ring[0][0] <= cutoff:
            _, old_pt32 = self.tail_ring.popleft()
            self.tail_sum -= old_pt32.astype(np.float64)
            evicted += 1
        self._evict_cnt += evicted
        if self._evict_cnt >= 100:
            self._evict_cnt = 0
            self.tail_sum = np.zeros_like(pt64)
            for _, arr32 in self.tail_ring:
                self.tail_sum += arr32.astype(np.float64)
        self.tail_cnt = len(self.tail_ring)

        if step in self.milestones:
            P_win = np.maximum(self.tail_sum / float(self.tail_cnt), 0.0)
            m_tail = quick_ordinal_metrics(P_win, self.y_test, eval_seed=self.eval_seed)
            m_inst = quick_ordinal_metrics(self.last_pt, self.y_test, eval_seed=self.eval_seed)
            self.rows.append({
                "step": int(step),
                "wall_s": float(wall_s),
                "tail_nll": m_tail["nll"],
                "tail_rps": m_tail["rps"],
                "tail_brier": m_tail["brier"],
                "tail_cov80": m_tail["cov80"],
                "tail_cov90": m_tail["cov90"],
                "tail_ece_rpit": m_tail["ece_rpit"],
                "inst_nll": m_inst["nll"],
                "tail_cnt": int(self.tail_cnt),
            })

    def get_short_preds(self) -> Tuple[np.ndarray, np.ndarray]:
        if len(self.short_test_ring) == 0:
            assert self.last_pv is not None and self.last_pt is not None
            return self.last_pv, self.last_pt
        pv = np.zeros(self.short_val_ring[0].shape, dtype=np.float64)
        for arr in self.short_val_ring:
            pv += arr.astype(np.float64)
        pv /= float(len(self.short_val_ring))
        pt = np.zeros(self.short_test_ring[0].shape, dtype=np.float64)
        for arr in self.short_test_ring:
            pt += arr.astype(np.float64)
        pt /= float(len(self.short_test_ring))
        return pv, pt

    def get_last_preds(self) -> Tuple[np.ndarray, np.ndarray]:
        assert self.last_pv is not None and self.last_pt is not None
        return self.last_pv, self.last_pt
