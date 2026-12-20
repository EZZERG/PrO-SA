"""Post-hoc CPU trace evaluator for distortion-free online held-out NLL traces on Roll-Call."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Sequence

import numpy as np
from scipy.special import logsumexp

from pro_efp.rollcall.eval import exact_pit_cov, exact_pit_ece


def build_rollcall_online_trace(
    log_p_true_blocks: Sequence[np.ndarray],
    wall_blocks: Sequence[float],
    *,
    chunk_size: int = 100,
    window_mode: str = "last_third",
    log_p_true_init: np.ndarray | None = None,
    pi_blocks: Sequence[np.ndarray] | None = None,
    pi_init: np.ndarray | None = None,
    y_test: np.ndarray | None = None,
) -> List[Dict[str, Any]]:
    """Compute exact log-space running-window held-out NLL (and optional coverage/ECE) from per-chunk arrays.

    `log_p_true_blocks[b]` (shape `(n_test,)`) stores `log( (1/chunk_size) sum_{t in chunk b} p_t(y_test) )`,
    `pi_blocks[b]` (optional, shape `(n_test,)`) stores `(1/chunk_size) sum_{t in chunk b} pi_t(y=1)`,
    and `wall_blocks[b]` is cumulative pure GPU wall-clock time (compile excluded) after chunk `b+1`.
    """
    n_b = len(log_p_true_blocks)
    if n_b == 0:
        return []

    ckpts = [0] + [b for b in [1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 18, 20, 25, 30, 35, 40] if b <= n_b]
    step_late = 5 if n_b <= 250 else 10
    for b in range(45, n_b + 1, step_late):
        if b not in ckpts:
            ckpts.append(b)
    if n_b not in ckpts:
        ckpts.append(n_b)
    ckpts = sorted(set(ckpts))

    arr = np.stack([np.asarray(x, dtype=np.float64) for x in log_p_true_blocks], axis=0)
    has_pi = (pi_blocks is not None) and (y_test is not None) and (len(pi_blocks) == n_b)
    pi_arr = np.stack([np.asarray(x, dtype=np.float64) for x in pi_blocks], axis=0) if has_pi else None
    y_arr = np.asarray(y_test, dtype=np.int32) if has_pi else None
    rows: List[Dict[str, Any]] = []

    for B in ckpts:
        if B == 0:
            if log_p_true_init is None:
                continue
            nll0 = float(-np.mean(np.asarray(log_p_true_init, dtype=np.float64)))
            row0: Dict[str, Any] = {
                "step": 0,
                "wall_s": 0.0,
                "tail_nll": nll0,
                "inst_nll": nll0,
            }
            if has_pi and pi_init is not None and y_arr is not None:
                p0 = np.asarray(pi_init, dtype=np.float64)
                row0["tail_pit_cov80"] = exact_pit_cov(y_arr, p0, 0.20)
                row0["tail_pit_cov90"] = exact_pit_cov(y_arr, p0, 0.10)
                row0["tail_rpit_ece"] = exact_pit_ece(y_arr, p0)
                row0["tail_brier"] = float(np.mean((p0 - y_arr.astype(np.float64)) ** 2))
            rows.append(row0)
            continue

        if window_mode == "second_half":
            b_start = B // 2
        else:
            b_start = (2 * B) // 3
        cnt = B - b_start
        lp_win = logsumexp(arr[b_start:B], axis=0) - math.log(float(cnt))
        tail_nll = float(-np.mean(lp_win))
        inst_nll = float(-np.mean(arr[B - 1]))
        row: Dict[str, Any] = {
            "step": int(B * chunk_size),
            "wall_s": float(wall_blocks[B - 1]),
            "tail_nll": tail_nll,
            "inst_nll": inst_nll,
        }
        if has_pi and pi_arr is not None and y_arr is not None:
            pi_win = np.mean(pi_arr[b_start:B], axis=0)
            row["tail_pit_cov80"] = exact_pit_cov(y_arr, pi_win, 0.20)
            row["tail_pit_cov90"] = exact_pit_cov(y_arr, pi_win, 0.10)
            row["tail_rpit_ece"] = exact_pit_ece(y_arr, pi_win)
            row["tail_brier"] = float(np.mean((pi_win - y_arr.astype(np.float64)) ** 2))
        rows.append(row)

    return rows
