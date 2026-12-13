"""Post-hoc CPU trace evaluator for distortion-free online held-out NLL traces on Roll-Call."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Sequence

import numpy as np
from scipy.special import logsumexp


def build_rollcall_online_trace(
    log_p_true_blocks: Sequence[np.ndarray],
    wall_blocks: Sequence[float],
    *,
    chunk_size: int = 100,
    window_mode: str = "last_third",
    log_p_true_init: np.ndarray | None = None,
) -> List[Dict[str, Any]]:
    """Compute exact log-space running-window held-out NLL from per-chunk log mean p_true arrays.

    `log_p_true_blocks[b]` (shape `(n_test,)`) stores `log( (1/chunk_size) sum_{t in chunk b} p_t(y_test) )`,
    and `wall_blocks[b]` is cumulative pure GPU wall-clock time (compile excluded) after chunk `b+1`.
    """
    n_b = len(log_p_true_blocks)
    if n_b == 0:
        return []

    # Dense early transient checkpoints + regular checkpoints through end of run
    ckpts = [0] + [b for b in [1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 18, 20, 25, 30, 35, 40] if b <= n_b]
    step_late = 5 if n_b <= 250 else 10
    for b in range(45, n_b + 1, step_late):
        if b not in ckpts:
            ckpts.append(b)
    if n_b not in ckpts:
        ckpts.append(n_b)
    ckpts = sorted(set(ckpts))

    # Stack (n_b, n_test)
    arr = np.stack([np.asarray(x, dtype=np.float64) for x in log_p_true_blocks], axis=0)
    rows: List[Dict[str, Any]] = []

    for B in ckpts:
        if B == 0:
            if log_p_true_init is None:
                continue
            nll0 = float(-np.mean(np.asarray(log_p_true_init, dtype=np.float64)))
            rows.append({
                "step": 0,
                "wall_s": 0.0,
                "tail_nll": nll0,
                "inst_nll": nll0,
            })
            continue

        if window_mode == "second_half":
            b_start = B // 2
        else:
            b_start = (2 * B) // 3
        cnt = B - b_start
        # Exact log-space average over blocks [b_start .. B-1]
        lp_win = logsumexp(arr[b_start:B], axis=0) - math.log(float(cnt))
        tail_nll = float(-np.mean(lp_win))
        inst_nll = float(-np.mean(arr[B - 1]))
        rows.append({
            "step": int(B * chunk_size),
            "wall_s": float(wall_blocks[B - 1]),
            "tail_nll": tail_nll,
            "inst_nll": inst_nll,
        })

    return rows
