"""Reference baselines: pscl::ideal (1D and 2D) and Voteview DW-NOMINATE."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import subprocess
from typing import Any, Dict, Tuple

import pro_efp.config  # noqa: F401
import jax
import jax.numpy as jnp
import numpy as np

from pro_efp.rollcall.data import RollcallDataset, write_train_matrix_csv


_R_SCRIPT = Path(__file__).resolve().parent / "run_pscl_ideal.R"


def run_or_load_pscl_ideal(
    ds: RollcallDataset,
    out_dir: Path | str,
    d: int = 1,
    bpv: float = 0.04,
    maxiter: int = 100_000,
    burnin: int = 20_000,
    thin: int = 100,
    seed: int = 0,
    force: bool = False,
) -> Dict[str, Any]:
    """Run pscl::ideal via Rscript (or load cached result) and compute exact posterior predictions."""
    out_path = Path(out_dir)
    meta_file = out_path / "meta.json"
    x_bin = out_path / "x_draws.bin"
    b_bin = out_path / "beta_draws.bin"

    if force or not (meta_file.exists() and x_bin.exists() and b_bin.exists()):
        out_path.mkdir(parents=True, exist_ok=True)
        train_csv = out_path.parent / "train_matrix.csv"
        if not train_csv.exists() or force:
            write_train_matrix_csv(ds, train_csv)
        env = os.environ.copy()
        env["LC_ALL"] = "C"
        cmd = [
            "Rscript",
            str(_R_SCRIPT),
            str(train_csv),
            str(out_path),
            str(int(d)),
            str(int(maxiter)),
            str(int(burnin)),
            str(int(thin)),
            f"{float(bpv):.12g}",
            str(int(seed)),
        ]
        subprocess.run(cmd, check=True, env=env)

    meta = json.loads(meta_file.read_text(encoding="utf-8"))
    S = int(meta["S"])
    I = int(meta["I"])
    J = int(meta["J"])
    d_meta = int(meta["d"])
    assert I == ds.I and J == ds.J and d_meta == d

    # Read R Fortran-ordered float64 binary arrays
    x_draws = np.fromfile(x_bin, dtype=np.float64).reshape((S, I, d), order="F").copy()
    beta_all = np.fromfile(b_bin, dtype=np.float64).reshape((S, J, d + 1), order="F").copy()
    xbar_r = np.fromfile(out_path / "xbar.bin", dtype=np.float64).reshape((I, d), order="F")
    betabar_r = np.fromfile(out_path / "betabar.bin", dtype=np.float64).reshape((J, d + 1), order="F")

    # Exact cross-check against R's getMean()
    x_err = float(np.max(np.abs(np.mean(x_draws, axis=0) - xbar_r)))
    b_err = float(np.max(np.abs(np.mean(beta_all, axis=0) - betabar_r)))
    if x_err > 1e-10 or b_err > 1e-10:
        raise RuntimeError(f"Binary read mismatch against R xbar/betabar: x_err={x_err}, b_err={b_err}")

    beta_disc = beta_all[:, :, :d]   # (S, J, d)
    alpha_diff = beta_all[:, :, d]   # (S, J) difficulty alpha_j; margin = x_i . beta_j - alpha_j

    # Reflection-half check for d=1
    reflection_info: Dict[str, Any] = {}
    if d == 1:
        x0 = x_draws[0, :, 0]
        corrs = np.array(
            [np.corrcoef(x_draws[s, :, 0], x0)[0, 1] for s in range(S)],
            dtype=np.float64,
        )
        reflection_info = {
            "min_corr_with_draw0": float(np.min(corrs)),
            "median_corr_with_draw0": float(np.median(corrs)),
            "n_flipped_draws": int(np.sum(corrs < 0.0)),
        }
        if reflection_info["n_flipped_draws"] > 0:
            raise RuntimeError(
                f"IDEAL-1D chain flipped reflection halves ({reflection_info['n_flipped_draws']} draws)!"
            )

    # Compute exact posterior predictive probabilities on train and test in float64 on GPU
    preds = compute_ideal_posterior_predictions(
        x_draws=x_draws,
        beta_disc=beta_disc,
        alpha_diff=alpha_diff,
        ds=ds,
    )

    result: Dict[str, Any] = {
        "meta": meta,
        "x_draws": x_draws,
        "beta_disc": beta_disc,
        "alpha_diff": alpha_diff,
        "reflection_info": reflection_info,
        "wall_seconds": float(meta["wall_seconds"]),
        **preds,
    }

    if d == 1:
        x_1d = x_draws[:, :, 0]        # (S, I)
        b_1d = beta_disc[:, :, 0]      # (S, J)
        a_1d = alpha_diff              # (S, J)
        var_x = np.var(x_1d, axis=0, ddof=1)
        var_beta = np.var(b_1d, axis=0, ddof=1)
        var_alpha = np.var(a_1d, axis=0, ddof=1)
        result["M_inv"] = {
            "x": var_x,
            "beta": var_beta,
            "alpha": var_alpha,
        }
        result["M_inv_stats"] = {
            "x_min": float(np.min(var_x)),
            "x_med": float(np.median(var_x)),
            "x_max": float(np.max(var_x)),
            "beta_min": float(np.min(var_beta)),
            "beta_med": float(np.median(var_beta)),
            "beta_max": float(np.max(var_beta)),
            "alpha_min": float(np.min(var_alpha)),
            "alpha_med": float(np.median(var_alpha)),
            "alpha_max": float(np.max(var_alpha)),
        }

    return result


def compute_ideal_posterior_predictions(
    x_draws: np.ndarray,
    beta_disc: np.ndarray,
    alpha_diff: np.ndarray,
    ds: RollcallDataset,
    batch_s: int = 64,
) -> Dict[str, Any]:
    """Average Phi(x_i . beta_j - alpha_j) over S draws (both linear and exact log-space)."""
    S = int(x_draws.shape[0])
    log_S = math.log(float(S))

    tr_i = jnp.asarray(ds.train_i, dtype=jnp.int32)
    tr_j = jnp.asarray(ds.train_j, dtype=jnp.int32)
    te_i = jnp.asarray(ds.test_i, dtype=jnp.int32)
    te_j = jnp.asarray(ds.test_j, dtype=jnp.int32)

    @jax.jit
    def _batch_eval(x_b, b_b, a_b):
        # x_b: (B, I, d), b_b: (B, J, d), a_b: (B, J)
        # Train margins: (B, n_train)
        m_tr = jnp.sum(x_b[:, tr_i, :] * b_b[:, tr_j, :], axis=-1) - a_b[:, tr_j]
        p_tr_sum = jnp.sum(jax.scipy.special.ndtr(m_tr), axis=0)
        # Test margins: (B, n_test)
        m_te = jnp.sum(x_b[:, te_i, :] * b_b[:, te_j, :], axis=-1) - a_b[:, te_j]
        p_te_sum = jnp.sum(jax.scipy.special.ndtr(m_te), axis=0)
        lse_yea = jax.scipy.special.logsumexp(jax.scipy.special.log_ndtr(m_te), axis=0)
        lse_nay = jax.scipy.special.logsumexp(jax.scipy.special.log_ndtr(-m_te), axis=0)
        return p_tr_sum, p_te_sum, lse_yea, lse_nay

    p_tr_acc = np.zeros(ds.n_train, dtype=np.float64)
    p_te_acc = np.zeros(ds.n_test, dtype=np.float64)
    lse_yea_acc = np.full(ds.n_test, -np.inf, dtype=np.float64)
    lse_nay_acc = np.full(ds.n_test, -np.inf, dtype=np.float64)

    for s0 in range(0, S, batch_s):
        s1 = min(s0 + batch_s, S)
        xb = jnp.asarray(x_draws[s0:s1], dtype=jnp.float64)
        bb = jnp.asarray(beta_disc[s0:s1], dtype=jnp.float64)
        ab = jnp.asarray(alpha_diff[s0:s1], dtype=jnp.float64)
        ptr, pte, ly, ln = _batch_eval(xb, bb, ab)
        p_tr_acc += np.asarray(ptr, dtype=np.float64)
        p_te_acc += np.asarray(pte, dtype=np.float64)
        lse_yea_acc = np.logaddexp(lse_yea_acc, np.asarray(ly, dtype=np.float64))
        lse_nay_acc = np.logaddexp(lse_nay_acc, np.asarray(ln, dtype=np.float64))

    pi_hat_train = p_tr_acc / float(S)
    pi_hat_test = p_te_acc / float(S)
    log_pi_yea_test = lse_yea_acc - log_S
    log_pi_nay_test = lse_nay_acc - log_S
    log_p_true_test = np.where(ds.test_y == 1, log_pi_yea_test, log_pi_nay_test)

    train_acc = float(np.mean((pi_hat_train >= 0.5) == (ds.train_y == 1)))
    test_acc = float(np.mean((pi_hat_test >= 0.5) == (ds.test_y == 1)))

    return {
        "pi_hat_test": pi_hat_test,
        "log_pi_yea_test": log_pi_yea_test,
        "log_pi_nay_test": log_pi_nay_test,
        "log_p_true_test": log_p_true_test,
        "train_acc": train_acc,
        "test_acc": test_acc,
    }


def select_distinct_ideal1d_draws(
    ideal1d: Dict[str, Any],
    n_draws: int,
    offset: int = 0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Select n_draws strictly distinct draws from the IDEAL-1D fit."""
    x_1d = ideal1d["x_draws"][:, :, 0]     # (S, I)
    b_1d = ideal1d["beta_disc"][:, :, 0]   # (S, J)
    a_1d = ideal1d["alpha_diff"]           # (S, J)
    S = int(x_1d.shape[0])
    if n_draws > S:
        raise ValueError(f"Requested {n_draws} distinct draws but only S={S} available.")
    # Evenly spaced across S with wrap-around shift by offset
    base = np.linspace(0, S - 1, n_draws, endpoint=False)
    idx = (np.floor(base).astype(np.int64) + int(offset)) % S
    if len(np.unique(idx)) != n_draws:
        raise RuntimeError(f"Non-distinct draw indices generated for n_draws={n_draws}")
    return (
        x_1d[idx].copy(),
        b_1d[idx].copy(),
        a_1d[idx].copy(),
    )


def evaluate_dw_nominate(
    ds: RollcallDataset,
    zero_clip: float = 0.0005,
) -> Dict[str, Any]:
    """Construct DW-NOMINATE test predictions from Voteview's prob field.

    Voteview stores prob as the estimated probability of the vote AS CAST, rounded to 0.1%
    (0.0 to 100.0). Therefore:
      - pi_hat_yea = prob for a Yea (y=1), and 1 - prob for a Nay (y=0).
      - Because Voteview rounds probabilities < 0.0005 down to 0.0, exact 0.0 cast probabilities
        produce log(0) = -inf in NLL unless floored at the rounding half-LSB (default 0.0005).
    """
    p_cast_raw = ds.dw_prob_cast_test.copy()
    pi_hat_raw = np.where(ds.test_y == 1, p_cast_raw, 1.0 - p_cast_raw)

    # Clip only cast probabilities that rounded to exact 0.0 (or 1.0 for log-odds symmetry)
    p_cast_safe = np.clip(p_cast_raw, zero_clip, 1.0 - zero_clip)
    pi_hat_safe = np.where(ds.test_y == 1, p_cast_safe, 1.0 - p_cast_safe)
    log_pi_yea = np.log(pi_hat_safe)
    log_pi_nay = np.log(1.0 - pi_hat_safe)
    log_p_true = np.log(p_cast_safe)

    # Sensitivity across rounding clip values for full transparency
    sensitivity = {}
    for eps in (0.0005, 0.00025, 0.0001, 1e-6):
        pc = np.clip(p_cast_raw, eps, 1.0)
        sensitivity[f"clip_{eps:g}"] = float(-np.mean(np.log(pc)))

    return {
        "pi_hat_test": pi_hat_raw,
        "pi_hat_test_clipped": pi_hat_safe,
        "log_pi_yea_test": log_pi_yea,
        "log_pi_nay_test": log_pi_nay,
        "log_p_true_test": log_p_true,
        "test_acc": float(np.mean((pi_hat_raw >= 0.5) == (ds.test_y == 1))),
        "n_zero_cast_test": int(ds.dw_n_zero_cast_test),
        "n_hundred_cast_test": int(ds.dw_n_hundred_cast_test),
        "zero_clip": float(zero_clip),
        "nll_clip_sensitivity": sensitivity,
        "wall_seconds": float("nan"),
    }
