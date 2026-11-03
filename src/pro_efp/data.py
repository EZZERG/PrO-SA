"""Dataset generation, storage, and checksum verification (HANDOVER.md §3, MATH_BLUEPRINT.md §6)."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Dict

import numpy as np

DATA_DIR = Path(__file__).resolve().parents[2] / "data"


def _compute_checksum(arrays: Dict[str, np.ndarray]) -> str:
    h = hashlib.sha256()
    for k in sorted(arrays.keys()):
        if k == "checksum":
            continue
        arr = np.asarray(arrays[k])
        h.update(k.encode("utf-8"))
        h.update(str(arr.dtype).encode("utf-8"))
        h.update(str(arr.shape).encode("utf-8"))
        h.update(arr.tobytes())
    return h.hexdigest()


def save_dataset(path: Path, arrays: Dict[str, Any]) -> Dict[str, Any]:
    path.parent.mkdir(parents=True, exist_ok=True)
    np_arrays = {k: np.asarray(v) for k, v in arrays.items() if k != "checksum"}
    checksum = _compute_checksum(np_arrays)
    np_arrays["checksum"] = np.array(checksum)
    np.savez(path, **np_arrays)
    return load_dataset(path)


def load_dataset(path: Path) -> Dict[str, Any]:
    with np.load(path, allow_pickle=False) as f:
        data = {k: f[k] for k in f.files}
    stored_checksum = str(data["checksum"].item())
    computed_checksum = _compute_checksum(data)
    if stored_checksum != computed_checksum:
        raise ValueError(
            f"Checksum mismatch in {path}: stored={stored_checksum}, computed={computed_checksum}"
        )
    return data


def get_exp1_dataset(
    target: str, seed: int = 0, data_dir: Path = DATA_DIR
) -> Dict[str, Any]:
    """Generate or load Experiment 1 dataset (MATH_BLUEPRINT.md §6.1).

    target: 'smooth' or 'separated'
    seed: dataset seed (0 default, 1 and 2 for robustness cells)
    """
    if target not in ("smooth", "separated"):
        raise ValueError(f"Unknown Exp. 1 target: {target}")
    path = data_dir / f"exp1_{target}_seed{seed}.npz"
    if path.exists():
        return load_dataset(path)

    # Distinct deterministic seed offset per target + dataset seed
    base_seed = (1000 if target == "smooth" else 2000) + int(seed)
    rng = np.random.Generator(np.random.PCG64(base_seed))
    n = 64
    lam = 8.0
    tau = 3.0

    if target == "smooth":
        s0 = 1.0
        x = rng.normal(loc=0.0, scale=2.0, size=n).astype(np.float64)
        p0_weights = np.array([1.0], dtype=np.float64)
        p0_means = np.array([0.0], dtype=np.float64)
        p0_stds = np.array([2.0], dtype=np.float64)
    else:
        s0 = 0.3
        x1 = rng.normal(loc=-1.5, scale=0.3, size=48).astype(np.float64)
        x2 = rng.normal(loc=+1.5, scale=0.3, size=16).astype(np.float64)
        x = np.concatenate([x1, x2])
        p0_weights = np.array([0.75, 0.25], dtype=np.float64)
        p0_means = np.array([-1.5, +1.5], dtype=np.float64)
        p0_stds = np.array([0.3, 0.3], dtype=np.float64)

    payload = {
        "experiment": "exp1",
        "target": target,
        "seed": np.int64(seed),
        "base_seed": np.int64(base_seed),
        "n": np.int64(n),
        "lam": np.float64(lam),
        "s0": np.float64(s0),
        "tau": np.float64(tau),
        "x": x,
        "p0_weights": p0_weights,
        "p0_means": p0_means,
        "p0_stds": p0_stds,
    }
    return save_dataset(path, payload)


def get_exp2_gaussian_dataset(
    d: int, seed: int = 0, data_dir: Path = DATA_DIR
) -> Dict[str, Any]:
    """Generate or load Experiment 2 conjugate Gaussian regression dataset (MATH_BLUEPRINT.md §6.2)."""
    path = data_dir / f"exp2_gaussian_d{d}_seed{seed}.npz"
    if path.exists():
        return load_dataset(path)

    base_seed = 3000 + 100 * int(d) + int(seed)
    rng = np.random.Generator(np.random.PCG64(base_seed))
    n = 64
    n_test = 5000
    lam = 8.0
    sigma = 0.75
    tau = 3.0

    idx = np.arange(d)
    Sigma_d = 0.5 ** np.abs(idx[:, None] - idx[None, :])
    cov_x = Sigma_d / float(d)
    L_x = np.linalg.cholesky(cov_x)

    v_d = np.ones(d, dtype=np.float64) / np.sqrt(float(d))
    quad = float(v_d @ Sigma_d @ v_d)
    a_s = 1.0
    beta_plus = (a_s * np.sqrt(float(d)) / np.sqrt(quad)) * v_d
    beta_minus = -beta_plus

    X = rng.normal(size=(n, d)).astype(np.float64) @ L_x.T
    eps = rng.normal(size=n).astype(np.float64)
    y = np.empty(n, dtype=np.float64)
    y[:48] = X[:48] @ beta_minus + sigma * eps[:48]
    y[48:] = X[48:] @ beta_plus + sigma * eps[48:]

    # 5,000-pair test set from the same mixture (48:16 = 3750:1250 proportions)
    n_test_minus = (n_test * 48) // 64
    X_test = rng.normal(size=(n_test, d)).astype(np.float64) @ L_x.T
    eps_test = rng.normal(size=n_test).astype(np.float64)
    y_test = np.empty(n_test, dtype=np.float64)
    y_test[:n_test_minus] = X_test[:n_test_minus] @ beta_minus + sigma * eps_test[:n_test_minus]
    y_test[n_test_minus:] = X_test[n_test_minus:] @ beta_plus + sigma * eps_test[n_test_minus:]

    payload = {
        "experiment": "exp2_gaussian",
        "d": np.int64(d),
        "seed": np.int64(seed),
        "base_seed": np.int64(base_seed),
        "n": np.int64(n),
        "lam": np.float64(lam),
        "sigma": np.float64(sigma),
        "tau": np.float64(tau),
        "Sigma_d": Sigma_d,
        "v_d": v_d,
        "beta_plus": beta_plus,
        "beta_minus": beta_minus,
        "X": X,
        "y": y,
        "X_test": X_test,
        "y_test": y_test,
    }
    return save_dataset(path, payload)


def get_exp2_logistic_dataset(
    d: int = 64, seed: int = 0, data_dir: Path = DATA_DIR
) -> Dict[str, Any]:
    """Generate or load Experiment 2 non-conjugate logistic dataset (MATH_BLUEPRINT.md §6.3)."""
    path = data_dir / f"exp2_logistic_d{d}_seed{seed}.npz"
    if path.exists():
        return load_dataset(path)

    base_seed = 4000 + 100 * int(d) + int(seed)
    rng = np.random.Generator(np.random.PCG64(base_seed))
    n = 64
    n_test = 5000
    lam = 8.0
    tau = 3.0

    idx = np.arange(d)
    Sigma_d = 0.5 ** np.abs(idx[:, None] - idx[None, :])
    cov_x = Sigma_d / float(d)
    L_x = np.linalg.cholesky(cov_x)

    v_d = np.ones(d, dtype=np.float64) / np.sqrt(float(d))
    quad = float(v_d @ Sigma_d @ v_d)
    beta_plus = (1.0 * np.sqrt(float(d)) / np.sqrt(quad)) * v_d
    beta = 2.0 * beta_plus

    X = rng.normal(size=(n, d)).astype(np.float64) @ L_x.T
    delta = rng.normal(size=n).astype(np.float64)
    theta_i = beta[None, :] + delta[:, None] * v_d[None, :]
    logits = np.sum(X * theta_i, axis=1)
    probs = 1.0 / (1.0 + np.exp(-logits))
    y = (rng.uniform(size=n) < probs).astype(np.float64)

    X_test = rng.normal(size=(n_test, d)).astype(np.float64) @ L_x.T
    delta_test = rng.normal(size=n_test).astype(np.float64)
    theta_test = beta[None, :] + delta_test[:, None] * v_d[None, :]
    logits_test = np.sum(X_test * theta_test, axis=1)
    probs_test = 1.0 / (1.0 + np.exp(-logits_test))
    y_test = (rng.uniform(size=n_test) < probs_test).astype(np.float64)

    payload = {
        "experiment": "exp2_logistic",
        "d": np.int64(d),
        "seed": np.int64(seed),
        "base_seed": np.int64(base_seed),
        "n": np.int64(n),
        "lam": np.float64(lam),
        "tau": np.float64(tau),
        "Sigma_d": Sigma_d,
        "v_d": v_d,
        "beta": beta,
        "X": X,
        "y": y,
        "X_test": X_test,
        "y_test": y_test,
    }
    return save_dataset(path, payload)


def get_exp3_dataset(
    seed: int = 0, data_dir: Path = DATA_DIR
) -> Dict[str, Any]:
    """Generate or load Experiment 3 learnable variance dataset (MATH_BLUEPRINT.md §6.4)."""
    path = data_dir / f"exp3_seed{seed}.npz"
    if path.exists():
        return load_dataset(path)

    base_seed = 5000 + int(seed)
    rng = np.random.Generator(np.random.PCG64(base_seed))
    n = 16
    lam = 4.0
    tau_nu = 2.0
    a_v = 3.0

    y1 = rng.normal(loc=-1.0, scale=0.3, size=12).astype(np.float64)
    y2 = rng.normal(loc=+1.0, scale=0.01, size=4).astype(np.float64)
    y = np.concatenate([y1, y2])

    p0_weights = np.array([0.75, 0.25], dtype=np.float64)
    p0_means = np.array([-1.0, +1.0], dtype=np.float64)
    p0_stds = np.array([0.3, 0.01], dtype=np.float64)

    payload = {
        "experiment": "exp3",
        "seed": np.int64(seed),
        "base_seed": np.int64(base_seed),
        "n": np.int64(n),
        "lam": np.float64(lam),
        "tau_nu": np.float64(tau_nu),
        "a_v": np.float64(a_v),
        "y": y,
        "p0_weights": p0_weights,
        "p0_means": p0_means,
        "p0_stds": p0_stds,
    }
    return save_dataset(path, payload)


# ---------------------------------------------------------------------------
# Theophylline Oral Pharmacokinetics Dataset (Boeckmann, Sheiner, & Beal, 1994)
# ---------------------------------------------------------------------------

_THEOPH_RAW_SUBJECTS = (
    (1, 79.6, 4.02, [0.0, 0.25, 0.57, 1.12, 2.02, 3.82, 5.1, 7.03, 9.05, 12.12, 24.37], [0.74, 2.84, 6.57, 10.5, 9.66, 8.58, 8.36, 7.47, 6.89, 5.94, 3.28]),
    (2, 72.4, 4.4, [0.0, 0.27, 0.52, 1.0, 1.92, 3.5, 5.02, 7.03, 9.0, 12.0, 24.3], [0.0, 1.72, 7.91, 8.31, 8.33, 6.85, 6.08, 5.4, 4.55, 3.01, 0.9]),
    (3, 70.5, 4.53, [0.0, 0.27, 0.58, 1.02, 2.02, 3.62, 5.08, 7.07, 9.0, 12.15, 24.17], [0.0, 4.4, 6.9, 8.2, 7.8, 7.5, 6.2, 5.3, 4.9, 3.7, 1.05]),
    (4, 72.7, 4.4, [0.0, 0.35, 0.6, 1.07, 2.13, 3.5, 5.02, 7.02, 9.02, 11.98, 24.65], [0.0, 1.89, 4.6, 8.6, 8.38, 7.54, 6.88, 5.78, 5.33, 4.19, 1.15]),
    (5, 54.6, 5.86, [0.0, 0.3, 0.52, 1.0, 2.02, 3.5, 5.02, 7.02, 9.1, 12.0, 24.35], [0.0, 2.02, 5.63, 11.4, 9.33, 8.74, 7.56, 7.09, 5.9, 4.37, 1.57]),
    (6, 80.0, 4.0, [0.0, 0.27, 0.58, 1.15, 2.03, 3.57, 5.0, 7.0, 9.22, 12.1, 23.85], [0.0, 1.29, 3.08, 6.44, 6.32, 5.53, 4.94, 4.02, 3.46, 2.78, 0.92]),
    (7, 64.6, 4.95, [0.0, 0.25, 0.5, 1.02, 2.02, 3.48, 5.0, 6.98, 9.0, 12.05, 24.22], [0.15, 0.85, 2.35, 5.02, 6.58, 7.09, 6.66, 5.25, 4.39, 3.53, 1.15]),
    (8, 70.5, 4.53, [0.0, 0.25, 0.52, 0.98, 2.02, 3.53, 5.05, 7.15, 9.07, 12.1, 24.12], [0.0, 3.05, 3.05, 7.31, 7.56, 6.59, 5.88, 4.73, 4.57, 3.0, 1.25]),
    (9, 86.4, 3.1, [0.0, 0.3, 0.63, 1.05, 2.02, 3.53, 5.02, 7.17, 8.8, 11.6, 24.43], [0.0, 7.37, 9.03, 7.14, 6.33, 5.66, 5.67, 4.24, 4.11, 3.16, 1.12]),
    (10, 58.2, 5.5, [0.0, 0.37, 0.77, 1.02, 2.05, 3.55, 5.05, 7.08, 9.38, 12.1, 23.7], [0.24, 2.89, 5.22, 6.41, 7.83, 10.21, 9.18, 8.02, 7.14, 5.68, 2.42]),
    (11, 65.0, 4.92, [0.0, 0.25, 0.5, 0.98, 1.98, 3.6, 5.02, 7.03, 9.03, 12.12, 24.08], [0.0, 4.86, 7.24, 8.0, 6.81, 5.87, 5.22, 4.45, 3.62, 2.69, 0.86]),
    (12, 60.5, 5.3, [0.0, 0.25, 0.5, 1.0, 2.0, 3.52, 5.07, 7.07, 9.03, 12.05, 24.15], [0.0, 1.25, 3.96, 7.82, 9.72, 9.75, 8.57, 6.59, 6.11, 4.57, 1.17]),
)


def _bateman_np(t: np.ndarray, theta: np.ndarray, dose: float | np.ndarray) -> np.ndarray:
    """Analytical 1-compartment Bateman concentration C_lin(t; theta, D) with smooth limit at ka ~ ke."""
    t1, t2, t3 = float(theta[0]), float(theta[1]), float(theta[2])
    ka = np.exp(t1)
    ke = np.exp(t2)
    V = np.exp(t3)
    if abs(t1 - t2) < 1e-5:
        kbar = 0.5 * (ka + ke)
        return (dose * ka * t / V) * np.exp(-kbar * t) * (1.0 - ((ka - ke) ** 2 * (t ** 2)) / 24.0)
    return (dose * ka / (V * (ka - ke))) * (np.exp(-ke * t) - np.exp(-ka * t))


def _mm_ode_rk4_single_subject_np(
    t_obs: np.ndarray,
    theta: np.ndarray,
    dose: float,
    gamma_mm: float = 0.05,
    t_max: float = 25.0,
    k_rk4: int = 50,
) -> np.ndarray:
    """Fixed-step RK4 integration (K=50, dt=0.5 hr) with cubic-Hermite interpolation for one subject."""
    ka = float(np.exp(theta[0]))
    ke = float(np.exp(theta[1]))
    V = float(np.exp(theta[2]))
    dt = t_max / float(k_rk4)

    c_grid = np.zeros(k_rk4 + 1, dtype=np.float64)
    d_grid = np.zeros(k_rk4 + 1, dtype=np.float64)

    def rhs(t_val: float, c_val: float) -> float:
        return (dose * ka / V) * np.exp(-ka * t_val) - (ke * c_val) / (1.0 + gamma_mm * c_val)

    c = 0.0
    for k in range(k_rk4):
        t_k = k * dt
        k1 = rhs(t_k, c)
        c_grid[k] = c
        d_grid[k] = k1
        k2 = rhs(t_k + 0.5 * dt, c + 0.5 * dt * k1)
        k3 = rhs(t_k + 0.5 * dt, c + 0.5 * dt * k2)
        k4 = rhs(t_k + dt, c + dt * k3)
        c = c + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    c_grid[k_rk4] = c
    d_grid[k_rk4] = rhs(t_max, c)

    scaled_t = t_obs / dt
    idx = np.clip(np.floor(scaled_t).astype(np.int64), 0, k_rk4 - 1)
    u = scaled_t - idx.astype(np.float64)
    c0 = c_grid[idx]
    c1 = c_grid[idx + 1]
    d0 = d_grid[idx] * dt
    d1 = d_grid[idx + 1] * dt
    u2 = u * u
    u3 = u2 * u
    h00 = 2.0 * u3 - 3.0 * u2 + 1.0
    h10 = u3 - 2.0 * u2 + u
    h01 = -2.0 * u3 + 3.0 * u2
    h11 = u3 - u2
    return h00 * c0 + h10 * d0 + h01 * c1 + h11 * d1


def get_theoph_dataset(data_dir: Path = DATA_DIR) -> Dict[str, Any]:
    """Build or load the preprocessed Theophylline dataset (n = 120 post-dose observations across S = 12 subjects)
    together with per-subject NLS parameter fits for Tier 1 (Bateman) and Tier 2 (Michaelis-Menten ODE).
    """
    from scipy.optimize import minimize

    path = data_dir / "theoph_dataset.npz"
    if path.exists():
        return load_dataset(path)

    S = 12
    M = 10
    n = S * M  # 120 strictly positive time points (t > 0)
    d_blocks = S * 3  # 36 subject-phase window blocks in Mode B

    subject_wt = np.zeros(S, dtype=np.float64)
    subject_dose = np.zeros(S, dtype=np.float64)
    subject_time = np.zeros((S, M), dtype=np.float64)
    subject_conc = np.zeros((S, M), dtype=np.float64)
    raw_time_all = np.zeros((S, M + 1), dtype=np.float64)
    raw_conc_all = np.zeros((S, M + 1), dtype=np.float64)

    for s_idx, (subj_id, wt, dose, times, concs) in enumerate(_THEOPH_RAW_SUBJECTS):
        assert subj_id == s_idx + 1
        t_arr = np.asarray(times, dtype=np.float64)
        y_arr = np.asarray(concs, dtype=np.float64)
        raw_time_all[s_idx] = t_arr
        raw_conc_all[s_idx] = y_arr

        pos_mask = t_arr > 0.0
        t_pos = t_arr[pos_mask]
        y_pos = y_arr[pos_mask]
        assert t_pos.shape == (M,), f"Subject {subj_id} has {t_pos.shape[0]} positive time points, expected {M}"

        subject_wt[s_idx] = float(wt)
        subject_dose[s_idx] = float(dose)
        subject_time[s_idx] = t_pos
        subject_conc[s_idx] = y_pos

    # Flattened pointwise arrays of length n = 120
    subject_idx = np.repeat(np.arange(S, dtype=np.int64), M)
    subject_id = subject_idx + 1
    wt_flat = np.repeat(subject_wt, M)
    dose_flat = np.repeat(subject_dose, M)
    time_flat = subject_time.reshape(n)
    conc_flat = subject_conc.reshape(n)

    # Mode B: 36 windowed subject blocks (Absorption: (0, 1.5], Peak/Dist: (1.5, 6.0], Elimination: > 6.0)
    block_idx = np.zeros(n, dtype=np.int64)
    block_weights = np.zeros((d_blocks, n), dtype=np.float64)
    for s_idx in range(S):
        row_offset = s_idx * M
        t_s = subject_time[s_idx]
        m0 = (t_s > 0.0) & (t_s <= 1.5)
        m1 = (t_s > 1.5) & (t_s <= 6.0)
        m2 = t_s > 6.0
        for p_idx, mask in enumerate((m0, m1, m2)):
            b = 3 * s_idx + p_idx
            idx_global = row_offset + np.where(mask)[0]
            assert idx_global.size > 0
            block_idx[idx_global] = b
            block_weights[b, idx_global] = 1.0 / float(idx_global.size)

    # Physiological prior N(mu_0, Sigma_0)
    mu_0 = np.array([np.log(1.5), np.log(0.08), np.log(0.45)], dtype=np.float64)
    sigma_0 = np.array([0.6, 0.5, 0.3], dtype=np.float64)
    sigma_obs = 0.70
    gamma_mm = 0.05

    # Per-subject NLS fits for defensive proposal g(theta)
    theta_nls_bateman = np.zeros((S, 3), dtype=np.float64)
    theta_nls_mm_ode = np.zeros((S, 3), dtype=np.float64)
    rss_bateman = np.zeros(S, dtype=np.float64)
    rss_mm_ode = np.zeros(S, dtype=np.float64)

    for s_idx in range(S):
        t_s = subject_time[s_idx]
        y_s = subject_conc[s_idx]
        d_s = float(subject_dose[s_idx])

        res_b = minimize(
            lambda th: float(np.sum((y_s - _bateman_np(t_s, th, d_s)) ** 2)),
            mu_0,
            method="BFGS",
        )
        theta_nls_bateman[s_idx] = res_b.x
        rss_bateman[s_idx] = float(res_b.fun)

        res_m = minimize(
            lambda th: float(
                np.sum(
                    (
                        y_s
                        - _mm_ode_rk4_single_subject_np(
                            t_s, th, d_s, gamma_mm=gamma_mm, t_max=25.0, k_rk4=50
                        )
                    )
                    ** 2
                )
            ),
            theta_nls_bateman[s_idx],
            method="BFGS",
        )
        theta_nls_mm_ode[s_idx] = res_m.x
        rss_mm_ode[s_idx] = float(res_m.fun)

    payload = {
        "experiment": "theoph",
        "S": np.int64(S),
        "M": np.int64(M),
        "n": np.int64(n),
        "d_pointwise": np.int64(n),
        "d_windowed": np.int64(d_blocks),
        "lam_pointwise": np.float64(np.sqrt(float(n))),
        "lam_windowed": np.float64(np.sqrt(float(d_blocks))),
        "sigma_obs": np.float64(sigma_obs),
        "gamma_mm": np.float64(gamma_mm),
        "mu_0": mu_0,
        "sigma_0": sigma_0,
        "mean_dose": np.float64(np.mean(subject_dose)),
        "subject_id": subject_id,
        "subject_idx": subject_idx,
        "wt": wt_flat,
        "dose": dose_flat,
        "time": time_flat,
        "conc": conc_flat,
        "subject_wt": subject_wt,
        "subject_dose": subject_dose,
        "subject_time": subject_time,
        "subject_conc": subject_conc,
        "raw_time_all": raw_time_all,
        "raw_conc_all": raw_conc_all,
        "block_idx": block_idx,
        "block_weights": block_weights,
        "theta_nls_bateman": theta_nls_bateman,
        "theta_nls_mm_ode": theta_nls_mm_ode,
        "rss_bateman": rss_bateman,
        "rss_mm_ode": rss_mm_ode,
    }
    return save_dataset(path, payload)
