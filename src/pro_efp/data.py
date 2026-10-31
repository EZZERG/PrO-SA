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
