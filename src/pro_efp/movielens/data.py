"""MovieLens-1M deterministic support filtering, rating-stratified splits, and sparse CSR structures."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np


DEFAULT_ML1M_DIR = Path(__file__).resolve().parents[3] / "data" / "movielens" / "ml-1m"


@dataclass
class MovieLensDataset:
    """Filtered MovieLens-1M dataset with flat shuffled edges, CSR adjacency, and movie metadata."""

    seed: int
    I: int
    J: int
    n_all: int
    n_train: int
    n_val: int
    n_test: int
    mu0: float
    marginal_probs: np.ndarray          # (5,) training marginal rating probabilities
    marginal_nll_val: float             # marginal rating-frequency NLL on val
    marginal_nll_test: float            # marginal rating-frequency NLL on test

    # Training edges in contention-free shuffled order (for fast GPU segment_sum!)
    train_i: np.ndarray                 # (n_train,) int32
    train_j: np.ndarray                 # (n_train,) int32
    train_y: np.ndarray                 # (n_train,) int32 in {1,2,3,4,5}

    # CSR row (user) and column (movie) adjacency over training edge indices 0..n_train-1
    row_indptr: np.ndarray              # (I + 1,) int32
    row_edge_idx: np.ndarray            # (n_train,) int32 (indices into shuffled train arrays)
    col_indptr: np.ndarray              # (J + 1,) int32
    col_edge_idx: np.ndarray            # (n_train,) int32

    # Validation and test flat edge arrays
    val_i: np.ndarray                   # (n_val,) int32
    val_j: np.ndarray                   # (n_val,) int32
    val_y: np.ndarray                   # (n_val,) int32
    test_i: np.ndarray                  # (n_test,) int32
    test_j: np.ndarray                  # (n_test,) int32
    test_y: np.ndarray                  # (n_test,) int32

    # Metadata & per-entity empirical statistics
    orig_user_ids: np.ndarray           # (I,) int32
    orig_movie_ids: np.ndarray          # (J,) int32
    movie_titles: List[str]             # length J
    movie_genres: List[str]             # length J
    movie_emp_count: np.ndarray         # (J,) int32 (across all filtered ratings)
    movie_emp_mean: np.ndarray          # (J,) float64
    movie_emp_var: np.ndarray           # (J,) float64
    user_train_count: np.ndarray        # (I,) int32
    movie_train_count: np.ndarray       # (J,) int32
    polarizing_movie_mask: np.ndarray   # (J,) bool (top quartile of empirical variance)
    consensus_movie_mask: np.ndarray    # (J,) bool (bottom quartile of empirical variance)

    # Fixed 32 held-out rating indices for rotation-invariant R-hat summary (§4.1)
    rhat_probe_idx: np.ndarray          # (32,) int32 indices into test set

    def p_theta(self, rank: int = 10) -> int:
        return (rank + 1) * (self.I + self.J)


def _load_raw_ml1m(data_dir: Path) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[int, Tuple[str, str]]]:
    ratings_path = data_dir / "ratings.dat"
    movies_path = data_dir / "movies.dat"
    if not ratings_path.exists() or not movies_path.exists():
        raise FileNotFoundError(f"MovieLens-1M files not found in {data_dir}")

    movie_meta: Dict[int, Tuple[str, str]] = {}
    with open(movies_path, "r", encoding="latin-1") as f:
        for line in f:
            parts = line.rstrip("\r\n").split("::")
            if len(parts) >= 3:
                movie_meta[int(parts[0])] = (parts[1], parts[2])

    users: List[int] = []
    movies: List[int] = []
    ratings: List[int] = []
    with open(ratings_path, "r", encoding="latin-1") as f:
        for line in f:
            u, m, r, _ = line.rstrip("\r\n").split("::")
            users.append(int(u))
            movies.append(int(m))
            ratings.append(int(r))

    return (
        np.asarray(users, dtype=np.int32),
        np.asarray(movies, dtype=np.int32),
        np.asarray(ratings, dtype=np.int32),
        movie_meta,
    )


def _apply_support_filter(
    users: np.ndarray,
    movies: np.ndarray,
    ratings: np.ndarray,
    min_movie_ratings: int = 10,
    min_user_ratings: int = 20,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Iterative support filter (§1): drop movies < 10, then users < 20, until fixed point."""
    mask = np.ones(len(ratings), dtype=bool)
    while True:
        prev = int(mask.sum())
        # Step 1: drop movies with fewer than min_movie_ratings total ratings
        m_ids, m_cnt = np.unique(movies[mask], return_counts=True)
        keep_m = m_ids[m_cnt >= min_movie_ratings]
        mask &= np.isin(movies, keep_m)
        # Step 2: drop users with fewer than min_user_ratings remaining ratings
        u_ids, u_cnt = np.unique(users[mask], return_counts=True)
        keep_u = u_ids[u_cnt >= min_user_ratings]
        mask &= np.isin(users, keep_u)
        if int(mask.sum()) == prev:
            break

    u_f = users[mask]
    m_f = movies[mask]
    r_f = ratings[mask]
    orig_u, u_idx = np.unique(u_f, return_inverse=True)
    orig_m, m_idx = np.unique(m_f, return_inverse=True)
    return (
        u_idx.astype(np.int32),
        m_idx.astype(np.int32),
        r_f.astype(np.int32),
        orig_u.astype(np.int32),
        orig_m.astype(np.int32),
    )


def _stratified_split_with_degree_guards(
    u_idx: np.ndarray,
    m_idx: np.ndarray,
    r_all: np.ndarray,
    I: int,
    J: int,
    seed: int,
    min_train_user: int = 15,
    min_train_movie: int = 8,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rating-stratified 80/10/10 split enforcing user_train >= 15 and movie_train >= 8 (§1).

    Algorithm:
      Start with all edges in train. Within each rating class c in {1..5}, permute edges
      deterministically with seed and greedily move eligible edges to val (target 10%) and
      test (target 10%), rejecting any single move that would drop u's train count below 15
      or m's train count below 8.
    """
    n_all = len(r_all)
    rng = np.random.default_rng(int(seed))
    user_train_cnt = np.bincount(u_idx, minlength=I).astype(np.int32)
    movie_train_cnt = np.bincount(m_idx, minlength=J).astype(np.int32)

    # 0 = train, 1 = val, 2 = test
    split = np.zeros(n_all, dtype=np.int8)

    for c in range(1, 6):
        idx_c = np.flatnonzero(r_all == c)
        perm = rng.permutation(idx_c)
        n_c = len(perm)
        target_val = int(round(0.10 * n_c))
        target_test = int(round(0.10 * n_c))

        val_got = 0
        test_got = 0
        for e in perm:
            if val_got >= target_val and test_got >= target_test:
                break
            u = u_idx[e]
            m = m_idx[e]
            if user_train_cnt[u] <= min_train_user or movie_train_cnt[m] <= min_train_movie:
                continue
            user_train_cnt[u] -= 1
            movie_train_cnt[m] -= 1
            # Interleave val and test assignments so both get identical degree distributions
            if val_got < target_val and (val_got <= test_got or test_got >= target_test):
                split[e] = 1
                val_got += 1
            else:
                split[e] = 2
                test_got += 1

    train_idx = np.flatnonzero(split == 0)
    val_idx = np.flatnonzero(split == 1)
    test_idx = np.flatnonzero(split == 2)

    # Verify strict invariants
    assert int(user_train_cnt.min()) >= min_train_user, f"Min user train count {user_train_cnt.min()} < {min_train_user}"
    assert int(movie_train_cnt.min()) >= min_train_movie, f"Min movie train count {movie_train_cnt.min()} < {min_train_movie}"
    return train_idx, val_idx, test_idx


def load_movielens_1m(
    seed: int = 0,
    data_dir: Path = DEFAULT_ML1M_DIR,
) -> MovieLensDataset:
    """Load MovieLens-1M, apply deterministic support filter, and build stratified split."""
    users_raw, movies_raw, ratings_raw, movie_meta = _load_raw_ml1m(Path(data_dir))
    u_idx, m_idx, r_all, orig_u, orig_m = _apply_support_filter(
        users_raw, movies_raw, ratings_raw, min_movie_ratings=10, min_user_ratings=20
    )
    I = int(len(orig_u))
    J = int(len(orig_m))
    n_all = int(len(r_all))

    train_sel, val_sel, test_sel = _stratified_split_with_degree_guards(
        u_idx, m_idx, r_all, I, J, seed=seed, min_train_user=15, min_train_movie=8
    )

    # Shuffle training edges deterministically so GPU segment_sum has ZERO warp atomic contention
    rng_shuf = np.random.default_rng(10_000 + int(seed))
    shuf = rng_shuf.permutation(len(train_sel))
    train_sel = train_sel[shuf]

    train_i = u_idx[train_sel].astype(np.int32)
    train_j = m_idx[train_sel].astype(np.int32)
    train_y = r_all[train_sel].astype(np.int32)

    val_i = u_idx[val_sel].astype(np.int32)
    val_j = m_idx[val_sel].astype(np.int32)
    val_y = r_all[val_sel].astype(np.int32)

    test_i = u_idx[test_sel].astype(np.int32)
    test_j = m_idx[test_sel].astype(np.int32)
    test_y = r_all[test_sel].astype(np.int32)

    # Build CSR row (user) and column (movie) adjacency over training edges
    row_edge_idx = np.argsort(train_i, kind="mergesort").astype(np.int32)
    user_train_count = np.bincount(train_i, minlength=I).astype(np.int32)
    row_indptr = np.concatenate([[0], np.cumsum(user_train_count)]).astype(np.int32)

    col_edge_idx = np.argsort(train_j, kind="mergesort").astype(np.int32)
    movie_train_count = np.bincount(train_j, minlength=J).astype(np.int32)
    col_indptr = np.concatenate([[0], np.cumsum(movie_train_count)]).astype(np.int32)

    mu0 = float(np.mean(train_y.astype(np.float64)))
    cnt_tr = np.bincount(train_y - 1, minlength=5).astype(np.float64)
    marginal_probs = cnt_tr / float(len(train_y))
    marginal_nll_val = float(-np.mean(np.log(marginal_probs[val_y - 1])))
    marginal_nll_test = float(-np.mean(np.log(marginal_probs[test_y - 1])))

    # Movie metadata & empirical variance (computed on training split to avoid test leakage!)
    movie_titles = [movie_meta.get(int(mid), (f"Movie {mid}", ""))[0] for mid in orig_m]
    movie_genres = [movie_meta.get(int(mid), (f"Movie {mid}", ""))[1] for mid in orig_m]

    movie_emp_count = np.bincount(m_idx, minlength=J).astype(np.int32)
    # Use training ratings for polarizing/consensus stratification (clean, no test leakage)
    tr_sum = np.bincount(train_j, weights=train_y.astype(np.float64), minlength=J)
    tr_sum2 = np.bincount(train_j, weights=(train_y.astype(np.float64) ** 2), minlength=J)
    movie_emp_mean = tr_sum / np.maximum(movie_train_count, 1)
    # Sample variance (ddof=1)
    movie_emp_var = np.maximum(
        (tr_sum2 - movie_train_count * (movie_emp_mean ** 2)) / np.maximum(movie_train_count - 1, 1),
        0.0,
    )
    q25, q75 = np.quantile(movie_emp_var, [0.25, 0.75])
    polarizing_movie_mask = movie_emp_var >= q75
    consensus_movie_mask = movie_emp_var <= q25

    # Fixed 32 held-out test probes for rotation-invariant R-hat summary (§4.1)
    rng_probe = np.random.default_rng(777_000 + int(seed))
    rhat_probe_idx = np.sort(rng_probe.choice(len(test_y), size=32, replace=False)).astype(np.int32)

    return MovieLensDataset(
        seed=int(seed),
        I=I,
        J=J,
        n_all=n_all,
        n_train=int(len(train_y)),
        n_val=int(len(val_y)),
        n_test=int(len(test_y)),
        mu0=mu0,
        marginal_probs=marginal_probs,
        marginal_nll_val=marginal_nll_val,
        marginal_nll_test=marginal_nll_test,
        train_i=train_i,
        train_j=train_j,
        train_y=train_y,
        row_indptr=row_indptr,
        row_edge_idx=row_edge_idx,
        col_indptr=col_indptr,
        col_edge_idx=col_edge_idx,
        val_i=val_i,
        val_j=val_j,
        val_y=val_y,
        test_i=test_i,
        test_j=test_j,
        test_y=test_y,
        orig_user_ids=orig_u,
        orig_movie_ids=orig_m,
        movie_titles=movie_titles,
        movie_genres=movie_genres,
        movie_emp_count=movie_emp_count,
        movie_emp_mean=movie_emp_mean,
        movie_emp_var=movie_emp_var,
        user_train_count=user_train_count,
        movie_train_count=movie_train_count,
        polarizing_movie_mask=polarizing_movie_mask,
        consensus_movie_mask=consensus_movie_mask,
        rhat_probe_idx=rhat_probe_idx,
    )
