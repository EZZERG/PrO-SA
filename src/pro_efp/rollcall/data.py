"""Voteview 106th Congress data loading, filtering, and deterministic 80/20 split."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Any
import numpy as np
import pandas as pd


@dataclass
class RollcallDataset:
    chamber: str
    congress: int
    seed: int
    I: int
    J: int
    n_obs: int
    n_train: int
    n_test: int
    icpsr_ids: np.ndarray        # (I,) int64 sorted ascending
    rollnumbers: np.ndarray      # (J,) int64 sorted ascending
    y_full: np.ndarray           # (I, J) int8: 1=Yea, 0=Nay, -1=missing
    train_mask: np.ndarray       # (I, J) bool
    test_mask: np.ndarray        # (I, J) bool
    s_train_mat: np.ndarray      # (I, J) float64: +1/-1 on train, 0 elsewhere
    y_train_mat: np.ndarray      # (I, J) float64: 1/0 on train, 0 elsewhere
    train_i: np.ndarray          # (n_train,) int32
    train_j: np.ndarray          # (n_train,) int32
    train_y: np.ndarray          # (n_train,) int8
    train_s: np.ndarray          # (n_train,) float64
    test_i: np.ndarray           # (n_test,) int32
    test_j: np.ndarray           # (n_test,) int32
    test_y: np.ndarray           # (n_test,) int8
    dw_prob_cast_test: np.ndarray   # (n_test,) float64 in [0, 1] (raw Voteview prob / 100)
    dw_n_zero_cast_test: int
    dw_n_hundred_cast_test: int
    filter_stats: Dict[str, Any]


def load_rollcall_dataset(
    chamber: str,
    data_dir: Path | str = Path("/home/dev/pro_efp/data/rollcall"),
    seed: int = 0,
    min_minority_share: float = 0.025,
    min_legis_votes: int = 20,
    train_frac: float = 0.8,
) -> RollcallDataset:
    """Load 106th Congress Senate or House votes from Voteview CSVs, apply spec filters, and split."""
    ch_norm = chamber.strip().capitalize()
    if ch_norm not in ("Senate", "House"):
        raise ValueError(f"Unsupported chamber={chamber!r}; expected 'Senate' or 'House'.")
    prefix = "S106" if ch_norm == "Senate" else "H106"
    data_path = Path(data_dir)
    votes_csv = data_path / f"{prefix}_votes.csv"
    members_csv = data_path / f"{prefix}_members.csv"
    if not votes_csv.exists():
        raise FileNotFoundError(f"Missing votes CSV: {votes_csv}")
    if not members_csv.exists():
        raise FileNotFoundError(f"Missing members CSV: {members_csv}")

    df = pd.read_csv(votes_csv)
    mem = pd.read_csv(members_csv)

    # Exclude President (icpsr=99909, chamber=='President' in Voteview members table)
    valid_icpsr = set(mem.loc[(mem["congress"] == 106) & (mem["chamber"] == ch_norm), "icpsr"].astype(int))
    df = df[
        (df["congress"] == 106)
        & (df["chamber"] == ch_norm)
        & (df["icpsr"].isin(valid_icpsr))
    ].copy()

    # Check uniqueness of (icpsr, rollnumber)
    if df.duplicated(["icpsr", "rollnumber"]).any():
        raise RuntimeError(f"Duplicate (icpsr, rollnumber) rows in {votes_csv}")

    # Coding: 1..3 => Yea (1), 4..6 => Nay (0), 0 and 7..9 => missing
    cast = df["cast_code"].to_numpy()
    y_code = np.where((cast >= 1) & (cast <= 3), 1, np.where((cast >= 4) & (cast <= 6), 0, -1))
    df["y"] = y_code
    obs = df[df["y"] >= 0].copy()

    raw_I = int(obs["icpsr"].nunique())
    raw_J = int(obs["rollnumber"].nunique())
    raw_votes = int(len(obs))

    # Non-unanimous count for comparison against Clinton, Jackman & Rivers (2004)
    rc_stats = obs.groupby("rollnumber")["y"].agg(["count", "sum"])
    rc_stats["min_share"] = np.minimum(rc_stats["sum"], rc_stats["count"] - rc_stats["sum"]) / rc_stats["count"]
    non_unan = rc_stats[rc_stats["min_share"] > 0.0]

    # Filter 1: drop roll calls with minority share < 2.5%
    keep_rc = rc_stats.index[rc_stats["min_share"] >= min_minority_share]
    obs1 = obs[obs["rollnumber"].isin(keep_rc)].copy()

    # Filter 2: drop legislators with fewer than 20 votes
    leg_counts = obs1.groupby("icpsr")["y"].count()
    keep_leg = leg_counts.index[leg_counts >= min_legis_votes]
    obs2 = obs1[obs1["icpsr"].isin(keep_leg)].copy()

    icpsr_ids = np.sort(obs2["icpsr"].unique().astype(np.int64))
    rollnumbers = np.sort(obs2["rollnumber"].unique().astype(np.int64))
    I = int(len(icpsr_ids))
    J = int(len(rollnumbers))

    leg_to_idx = {int(v): idx for idx, v in enumerate(icpsr_ids)}
    rc_to_idx = {int(v): idx for idx, v in enumerate(rollnumbers)}

    obs2["i"] = obs2["icpsr"].map(leg_to_idx).astype(np.int32)
    obs2["j"] = obs2["rollnumber"].map(rc_to_idx).astype(np.int32)
    obs2 = obs2.sort_values(["i", "j"]).reset_index(drop=True)

    obs_i = obs2["i"].to_numpy(dtype=np.int32)
    obs_j = obs2["j"].to_numpy(dtype=np.int32)
    obs_y = obs2["y"].to_numpy(dtype=np.int8)
    obs_prob_raw = obs2["prob"].to_numpy(dtype=np.float64)
    if np.any(np.isnan(obs_prob_raw)):
        raise RuntimeError(f"Found {int(np.isnan(obs_prob_raw).sum())} missing DW-NOMINATE prob entries after filtering.")
    # Voteview prob is percentage in [0, 100]; convert to [0, 1]
    if np.max(obs_prob_raw) > 1.0:
        obs_prob = obs_prob_raw / 100.0
    else:
        obs_prob = obs_prob_raw.copy()

    y_full = np.full((I, J), -1, dtype=np.int8)
    y_full[obs_i, obs_j] = obs_y

    # Deterministic 80/20 uniform draw over observed pairs (i, j)
    n_obs = int(len(obs_i))
    rng = np.random.default_rng(int(seed))
    perm = rng.permutation(n_obs)
    n_train = int(round(train_frac * n_obs))
    train_pos = np.sort(perm[:n_train])
    test_pos = np.sort(perm[n_train:])

    train_i = obs_i[train_pos]
    train_j = obs_j[train_pos]
    train_y = obs_y[train_pos]
    train_s = (2.0 * train_y.astype(np.float64) - 1.0)

    test_i = obs_i[test_pos]
    test_j = obs_j[test_pos]
    test_y = obs_y[test_pos]
    dw_prob_cast_test = obs_prob[test_pos]
    dw_raw_test = obs_prob_raw[test_pos]

    train_mask = np.zeros((I, J), dtype=bool)
    train_mask[train_i, train_j] = True
    test_mask = np.zeros((I, J), dtype=bool)
    test_mask[test_i, test_j] = True
    assert not np.any(train_mask & test_mask)

    # Sanity checks: every legislator and roll call has training votes
    min_tr_leg = int(train_mask.sum(axis=1).min())
    min_tr_rc = int(train_mask.sum(axis=0).min())
    if min_tr_leg < 1 or min_tr_rc < 1:
        raise RuntimeError(f"Degenerate split: min_tr_leg={min_tr_leg}, min_tr_rc={min_tr_rc}")

    # Check if any roll call became unanimous in training
    tr_yea_rc = np.where(train_mask, y_full == 1, False).sum(axis=0)
    tr_cnt_rc = train_mask.sum(axis=0)
    n_unan_train = int(np.sum((tr_yea_rc == 0) | (tr_yea_rc == tr_cnt_rc)))

    s_train_mat = np.zeros((I, J), dtype=np.float64)
    s_train_mat[train_i, train_j] = train_s
    y_train_mat = np.zeros((I, J), dtype=np.float64)
    y_train_mat[train_i, train_j] = train_y.astype(np.float64)

    filter_stats = {
        "raw_I": raw_I,
        "raw_J": raw_J,
        "raw_votes": raw_votes,
        "non_unanimous_J": int(len(non_unan)),
        "non_unanimous_votes": int(non_unan["count"].sum()),
        "after_lopsided_I": int(obs1["icpsr"].nunique()),
        "after_lopsided_J": int(obs1["rollnumber"].nunique()),
        "after_lopsided_votes": int(len(obs1)),
        "final_I": I,
        "final_J": J,
        "final_votes": n_obs,
        "n_params_1d": I + 2 * J,
        "n_train": n_train,
        "n_test": int(len(test_i)),
        "min_train_votes_per_leg": min_tr_leg,
        "min_train_votes_per_rc": min_tr_rc,
        "n_unanimous_rc_in_train": n_unan_train,
        "train_yea_rate": float(np.mean(train_y)),
        "test_yea_rate": float(np.mean(test_y)),
        "dw_n_zero_cast_test": int(np.sum(dw_raw_test == 0.0)),
        "dw_n_hundred_cast_test": int(np.sum(dw_raw_test == 100.0)),
    }

    return RollcallDataset(
        chamber=ch_norm,
        congress=106,
        seed=int(seed),
        I=I,
        J=J,
        n_obs=n_obs,
        n_train=n_train,
        n_test=int(len(test_i)),
        icpsr_ids=icpsr_ids,
        rollnumbers=rollnumbers,
        y_full=y_full,
        train_mask=train_mask,
        test_mask=test_mask,
        s_train_mat=s_train_mat,
        y_train_mat=y_train_mat,
        train_i=train_i,
        train_j=train_j,
        train_y=train_y,
        train_s=train_s,
        test_i=test_i,
        test_j=test_j,
        test_y=test_y,
        dw_prob_cast_test=dw_prob_cast_test,
        dw_n_zero_cast_test=int(np.sum(dw_raw_test == 0.0)),
        dw_n_hundred_cast_test=int(np.sum(dw_raw_test == 100.0)),
        filter_stats=filter_stats,
    )


def write_train_matrix_csv(ds: RollcallDataset, csv_path: Path | str) -> Path:
    """Write the (I, J) training matrix CSV with 1, 0, and NA (for both missing and test votes)."""
    path = Path(csv_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Build integer DataFrame with NA outside train_mask
    mat = np.full((ds.I, ds.J), np.nan, dtype=np.float64)
    mat[ds.train_i, ds.train_j] = ds.train_y.astype(np.float64)
    df = pd.DataFrame(
        mat,
        index=[f"L_{int(x)}" for x in ds.icpsr_ids],
        columns=[f"V_{int(r)}" for r in ds.rollnumbers],
    )
    df.to_csv(path, na_rep="NA", float_format="%.0f")
    return path
