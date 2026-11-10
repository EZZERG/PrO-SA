"""MILE Leukemia (GSE13159 Stage I & GSE13164 Stage II) cohort construction,
platform probe mapping, fold isolation, and preprocessing (MILE_leukemia_experiment.md).
"""

from __future__ import annotations

import gzip
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.stats import rankdata

from pro_efp.data import DATA_DIR

MILE_RAW_DIR = DATA_DIR / "mile_raw"
MILE_PROCESSED_DIR = DATA_DIR / "mile_processed"

C13_LABEL_STR = "leukemia class: AML with normal karyotype + other abnormalities"
C14_LABEL_STR = "leukemia class: AML complex aberrant karyotype"

SPLIT_SEED = 2026
FIT_SEEDS = (11, 29, 47)
NUM_FOLDS = 5
PILOT_NUM_PROBES = 2000
SPARSITY_GUESS_P0 = 10
DEFAULT_LAM_COEF = 10.0


def _parse_gpl_controls_and_ids(gpl_path: Path) -> Tuple[List[str], set[str], Dict[str, int]]:
    """Parse a GEO platform table and return (all_ids, control_ids_set, id_counts)."""
    all_ids: List[str] = []
    control_ids: set[str] = set()
    id_counts: Dict[str, int] = {}
    in_table = False
    header: Optional[List[str]] = None

    with open(gpl_path, "r", encoding="utf-8", errors="replace") as f:
        for raw_line in f:
            line = raw_line.rstrip("\r\n")
            if line == "!platform_table_begin":
                in_table = True
                continue
            if line == "!platform_table_end":
                break
            if not in_table or not line or line.startswith("#"):
                continue
            parts = line.split("\t")
            if header is None:
                header = parts
                continue
            pid = parts[0].strip()
            spot_id = parts[2].strip() if len(parts) > 2 else ""
            all_ids.append(pid)
            id_counts[pid] = id_counts.get(pid, 0) + 1
            if pid.startswith("AFFX-") or ("control" in spot_id.lower()):
                control_ids.add(pid)
    return all_ids, control_ids, id_counts


def _extract_c13_c14_from_series_matrix(gz_path: Path, out_npz_path: Path) -> Dict[str, np.ndarray]:
    """Extract C13 (0) and C14 (1) samples from a GEO Series Matrix .txt.gz file."""
    with gzip.open(gz_path, "rt", encoding="utf-8", errors="replace") as f:
        meta: Dict[str, List[List[str]]] = {}
        header_gsm: Optional[List[str]] = None
        for raw_line in f:
            line = raw_line.rstrip("\r\n")
            if line.startswith("!Sample_"):
                parts = line.split("\t")
                meta.setdefault(parts[0], []).append([p.strip('"') for p in parts[1:]])
            elif line.startswith('"ID_REF"'):
                header_gsm = [p.strip('"') for p in line.split("\t")[1:]]
                break

        if header_gsm is None:
            raise ValueError(f"Could not find ID_REF header in {gz_path}")

        cls_row: Optional[List[str]] = None
        sample_type_row: Optional[List[str]] = None
        for row in meta.get("!Sample_characteristics_ch1", []):
            if any(x.startswith("leukemia class:") for x in row):
                cls_row = row
            elif any(x.startswith("sample type:") for x in row):
                sample_type_row = row

        if cls_row is None:
            raise ValueError(f"Could not find 'leukemia class' characteristic in {gz_path}")

        titles = meta["!Sample_title"][0]
        gsms = meta["!Sample_geo_accession"][0]
        if gsms != header_gsm:
            raise ValueError(f"GSM header mismatch in {gz_path}")

        keep_idx = [i for i, c in enumerate(cls_row) if c in (C13_LABEL_STR, C14_LABEL_STR)]
        keep_gsms = [gsms[i] for i in keep_idx]
        keep_titles = [titles[i] for i in keep_idx]
        keep_labels = [1 if cls_row[i] == C14_LABEL_STR else 0 for i in keep_idx]
        keep_stypes = [
            sample_type_row[i] if sample_type_row is not None else "" for i in keep_idx
        ]

        probe_ids: List[str] = []
        data_rows: List[List[float]] = []
        for raw_line in f:
            line = raw_line.rstrip("\r\n")
            if not line or line.startswith("!series_matrix_table_end"):
                continue
            parts = line.split("\t")
            pid = parts[0].strip('"')
            probe_ids.append(pid)
            vals = [
                float(parts[i + 1])
                if parts[i + 1] not in ("", "null", "NA", '""')
                else float("nan")
                for i in keep_idx
            ]
            data_rows.append(vals)

    X = np.asarray(data_rows, dtype=np.float64).T  # (n_samples, n_probes)
    out_npz_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "gsms": np.asarray(keep_gsms),
        "titles": np.asarray(keep_titles),
        "labels": np.asarray(keep_labels, dtype=np.int64),
        "sample_types": np.asarray(keep_stypes),
        "probe_ids": np.asarray(probe_ids),
        "X": X,
    }
    np.savez(out_npz_path, **payload)
    return payload


def load_raw_mile_cohort(stage: int, raw_dir: Path = MILE_RAW_DIR) -> Dict[str, Any]:
    """Load Stage 1 (GSE13159) or Stage 2 (GSE13164) C13/C14 cohort, collapsing any
    same-platform patient replicates by per-probe median.
    """
    if stage == 1:
        npz_path = raw_dir / "stage1_c13_c14.npz"
        gz_path = raw_dir / "GSE13159_series_matrix.txt.gz"
        gpl_path = raw_dir / "GPL570_slim.txt"
        published_c13, published_c14 = 351, 48
    elif stage == 2:
        npz_path = raw_dir / "stage2_c13_c14.npz"
        gz_path = raw_dir / "GSE13164_series_matrix.txt.gz"
        gpl_path = raw_dir / "GPL7473.txt"
        published_c13, published_c14 = 160, 24
    else:
        raise ValueError(f"stage must be 1 or 2, got {stage}")

    if not npz_path.exists():
        if not gz_path.exists():
            raise FileNotFoundError(f"Missing {npz_path} and {gz_path}")
        _extract_c13_c14_from_series_matrix(gz_path, npz_path)

    with np.load(npz_path, allow_pickle=False) as f:
        gsms = f["gsms"].astype(str)
        titles = f["titles"].astype(str)
        labels = f["labels"].astype(np.int64)
        sample_types = f["sample_types"].astype(str)
        probe_ids = f["probe_ids"].astype(str)
        X = f["X"].astype(np.float64)

    # Extract patient ID from title (e.g. "MILES stage 1 data N1_0894" -> "N1_0894")
    patient_ids = np.array([t.split()[-1] if t.strip() else g for t, g in zip(titles, gsms)])

    # Check and collapse any technical replicates per patient ID by per-probe median
    unique_pids, inv_idx, counts = np.unique(patient_ids, return_inverse=True, return_counts=True)
    n_replicates_collapsed = int(len(patient_ids) - len(unique_pids))
    if n_replicates_collapsed > 0:
        # Preserve original first-appearance order
        first_indices = sorted(
            [int(np.where(patient_ids == pid)[0][0]) for pid in unique_pids]
        )
        ordered_pids = [patient_ids[idx] for idx in first_indices]
        X_collapsed = np.empty((len(ordered_pids), X.shape[1]), dtype=np.float64)
        gsms_collapsed = []
        titles_collapsed = []
        labels_collapsed = []
        stypes_collapsed = []
        for out_i, pid in enumerate(ordered_pids):
            m = patient_ids == pid
            X_collapsed[out_i] = np.nanmedian(X[m], axis=0)
            gsms_collapsed.append(";".join(gsms[m]))
            titles_collapsed.append(titles[m][0])
            lbls = np.unique(labels[m])
            if len(lbls) != 1:
                raise ValueError(f"Discordant labels for replicate patient {pid}: {lbls}")
            labels_collapsed.append(int(lbls[0]))
            stypes_collapsed.append(sample_types[m][0])
        X = X_collapsed
        patient_ids = np.asarray(ordered_pids)
        gsms = np.asarray(gsms_collapsed)
        titles = np.asarray(titles_collapsed)
        labels = np.asarray(labels_collapsed, dtype=np.int64)
        sample_types = np.asarray(stypes_collapsed)

    if gpl_path.exists():
        _, control_ids, id_counts = _parse_gpl_controls_and_ids(gpl_path)
    else:
        control_ids = {p for p in probe_ids if p.startswith("AFFX-")}
        id_counts = {p: 1 for p in probe_ids}

    is_control = np.array([p in control_ids or p.startswith("AFFX-") for p in probe_ids], dtype=bool)
    is_all_nan = np.all(np.isnan(X), axis=0)

    c13_count = int(np.sum(labels == 0))
    c14_count = int(np.sum(labels == 1))
    reconciliation = {
        "stage": stage,
        "geo_accession": "GSE13159" if stage == 1 else "GSE13164",
        "platform_id": "GPL570" if stage == 1 else "GPL7473",
        "published_c13": published_c13,
        "published_c14": published_c14,
        "downloaded_c13": c13_count,
        "downloaded_c14": c14_count,
        "total_patients": int(len(labels)),
        "counts_match_published": (c13_count == published_c13 and c14_count == published_c14),
        "technical_replicates_collapsed": n_replicates_collapsed,
        "total_platform_rows": int(len(probe_ids)),
        "all_missing_spike_in_controls": int(np.sum(is_all_nan)),
        "non_missing_deposited_rows": int(np.sum(~is_all_nan)),
        "endogenous_affx_controls_with_values": int(np.sum(is_control & ~is_all_nan)),
        "total_platform_controls_removed": int(np.sum(is_control)),
        "eligible_biological_probes": int(np.sum(~is_control & ~is_all_nan)),
        "replicate_probe_ids_on_platform": int(sum(1 for v in id_counts.values() if v > 1)),
    }

    return {
        "stage": stage,
        "gsms": gsms,
        "patient_ids": patient_ids,
        "titles": titles,
        "labels": labels,
        "sample_types": sample_types,
        "probe_ids": probe_ids,
        "is_control": is_control,
        "X": X,
        "reconciliation": reconciliation,
    }


def make_stratified_folds(
    labels: np.ndarray,
    gsms: np.ndarray,
    num_folds: int = NUM_FOLDS,
    split_seed: int = SPLIT_SEED,
) -> np.ndarray:
    """Assign each patient to a fixed subtype-stratified fold in {0, ..., num_folds - 1}."""
    labels_arr = np.asarray(labels, dtype=np.int64)
    gsms_arr = np.asarray(gsms, dtype=str)
    n = len(labels_arr)
    fold_ids = np.full(n, -1, dtype=np.int64)
    rng = np.random.default_rng(int(split_seed))

    for cls_val in (0, 1):
        cls_indices = np.where(labels_arr == cls_val)[0]
        # Sort by GSM accession first for deterministic ordering independent of file order
        cls_indices = cls_indices[np.argsort(gsms_arr[cls_indices])]
        perm = rng.permutation(len(cls_indices))
        shuffled_indices = cls_indices[perm]
        for rank_idx, sample_idx in enumerate(shuffled_indices):
            fold_ids[sample_idx] = rank_idx % num_folds

    assert np.all(fold_ids >= 0)
    return fold_ids


def fit_and_apply_fold_preprocessor(
    X_train_raw: np.ndarray,
    X_eval_raw: np.ndarray,
    probe_ids: np.ndarray,
    is_control: np.ndarray,
    top_k_variance: Optional[int] = None,
) -> Dict[str, Any]:
    """Fit probe filtering, median imputation, optional pre-standardization variance ranking,
    and mean/SD standardization strictly on X_train_raw, and apply to X_eval_raw.
    """
    X_tr = np.asarray(X_train_raw, dtype=np.float64)
    X_ev = np.asarray(X_eval_raw, dtype=np.float64)
    pids = np.asarray(probe_ids, dtype=str)
    ctrl = np.asarray(is_control, dtype=bool)

    # 1. Remove platform controls and all-missing probes on training data
    not_ctrl = ~ctrl
    not_all_nan = ~np.all(np.isnan(X_tr), axis=0)
    keep_mask_1 = not_ctrl & not_all_nan
    idx_1 = np.where(keep_mask_1)[0]

    X_tr_1 = X_tr[:, idx_1]
    X_ev_1 = X_ev[:, idx_1]
    pids_1 = pids[idx_1]

    # 2. Median-impute missing values from training data
    train_medians_1 = np.nanmedian(X_tr_1, axis=0)
    nan_tr = np.isnan(X_tr_1)
    if np.any(nan_tr):
        X_tr_1 = np.where(nan_tr, train_medians_1[None, :], X_tr_1)
    nan_ev = np.isnan(X_ev_1)
    if np.any(nan_ev):
        X_ev_1 = np.where(nan_ev, train_medians_1[None, :], X_ev_1)

    # 3. Remove constant probes on training data (std == 0 before standardization)
    train_var_1 = np.var(X_tr_1, axis=0, ddof=0)
    non_const_mask = train_var_1 > 0.0
    idx_2 = np.where(non_const_mask)[0]

    X_tr_2 = X_tr_1[:, idx_2]
    X_ev_2 = X_ev_1[:, idx_2]
    pids_2 = pids_1[idx_2]
    train_medians_2 = train_medians_1[idx_2]
    train_var_2 = train_var_1[idx_2]

    # 4. Optional pilot variance filter: top_k_variance largest training-fold variance BEFORE standardization
    if top_k_variance is not None and top_k_variance < len(pids_2):
        # Sort by (-variance, probe_id) for deterministic tie-breaking
        order = np.lexsort((pids_2, -train_var_2))[: int(top_k_variance)]
        X_tr_2 = X_tr_2[:, order]
        X_ev_2 = X_ev_2[:, order]
        pids_2 = pids_2[order]
        train_medians_2 = train_medians_2[order]
        train_var_2 = train_var_2[order]

    # 5. Standardize using training means and standard deviations
    train_mean = np.mean(X_tr_2, axis=0)
    train_std = np.sqrt(train_var_2)
    X_tr_std = (X_tr_2 - train_mean[None, :]) / train_std[None, :]
    X_ev_std = (X_ev_2 - train_mean[None, :]) / train_std[None, :]

    return {
        "X_train": X_tr_std,
        "X_eval": X_ev_std,
        "feature_ids": pids_2,
        "train_medians": train_medians_2,
        "train_mean": train_mean,
        "train_std": train_std,
        "train_var_pre_std": train_var_2,
        "n_controls_removed": int(np.sum(ctrl)),
        "n_all_missing_non_ctrl_removed": int(np.sum(not_ctrl & ~not_all_nan)),
        "n_constant_removed": int(np.sum(~non_const_mask)),
        "n_retained_probes": int(len(pids_2)),
    }


def compute_tau0(n: int, p: int, y_train: np.ndarray, p0: int = SPARSITY_GUESS_P0) -> float:
    """Compute regularized horseshoe global scale tau_0 (Piironen & Vehtari 2017):
    tau_0 = (p0 / (p - p0)) / sqrt(n * y_bar * (1 - y_bar)).
    """
    if p <= p0:
        raise ValueError(f"Number of probes p={p} must exceed p0={p0}")
    y_bar = float(np.mean(y_train))
    return float((float(p0) / float(p - p0)) / math.sqrt(float(n) * y_bar * (1.0 - y_bar)))


def prepare_stage1_fold(
    fold: int,
    mode: str = "full",
    split_seed: int = SPLIT_SEED,
    raw_dir: Path = MILE_RAW_DIR,
) -> Dict[str, Any]:
    """Prepare a single Stage I fold ('full' whole-genome or 'pilot' top-2000 variance)."""
    if fold < 0 or fold >= NUM_FOLDS:
        raise ValueError(f"fold must be in 0..{NUM_FOLDS-1}, got {fold}")
    if mode not in ("full", "pilot"):
        raise ValueError(f"mode must be 'full' or 'pilot', got {mode}")

    cohort = load_raw_mile_cohort(stage=1, raw_dir=raw_dir)
    fold_ids = make_stratified_folds(
        cohort["labels"], cohort["gsms"], num_folds=NUM_FOLDS, split_seed=split_seed
    )
    train_mask = fold_ids != fold
    test_mask = fold_ids == fold
    train_idx = np.where(train_mask)[0]
    test_idx = np.where(test_mask)[0]

    top_k = PILOT_NUM_PROBES if mode == "pilot" else None
    prep = fit_and_apply_fold_preprocessor(
        X_train_raw=cohort["X"][train_idx],
        X_eval_raw=cohort["X"][test_idx],
        probe_ids=cohort["probe_ids"],
        is_control=cohort["is_control"],
        top_k_variance=top_k,
    )

    y_train = cohort["labels"][train_idx]
    y_test = cohort["labels"][test_idx]
    n_train = int(len(y_train))
    p_ret = int(prep["n_retained_probes"])
    tau0 = compute_tau0(n=n_train, p=p_ret, y_train=y_train, p0=SPARSITY_GUESS_P0)

    return {
        "analysis": "main_stage1" if mode == "full" else "pilot_stage1",
        "mode": mode,
        "fold": int(fold),
        "split_seed": int(split_seed),
        "n_train": n_train,
        "n_test": int(len(y_test)),
        "p": p_ret,
        "lam_coef": DEFAULT_LAM_COEF,
        "lam": float(DEFAULT_LAM_COEF * math.sqrt(float(n_train))),
        "p0": SPARSITY_GUESS_P0,
        "y_bar_train": float(np.mean(y_train)),
        "tau0": tau0,
        "X_train": prep["X_train"],
        "y_train": y_train,
        "X_test": prep["X_eval"],
        "y_test": y_test,
        "train_idx": train_idx,
        "test_idx": test_idx,
        "train_gsms": cohort["gsms"][train_idx],
        "test_gsms": cohort["gsms"][test_idx],
        "train_patient_ids": cohort["patient_ids"][train_idx],
        "test_patient_ids": cohort["patient_ids"][test_idx],
        "fold_ids_all": fold_ids,
        "feature_ids": prep["feature_ids"],
        "train_medians": prep["train_medians"],
        "train_mean": prep["train_mean"],
        "train_std": prep["train_std"],
        "n_controls_removed": prep["n_controls_removed"],
        "n_all_missing_non_ctrl_removed": prep["n_all_missing_non_ctrl_removed"],
        "n_constant_removed": prep["n_constant_removed"],
        "reconciliation": cohort["reconciliation"],
    }


def prepare_stage1_inner_split(
    fold: int,
    mode: str = "pilot",
    split_seed: int = SPLIT_SEED,
    raw_dir: Path = MILE_RAW_DIR,
) -> Dict[str, Any]:
    """Prepare an 80/20 stratified inner train/validation split strictly inside a Stage I training fold
    for tuning kernel/solver hyperparameters without touching held-out fold patients.
    """
    cohort = load_raw_mile_cohort(stage=1, raw_dir=raw_dir)
    fold_ids = make_stratified_folds(
        cohort["labels"], cohort["gsms"], num_folds=NUM_FOLDS, split_seed=split_seed
    )
    outer_train_idx = np.where(fold_ids != fold)[0]
    outer_train_labels = cohort["labels"][outer_train_idx]
    outer_train_gsms = cohort["gsms"][outer_train_idx]

    inner_folds = make_stratified_folds(
        outer_train_labels, outer_train_gsms, num_folds=5, split_seed=split_seed + 100 + fold
    )
    in_tr_sub = np.where(inner_folds != 0)[0]
    in_va_sub = np.where(inner_folds == 0)[0]
    inner_train_idx = outer_train_idx[in_tr_sub]
    inner_val_idx = outer_train_idx[in_va_sub]

    top_k = PILOT_NUM_PROBES if mode == "pilot" else None
    prep = fit_and_apply_fold_preprocessor(
        X_train_raw=cohort["X"][inner_train_idx],
        X_eval_raw=cohort["X"][inner_val_idx],
        probe_ids=cohort["probe_ids"],
        is_control=cohort["is_control"],
        top_k_variance=top_k,
    )
    y_in_tr = cohort["labels"][inner_train_idx]
    y_in_va = cohort["labels"][inner_val_idx]
    n_in_tr = int(len(y_in_tr))
    p_ret = int(prep["n_retained_probes"])
    tau0 = compute_tau0(n=n_in_tr, p=p_ret, y_train=y_in_tr, p0=SPARSITY_GUESS_P0)

    return {
        "analysis": f"inner_tuning_{mode}",
        "mode": mode,
        "fold": int(fold),
        "n_train": n_in_tr,
        "n_test": int(len(y_in_va)),
        "p": p_ret,
        "lam_coef": DEFAULT_LAM_COEF,
        "lam": float(DEFAULT_LAM_COEF * math.sqrt(float(n_in_tr))),
        "p0": SPARSITY_GUESS_P0,
        "y_bar_train": float(np.mean(y_in_tr)),
        "tau0": tau0,
        "X_train": prep["X_train"],
        "y_train": y_in_tr,
        "X_test": prep["X_eval"],
        "y_test": y_in_va,
        "train_gsms": cohort["gsms"][inner_train_idx],
        "test_gsms": cohort["gsms"][inner_val_idx],
        "train_patient_ids": cohort["patient_ids"][inner_train_idx],
        "test_patient_ids": cohort["patient_ids"][inner_val_idx],
        "feature_ids": prep["feature_ids"],
    }


def _within_array_percentile_ranks(X: np.ndarray) -> np.ndarray:
    """Compute within-array percentile ranks in (0, 1] across probes for each patient row."""
    X_arr = np.asarray(X, dtype=np.float64)
    out = np.empty_like(X_arr, dtype=np.float64)
    for i in range(X_arr.shape[0]):
        row = X_arr[i]
        valid = ~np.isnan(row)
        n_val = int(np.sum(valid))
        if n_val == 0:
            out[i] = np.nan
        else:
            ranks = rankdata(row[valid], method="average") / float(n_val)
            out_row = np.full_like(row, np.nan)
            out_row[valid] = ranks
            out[i] = out_row
    return out


def _collapse_replicate_probes_within_array(
    X: np.ndarray, probe_ids: np.ndarray, target_panel_ids: List[str]
) -> Tuple[np.ndarray, int]:
    """Map and collapse replicate probe designs by within-array median in exact target_panel_ids order."""
    pids = np.asarray(probe_ids, dtype=str)
    id_to_cols: Dict[str, List[int]] = {}
    for col_idx, pid in enumerate(pids):
        id_to_cols.setdefault(pid, []).append(col_idx)

    X_out = np.empty((X.shape[0], len(target_panel_ids)), dtype=np.float64)
    n_collapsed_replicates = 0
    for j, t_pid in enumerate(target_panel_ids):
        cols = id_to_cols[t_pid]
        if len(cols) == 1:
            X_out[:, j] = X[:, cols[0]]
        else:
            n_collapsed_replicates += len(cols) - 1
            X_out[:, j] = np.nanmedian(X[:, cols], axis=1)
    return X_out, n_collapsed_replicates


def prepare_stage2_shared_panel(raw_dir: Path = MILE_RAW_DIR) -> Dict[str, Any]:
    """Build and freeze the cross-platform probe map between GPL570 (Stage I) and GPL7473 (Stage II),
    apply within-array percentile ranks on the shared panel, and impute + standardize using Stage I only.
    """
    c1 = load_raw_mile_cohort(stage=1, raw_dir=raw_dir)
    c2 = load_raw_mile_cohort(stage=2, raw_dir=raw_dir)

    p1_bio = [p for p, ctrl in zip(c1["probe_ids"], c1["is_control"]) if not ctrl]
    p2_bio = [p for p, ctrl in zip(c2["probe_ids"], c2["is_control"]) if not ctrl]
    p1_set = set(p1_bio)

    # Preserve GPL7473 order of distinct non-control probes present on both platforms
    seen = set()
    shared_panel_ids: List[str] = []
    unmatched_stage2_bio: List[str] = []
    for p in p2_bio:
        if p in seen:
            continue
        seen.add(p)
        if p in p1_set:
            shared_panel_ids.append(p)
        else:
            unmatched_stage2_bio.append(p)

    X1_panel, n_rep_1 = _collapse_replicate_probes_within_array(
        c1["X"], c1["probe_ids"], shared_panel_ids
    )
    X2_panel, n_rep_2 = _collapse_replicate_probes_within_array(
        c2["X"], c2["probe_ids"], shared_panel_ids
    )

    # Prespecified cross-platform transform: within-array percentile ranks on shared panel
    X1_ranks = _within_array_percentile_ranks(X1_panel)
    X2_ranks = _within_array_percentile_ranks(X2_panel)

    # Impute and standardize using Stage I only
    s1_medians = np.nanmedian(X1_ranks, axis=0)
    if np.any(np.isnan(X1_ranks)):
        X1_ranks = np.where(np.isnan(X1_ranks), s1_medians[None, :], X1_ranks)
    if np.any(np.isnan(X2_ranks)):
        X2_ranks = np.where(np.isnan(X2_ranks), s1_medians[None, :], X2_ranks)

    s1_var = np.var(X1_ranks, axis=0, ddof=0)
    non_const = s1_var > 0.0
    if not np.all(non_const):
        keep = np.where(non_const)[0]
        X1_ranks = X1_ranks[:, keep]
        X2_ranks = X2_ranks[:, keep]
        shared_panel_ids = [shared_panel_ids[i] for i in keep]
        s1_medians = s1_medians[keep]
        s1_var = s1_var[keep]

    s1_mean = np.mean(X1_ranks, axis=0)
    s1_std = np.sqrt(s1_var)
    X1_std = (X1_ranks - s1_mean[None, :]) / s1_std[None, :]
    X2_std = (X2_ranks - s1_mean[None, :]) / s1_std[None, :]

    y1 = c1["labels"]
    y2 = c2["labels"]
    n_train = int(len(y1))
    p_shared = int(len(shared_panel_ids))
    tau0 = compute_tau0(n=n_train, p=p_shared, y_train=y1, p0=SPARSITY_GUESS_P0)

    panel_map_info = {
        "gpl7473_total_rows": int(len(c2["probe_ids"])),
        "gpl7473_control_rows_excluded": int(np.sum(c2["is_control"])),
        "gpl7473_non_control_distinct_probes": int(len(seen)),
        "unmatched_in_gpl570": unmatched_stage2_bio,
        "stage1_collapsed_replicates": n_rep_1,
        "stage2_collapsed_replicates": n_rep_2,
        "constant_probes_excluded": int(np.sum(~non_const)),
        "final_shared_panel_size": p_shared,
        "cross_platform_transform": "within_array_percentile_rank_then_stage1_standardize",
    }

    return {
        "analysis": "secondary_stage2",
        "mode": "stage2_panel",
        "fold": -1,
        "n_train": n_train,
        "n_test": int(len(y2)),
        "p": p_shared,
        "lam_coef": DEFAULT_LAM_COEF,
        "lam": float(DEFAULT_LAM_COEF * math.sqrt(float(n_train))),
        "p0": SPARSITY_GUESS_P0,
        "y_bar_train": float(np.mean(y1)),
        "tau0": tau0,
        "X_train": X1_std,
        "y_train": y1,
        "X_test": X2_std,
        "y_test": y2,
        "train_gsms": c1["gsms"],
        "test_gsms": c2["gsms"],
        "train_patient_ids": c1["patient_ids"],
        "test_patient_ids": c2["patient_ids"],
        "feature_ids": np.asarray(shared_panel_ids, dtype=str),
        "train_medians": s1_medians,
        "train_mean": s1_mean,
        "train_std": s1_std,
        "panel_map_info": panel_map_info,
        "stage1_reconciliation": c1["reconciliation"],
        "stage2_reconciliation": c2["reconciliation"],
    }


def save_mile_preprocessing_manifest(out_dir: Path = MILE_PROCESSED_DIR) -> Dict[str, Any]:
    """Save sample IDs, fold assignments, feature IDs, probe map, and preprocessing parameters."""
    out_dir.mkdir(parents=True, exist_ok=True)
    c1 = load_raw_mile_cohort(stage=1)
    fold_ids = make_stratified_folds(c1["labels"], c1["gsms"])
    s2 = prepare_stage2_shared_panel()

    fold_summaries = []
    for k in range(NUM_FOLDS):
        f_full = prepare_stage1_fold(k, mode="full")
        f_pilot = prepare_stage1_fold(k, mode="pilot")
        fold_summaries.append(
            {
                "fold": k,
                "n_train": f_full["n_train"],
                "n_test": f_full["n_test"],
                "train_c13": int(np.sum(f_full["y_train"] == 0)),
                "train_c14": int(np.sum(f_full["y_train"] == 1)),
                "test_c13": int(np.sum(f_full["y_test"] == 0)),
                "test_c14": int(np.sum(f_full["y_test"] == 1)),
                "retained_probes_full": f_full["p"],
                "retained_probes_pilot": f_pilot["p"],
                "tau0_full": f_full["tau0"],
                "tau0_pilot": f_pilot["tau0"],
            }
        )
        np.savez_compressed(
            out_dir / f"stage1_fold{k}_preprocessing.npz",
            train_gsms=f_full["train_gsms"],
            test_gsms=f_full["test_gsms"],
            train_patient_ids=f_full["train_patient_ids"],
            test_patient_ids=f_full["test_patient_ids"],
            feature_ids_full=f_full["feature_ids"],
            train_medians_full=f_full["train_medians"],
            train_mean_full=f_full["train_mean"],
            train_std_full=f_full["train_std"],
            feature_ids_pilot=f_pilot["feature_ids"],
            train_medians_pilot=f_pilot["train_medians"],
            train_mean_pilot=f_pilot["train_mean"],
            train_std_pilot=f_pilot["train_std"],
        )

    np.savez_compressed(
        out_dir / "stage2_shared_panel_preprocessing.npz",
        stage1_gsms=s2["train_gsms"],
        stage2_gsms=s2["test_gsms"],
        stage1_patient_ids=s2["train_patient_ids"],
        stage2_patient_ids=s2["test_patient_ids"],
        shared_feature_ids=s2["feature_ids"],
        stage1_medians=s2["train_medians"],
        stage1_mean=s2["train_mean"],
        stage1_std=s2["train_std"],
    )

    manifest = {
        "split_seed": SPLIT_SEED,
        "fit_seeds": list(FIT_SEEDS),
        "num_folds": NUM_FOLDS,
        "stage1_reconciliation": c1["reconciliation"],
        "stage2_reconciliation": s2["stage2_reconciliation"],
        "stage2_panel_map": s2["panel_map_info"],
        "fold_summaries": fold_summaries,
        "stage1_samples": [
            {
                "gsm": str(g),
                "patient_id": str(pid),
                "label": int(lbl),
                "subtype": "C14" if int(lbl) == 1 else "C13",
                "fold": int(fid),
            }
            for g, pid, lbl, fid in zip(c1["gsms"], c1["patient_ids"], c1["labels"], fold_ids)
        ],
        "stage2_samples": [
            {
                "gsm": str(g),
                "patient_id": str(pid),
                "label": int(lbl),
                "subtype": "C14" if int(lbl) == 1 else "C13",
            }
            for g, pid, lbl in zip(s2["test_gsms"], s2["test_patient_ids"], s2["y_test"])
        ],
    }
    manifest_path = out_dir / "mile_cohort_and_folds_manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    return manifest
