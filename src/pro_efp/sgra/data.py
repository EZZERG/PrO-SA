"""EHT 2017 Sgr A* dataset loader and scan-level gain-invariant preprocessing (§3 & Follow-Up v2).

Implements exact preprocessing of the April 7, 2017 (day 097), Low Band (lo),
EHT-HOPS pipeline, lightcurve-normalized Stokes I visibility table from official
EHT release 2022-D02-01.

Legacy reproducibility is preserved by default when `config=None`. Follow-Up v2
data-cleaning, scan-coherent systematic uncertainties, closure-phase error
propagation, and contiguous hold-out splits are gated behind `SgrADataConfig`.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from itertools import combinations
import math
from pathlib import Path
import tarfile
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


REPO_ROOT = Path(__file__).resolve().parents[3]
RAW_EHT_DIR = REPO_ROOT / "data" / "sgra_raw" / "2022-D02-01"
PROCESSED_CACHE_PATH = REPO_ROOT / "data" / "sgra_resolve_097_lo_hops_norm.npz"

SITE_MAP: Dict[str, str] = {
    "AA": "Chile",
    "AP": "Chile",
    "JC": "Hawaii",
    "SM": "Hawaii",
    "AZ": "AZ",
    "LM": "LM",
    "PV": "PV",
    "SP": "SP",
}

DEFAULT_CONTIGUOUS_TEST_SCANS: Tuple[int, ...] = (18, 19, 20, 21, 22, 23, 24, 25)


@dataclass(frozen=True)
class SgrADataConfig:
    """Explicit configuration flags separating legacy behavior from Follow-Up v2 cleanups."""

    drop_az_lm: bool = False
    unit_flux: bool = False
    error_budget: str = "legacy"  # "legacy", "B_std", "B_high", "B_lm_gain"
    sys_frac: float = 0.02
    sys_frac_lm: Optional[float] = None
    sys_ref: Optional[float] = None  # None -> legacy 0.005 * F0
    propagate_scan_sigma_to_cp: bool = False
    split_mode: str = "interleaved"  # "interleaved" or "contiguous"
    contiguous_test_scans: Tuple[int, ...] = DEFAULT_CONTIGUOUS_TEST_SCANS


def make_followup_v2_data_config(
    error_budget: str = "B_std",
    split_mode: str = "interleaved",
    contiguous_test_scans: Tuple[int, ...] = DEFAULT_CONTIGUOUS_TEST_SCANS,
) -> SgrADataConfig:
    """Construct a locked Follow-Up v2 data configuration for a named error budget & split."""
    if split_mode not in ("interleaved", "contiguous"):
        raise ValueError(f"Unknown split_mode: {split_mode}")
    if error_budget == "B_std":
        return SgrADataConfig(
            drop_az_lm=True,
            unit_flux=True,
            error_budget="B_std",
            sys_frac=0.02,
            sys_frac_lm=None,
            sys_ref=0.004,
            propagate_scan_sigma_to_cp=True,
            split_mode=split_mode,
            contiguous_test_scans=contiguous_test_scans,
        )
    if error_budget == "B_high":
        return SgrADataConfig(
            drop_az_lm=True,
            unit_flux=True,
            error_budget="B_high",
            sys_frac=0.05,
            sys_frac_lm=None,
            sys_ref=0.009,
            propagate_scan_sigma_to_cp=True,
            split_mode=split_mode,
            contiguous_test_scans=contiguous_test_scans,
        )
    if error_budget == "B_lm_gain":
        return SgrADataConfig(
            drop_az_lm=True,
            unit_flux=True,
            error_budget="B_lm_gain",
            sys_frac=0.02,
            sys_frac_lm=0.10,
            sys_ref=0.004,
            propagate_scan_sigma_to_cp=True,
            split_mode=split_mode,
            contiguous_test_scans=contiguous_test_scans,
        )
    raise ValueError(f"Unknown Follow-Up v2 error_budget: {error_budget}")


@dataclass(frozen=True)
class SgrADataset:
    """Preprocessed scan-level visibility amplitudes and closure phases for Sgr A*."""

    csv_path: str
    F0: float
    n_scans: int
    n_train: int
    n_test: int

    # Unique baseline coordinates (wavelengths) for train and test splits separately
    uv_uniq_train: np.ndarray        # (n_uniq_train, 2)
    uv_uniq_test: np.ndarray         # (n_uniq_test, 2)

    # Training amplitude observations (n_amp_train,)
    train_amp_uv_idx: np.ndarray     # int64 index into uv_uniq_train
    train_amp_obs: np.ndarray        # float64 fraction of total flux (unit_flux) or legacy norm
    train_amp_sigma: np.ndarray      # float64 total scan-level uncertainty
    train_amp_scan: np.ndarray       # int64 scan_id

    # Training closure-phase observations (n_cp_train,)
    train_cp_idx1: np.ndarray        # int64 index into uv_uniq_train for leg (r, a)
    train_cp_sgn1: np.ndarray        # float64 +1/-1 conjugation sign for leg (r, a)
    train_cp_idx2: np.ndarray        # int64 index into uv_uniq_train for leg (a, b)
    train_cp_sgn2: np.ndarray        # float64 +1/-1 conjugation sign for leg (a, b)
    train_cp_idx3: np.ndarray        # int64 index into uv_uniq_train for leg (b, r)
    train_cp_sgn3: np.ndarray        # float64 +1/-1 conjugation sign for leg (b, r)
    train_cp_psi: np.ndarray         # float64 radians in [-pi, pi]
    train_cp_sigma: np.ndarray       # float64 radians
    train_cp_kappa: np.ndarray       # float64 von Mises concentration <= 400.0
    train_cp_scan: np.ndarray        # int64 scan_id

    # Held-out test amplitude observations (n_amp_test,)
    test_amp_uv_idx: np.ndarray      # int64 index into uv_uniq_test
    test_amp_obs: np.ndarray         # float64
    test_amp_sigma: np.ndarray       # float64
    test_amp_scan: np.ndarray        # int64 scan_id

    # Held-out test closure-phase observations (n_cp_test,)
    test_cp_idx1: np.ndarray         # int64 index into uv_uniq_test
    test_cp_sgn1: np.ndarray         # float64 +1/-1
    test_cp_idx2: np.ndarray         # int64 index into uv_uniq_test
    test_cp_sgn2: np.ndarray         # float64 +1/-1
    test_cp_idx3: np.ndarray         # int64 index into uv_uniq_test
    test_cp_sgn3: np.ndarray         # float64 +1/-1
    test_cp_psi: np.ndarray          # float64 radians
    test_cp_sigma: np.ndarray        # float64 radians
    test_cp_kappa: np.ndarray        # float64 <= 400.0
    test_cp_scan: np.ndarray         # int64 scan_id

    # Extended Follow-Up v2 metadata (optional for backward compatibility with legacy caches)
    unit_flux: bool = False
    error_budget: str = "legacy"
    split_mode: str = "interleaved"
    drop_az_lm: bool = False
    train_amp_sigma_th: Optional[np.ndarray] = None
    test_amp_sigma_th: Optional[np.ndarray] = None
    train_amp_uvdist_gl: Optional[np.ndarray] = None
    test_amp_uvdist_gl: Optional[np.ndarray] = None
    train_amp_is_lm: Optional[np.ndarray] = None
    test_amp_is_lm: Optional[np.ndarray] = None
    train_cp_sig_th_sq: Optional[np.ndarray] = None
    test_cp_sig_th_sq: Optional[np.ndarray] = None
    train_cp_leg_amp: Optional[np.ndarray] = None
    test_cp_leg_amp: Optional[np.ndarray] = None
    train_cp_leg_uvdist_gl: Optional[np.ndarray] = None
    test_cp_leg_uvdist_gl: Optional[np.ndarray] = None
    scan_utc_min: Optional[np.ndarray] = None
    scan_utc_max: Optional[np.ndarray] = None
    sys_frac: float = 0.02
    sys_frac_lm: float = 0.02
    sys_ref: float = 0.0


def locate_sgra_csv(raw_dir: Path = RAW_EHT_DIR) -> Path:
    """Locate the single April 7 (097) LO HOPS lightcurve-normalized StokesI CSV (§3.1)."""
    csv_norm_dir = raw_dir / "csv_norm"
    if not csv_norm_dir.exists():
        tgz = raw_dir / "EHTC_FirstSgrAResults_May2022_csv.tgz"
        if tgz.exists():
            with tarfile.open(tgz, "r:gz") as tar:
                tar.extractall(path=raw_dir)
    matches = sorted(csv_norm_dir.glob("*SGRA*2017_097*lo*hops*StokesI.csv"))
    if len(matches) != 1:
        raise FileNotFoundError(
            f"Expected exactly 1 CSV matching *SGRA*2017_097*lo*hops*StokesI.csv in {csv_norm_dir}, "
            f"found {len(matches)}: {matches}"
        )
    return matches[0]


def _load_raw_dataframe(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(
        csv_path,
        comment="#",
        names=["time", "T1", "T2", "u", "v", "amp", "phase", "sigma"],
    )
    df["T1"] = df["T1"].astype(str).str.strip()
    df["T2"] = df["T2"].astype(str).str.strip()
    u_raw = df["u"].to_numpy(dtype=np.float64)
    v_raw = df["v"].to_numpy(dtype=np.float64)
    if np.max(np.hypot(u_raw, v_raw)) < 1e5:
        u_raw = u_raw * 1e9
        v_raw = v_raw * 1e9
    df["u"] = u_raw
    df["v"] = v_raw
    df["phi"] = np.deg2rad(df["phase"].to_numpy(dtype=np.float64))
    df["amp"] = df["amp"].to_numpy(dtype=np.float64)
    df["sigma"] = df["sigma"].to_numpy(dtype=np.float64)
    return df


def compute_az_lm_gaussian_audit(csv_path: Optional[Path] = None) -> Dict[str, Any]:
    """Phase 0 audit: AZ-LM / 60 uas circular Gaussian ratio on raw CSV and scan-averaged data."""
    if csv_path is None:
        csv_path = locate_sgra_csv()
    df_raw = _load_raw_dataframe(csv_path)

    uas_to_rad = math.pi / (180.0 * 3600.0 * 1e6)
    fwhm_rad = 60.0 * uas_to_rad

    def _ratio_stats(u: np.ndarray, v: np.ndarray, amp: np.ndarray) -> Dict[str, float]:
        uv_sq = u * u + v * v
        g60 = np.exp(-(math.pi ** 2) * (fwhm_rad ** 2) * uv_sq / (4.0 * math.log(2.0)))
        rat = amp / g60
        return {
            "count": int(len(rat)),
            "mean": float(np.mean(rat)),
            "std": float(np.std(rat, ddof=0)),
            "min": float(np.min(rat)),
            "max": float(np.max(rat)),
            "amp_min": float(np.min(amp)),
            "amp_max": float(np.max(amp)),
            "uv_gl_min": float(np.min(np.sqrt(uv_sq)) / 1e9),
            "uv_gl_max": float(np.max(np.sqrt(uv_sq)) / 1e9),
        }

    is_azlm_raw = ((df_raw["T1"] == "AZ") & (df_raw["T2"] == "LM")) | (
        (df_raw["T1"] == "LM") & (df_raw["T2"] == "AZ")
    )
    sub_raw = df_raw.loc[is_azlm_raw]
    raw_stats = _ratio_stats(
        sub_raw["u"].to_numpy(dtype=np.float64),
        sub_raw["v"].to_numpy(dtype=np.float64),
        sub_raw["amp"].to_numpy(dtype=np.float64),
    )

    uvdist = np.hypot(df_raw["u"].to_numpy(), df_raw["v"].to_numpy())
    n_intrasite = int(np.sum(uvdist < 1e8))
    df = df_raw.loc[uvdist >= 1e8].copy()

    utimes = np.sort(df["time"].unique())
    gaps = np.diff(utimes) > (60.0 / 3600.0)
    raw_scan_ids = np.concatenate([[0], np.cumsum(gaps)])
    df["raw_scan"] = df["time"].map(dict(zip(utimes, raw_scan_ids)))
    valid_raw_scans = [
        int(r_s)
        for r_s, g in df.groupby("raw_scan", sort=True)
        if len({SITE_MAP[st] for st in (set(g["T1"]) | set(g["T2"]))}) >= 3
    ]
    raw_to_scan = {r_s: idx for idx, r_s in enumerate(sorted(valid_raw_scans))}
    df = df.loc[df["raw_scan"].isin(raw_to_scan)].copy()
    df["scan_id"] = df["raw_scan"].map(raw_to_scan).astype(np.int64)

    swap = df["T1"].to_numpy() > df["T2"].to_numpy()
    df["a"] = np.where(swap, df["T2"], df["T1"])
    df["b"] = np.where(swap, df["T1"], df["T2"])
    df["u_ab"] = np.where(swap, -df["u"], df["u"])
    df["v_ab"] = np.where(swap, -df["v"], df["v"])

    az_u, az_v, az_a, az_scans = [], [], [], []
    for (s_id, a, b), grp in df.groupby(["scan_id", "a", "b"], sort=True):
        M = len(grp)
        amp_m = grp["amp"].to_numpy(dtype=np.float64)
        sig_m = grp["sigma"].to_numpy(dtype=np.float64)
        a_hat = float(np.sqrt(max(float(np.mean(amp_m * amp_m - sig_m * sig_m)), 0.0)))
        sig_th = float(np.sqrt(np.sum(sig_m * sig_m)) / float(M))
        if a_hat > 2.0 * sig_th and a == "AZ" and b == "LM":
            az_u.append(float(np.mean(grp["u_ab"])))
            az_v.append(float(np.mean(grp["v_ab"])))
            az_a.append(a_hat)
            az_scans.append(int(s_id))

    scan_stats = _ratio_stats(
        np.asarray(az_u, dtype=np.float64),
        np.asarray(az_v, dtype=np.float64),
        np.asarray(az_a, dtype=np.float64),
    )
    scan_stats["scan_ids"] = az_scans

    # Also summarize per-scan UTC bounds and station counts
    scan_meta = []
    for s_id, grp in df.groupby("scan_id", sort=True):
        sts = sorted(set(grp["T1"]) | set(grp["T2"]))
        scan_meta.append(
            {
                "scan_id": int(s_id),
                "utc_min": float(grp["time"].min()),
                "utc_max": float(grp["time"].max()),
                "n_stations": len(sts),
                "stations": sts,
            }
        )

    return {
        "csv_path": str(csv_path),
        "total_raw_rows": int(len(df_raw)),
        "intrasite_rows_filtered": n_intrasite,
        "n_valid_scans": len(valid_raw_scans),
        "raw_az_lm_ratio": raw_stats,
        "scan_avg_az_lm_ratio": scan_stats,
        "seven_station_scans": [m["scan_id"] for m in scan_meta if m["n_stations"] >= 7],
        "scan_meta": scan_meta,
    }


def make_dataset_with_fixed_var_floor(
    dataset: SgrADataset,
    a4: float = 0.02,
    b: float = 2.7,
    u0: float = 0.73,
    c: float = 2.0,
) -> SgrADataset:
    """Return a copy of `dataset` with EHT Paper IV fixed variability variance added to
    both train and test visibility amplitudes and propagated into closure-phase kappas (M3-fixed).
    """
    from pro_efp.sgra.var_model import sigma_var_sq_np

    if dataset.train_amp_uvdist_gl is None or dataset.train_cp_leg_uvdist_gl is None:
        raise ValueError("Dataset lacks Follow-Up v2 uvdist / leg metadata required for M3-fixed.")

    tr_svar2 = sigma_var_sq_np(dataset.train_amp_uvdist_gl, a4, b, u0, c)
    te_svar2 = sigma_var_sq_np(dataset.test_amp_uvdist_gl, a4, b, u0, c)
    new_tr_amp_sig = np.sqrt(np.square(dataset.train_amp_sigma) + tr_svar2)
    new_te_amp_sig = np.sqrt(np.square(dataset.test_amp_sigma) + te_svar2)

    tr_leg_svar2 = sigma_var_sq_np(dataset.train_cp_leg_uvdist_gl, a4, b, u0, c)
    te_leg_svar2 = sigma_var_sq_np(dataset.test_cp_leg_uvdist_gl, a4, b, u0, c)
    tr_leg_amp2 = np.maximum(np.square(dataset.train_cp_leg_amp), 1e-12)
    te_leg_amp2 = np.maximum(np.square(dataset.test_cp_leg_amp), 1e-12)

    new_tr_cp_var = np.square(dataset.train_cp_sigma) + np.sum(tr_leg_svar2 / tr_leg_amp2, axis=1)
    new_te_cp_var = np.square(dataset.test_cp_sigma) + np.sum(te_leg_svar2 / te_leg_amp2, axis=1)
    new_tr_cp_sig = np.sqrt(new_tr_cp_var)
    new_te_cp_sig = np.sqrt(new_te_cp_var)
    new_tr_cp_kap = np.minimum(1.0 / np.maximum(new_tr_cp_var, 1e-12), 400.0)
    new_te_cp_kap = np.minimum(1.0 / np.maximum(new_te_cp_var, 1e-12), 400.0)

    return replace(
        dataset,
        error_budget=f"{dataset.error_budget}+var_fixed",
        train_amp_sigma=new_tr_amp_sig,
        test_amp_sigma=new_te_amp_sig,
        train_cp_sigma=new_tr_cp_sig,
        test_cp_sigma=new_te_cp_sig,
        train_cp_kappa=new_tr_cp_kap,
        test_cp_kappa=new_te_cp_kap,
    )


def preprocess_sgra_097_lo_hops(
    csv_path: Optional[Path] = None,
    cache_path: Optional[Path] = PROCESSED_CACHE_PATH,
    force_recompute: bool = False,
    config: Optional[SgrADataConfig] = None,
) -> SgrADataset:
    """Parse, filter, scan-group, and construct gain-invariant summaries (§3.2–3.4 & v2).

    When `config is None`, runs the exact legacy pipeline and uses the legacy default cache.
    When `config` is supplied, uses explicit flags and only reads/writes `cache_path` if
    explicitly passed by the caller (never clobbering the legacy cache).
    """
    is_legacy = config is None
    cfg = SgrADataConfig() if config is None else config

    # Never collide a non-legacy config with the legacy default cache path
    eff_cache_path = cache_path
    if not is_legacy and eff_cache_path == PROCESSED_CACHE_PATH:
        eff_cache_path = None

    if eff_cache_path is not None and eff_cache_path.exists() and not force_recompute:
        d = np.load(eff_cache_path, allow_pickle=False)
        files = set(d.files)
        return SgrADataset(
            csv_path=str(d["csv_path"].item()),
            F0=float(d["F0"]),
            n_scans=int(d["n_scans"]),
            n_train=int(d["n_train"]),
            n_test=int(d["n_test"]),
            uv_uniq_train=d["uv_uniq_train"],
            uv_uniq_test=d["uv_uniq_test"],
            train_amp_uv_idx=d["train_amp_uv_idx"],
            train_amp_obs=d["train_amp_obs"],
            train_amp_sigma=d["train_amp_sigma"],
            train_amp_scan=d["train_amp_scan"],
            train_cp_idx1=d["train_cp_idx1"],
            train_cp_sgn1=d["train_cp_sgn1"],
            train_cp_idx2=d["train_cp_idx2"],
            train_cp_sgn2=d["train_cp_sgn2"],
            train_cp_idx3=d["train_cp_idx3"],
            train_cp_sgn3=d["train_cp_sgn3"],
            train_cp_psi=d["train_cp_psi"],
            train_cp_sigma=d["train_cp_sigma"],
            train_cp_kappa=d["train_cp_kappa"],
            train_cp_scan=d["train_cp_scan"],
            test_amp_uv_idx=d["test_amp_uv_idx"],
            test_amp_obs=d["test_amp_obs"],
            test_amp_sigma=d["test_amp_sigma"],
            test_amp_scan=d["test_amp_scan"],
            test_cp_idx1=d["test_cp_idx1"],
            test_cp_sgn1=d["test_cp_sgn1"],
            test_cp_idx2=d["test_cp_idx2"],
            test_cp_sgn2=d["test_cp_sgn2"],
            test_cp_idx3=d["test_cp_idx3"],
            test_cp_sgn3=d["test_cp_sgn3"],
            test_cp_psi=d["test_cp_psi"],
            test_cp_sigma=d["test_cp_sigma"],
            test_cp_kappa=d["test_cp_kappa"],
            test_cp_scan=d["test_cp_scan"],
            unit_flux=bool(d["unit_flux"]) if "unit_flux" in files else False,
            error_budget=str(d["error_budget"].item()) if "error_budget" in files else "legacy",
            split_mode=str(d["split_mode"].item()) if "split_mode" in files else "interleaved",
            drop_az_lm=bool(d["drop_az_lm"]) if "drop_az_lm" in files else False,
            train_amp_sigma_th=d["train_amp_sigma_th"] if "train_amp_sigma_th" in files else None,
            test_amp_sigma_th=d["test_amp_sigma_th"] if "test_amp_sigma_th" in files else None,
            train_amp_uvdist_gl=d["train_amp_uvdist_gl"] if "train_amp_uvdist_gl" in files else None,
            test_amp_uvdist_gl=d["test_amp_uvdist_gl"] if "test_amp_uvdist_gl" in files else None,
            train_amp_is_lm=d["train_amp_is_lm"] if "train_amp_is_lm" in files else None,
            test_amp_is_lm=d["test_amp_is_lm"] if "test_amp_is_lm" in files else None,
            train_cp_sig_th_sq=d["train_cp_sig_th_sq"] if "train_cp_sig_th_sq" in files else None,
            test_cp_sig_th_sq=d["test_cp_sig_th_sq"] if "test_cp_sig_th_sq" in files else None,
            train_cp_leg_amp=d["train_cp_leg_amp"] if "train_cp_leg_amp" in files else None,
            test_cp_leg_amp=d["test_cp_leg_amp"] if "test_cp_leg_amp" in files else None,
            train_cp_leg_uvdist_gl=(
                d["train_cp_leg_uvdist_gl"] if "train_cp_leg_uvdist_gl" in files else None
            ),
            test_cp_leg_uvdist_gl=(
                d["test_cp_leg_uvdist_gl"] if "test_cp_leg_uvdist_gl" in files else None
            ),
            scan_utc_min=d["scan_utc_min"] if "scan_utc_min" in files else None,
            scan_utc_max=d["scan_utc_max"] if "scan_utc_max" in files else None,
            sys_frac=float(d["sys_frac"]) if "sys_frac" in files else 0.02,
            sys_frac_lm=float(d["sys_frac_lm"]) if "sys_frac_lm" in files else 0.02,
            sys_ref=float(d["sys_ref"]) if "sys_ref" in files else 0.0,
        )

    if csv_path is None:
        csv_path = locate_sgra_csv()

    df = _load_raw_dataframe(csv_path)

    # §3.2.2 Remove intra-site baselines (< 10^8 wavelengths, i.e., AA-AP and JC-SM)
    uvdist = np.hypot(df["u"].to_numpy(), df["v"].to_numpy())
    df = df.loc[uvdist >= 1e8].copy()

    # §3.2.3 Group into discrete scans (gap > 60/3600 hours) and retain >= 3 geographic sites
    utimes = np.sort(df["time"].unique())
    gaps = np.diff(utimes) > (60.0 / 3600.0)
    raw_scan_ids = np.concatenate([[0], np.cumsum(gaps)])
    time_to_raw_scan = dict(zip(utimes, raw_scan_ids))
    df["raw_scan"] = df["time"].map(time_to_raw_scan)

    valid_raw_scans: List[int] = []
    for r_scan, grp in df.groupby("raw_scan", sort=True):
        stations = set(grp["T1"]) | set(grp["T2"])
        geo_sites = {SITE_MAP[st] for st in stations}
        if len(geo_sites) >= 3:
            valid_raw_scans.append(int(r_scan))

    raw_to_scan = {r_s: idx for idx, r_s in enumerate(sorted(valid_raw_scans))}
    df = df.loc[df["raw_scan"].isin(raw_to_scan)].copy()
    df["scan_id"] = df["raw_scan"].map(raw_to_scan).astype(np.int64)
    n_scans = len(valid_raw_scans)

    scan_utc_min = np.zeros(n_scans, dtype=np.float64)
    scan_utc_max = np.zeros(n_scans, dtype=np.float64)
    for s_id, grp in df.groupby("scan_id", sort=True):
        scan_utc_min[int(s_id)] = float(grp["time"].min())
        scan_utc_max[int(s_id)] = float(grp["time"].max())

    # Canonicalize unordered station pairs a < b (negating u, v, phi when T1 > T2)
    swap = df["T1"].to_numpy() > df["T2"].to_numpy()
    df["a"] = np.where(swap, df["T2"], df["T1"])
    df["b"] = np.where(swap, df["T1"], df["T2"])
    df["u_ab"] = np.where(swap, -df["u"], df["u"])
    df["v_ab"] = np.where(swap, -df["v"], df["v"])
    df["phi_ab"] = np.where(swap, -df["phi"], df["phi"])

    # §3.3.1 Debiased scan-averaged visibility amplitudes for ALL pairs (retained for CP legs too)
    pair_uv: Dict[Tuple[int, str, str], Tuple[float, float]] = {}
    pair_amp_stats: Dict[Tuple[int, str, str], Tuple[float, float, float]] = {}
    retained_amps_raw: List[Tuple[int, str, str, float, float, float]] = []
    for (s, a, b), grp in df.groupby(["scan_id", "a", "b"], sort=True):
        s_int = int(s)
        a_str, b_str = str(a), str(b)
        M = len(grp)
        u_bar = float(np.mean(grp["u_ab"].to_numpy(dtype=np.float64)))
        v_bar = float(np.mean(grp["v_ab"].to_numpy(dtype=np.float64)))
        u_gl = float(math.hypot(u_bar, v_bar) / 1e9)
        amp_m = grp["amp"].to_numpy(dtype=np.float64)
        sig_m = grp["sigma"].to_numpy(dtype=np.float64)
        a_hat = float(np.sqrt(max(float(np.mean(amp_m * amp_m - sig_m * sig_m)), 0.0)))
        sig_th = float(np.sqrt(np.sum(sig_m * sig_m)) / float(M))
        pair_uv[(s_int, a_str, b_str)] = (u_bar, v_bar)
        pair_amp_stats[(s_int, a_str, b_str)] = (a_hat, sig_th, u_gl)
        if a_hat > 2.0 * sig_th:
            if cfg.drop_az_lm and (a_str == "AZ" and b_str == "LM"):
                continue
            retained_amps_raw.append((s_int, a_str, b_str, a_hat, sig_th, u_gl))

    F0 = 1.0 if cfg.unit_flux else float(np.percentile([x[3] for x in retained_amps_raw], 95.0))
    sig_ref_use = float(cfg.sys_ref) if cfg.sys_ref is not None else float(0.005 * F0)
    f_lm_use = float(cfg.sys_frac_lm) if cfg.sys_frac_lm is not None else float(cfg.sys_frac)

    # Scan-coherent systematic error inflation (§3.2)
    # Record: (scan_id, a, b, a_hat, sig_tot, sig_th, u_gl, is_lm)
    amp_records: List[Tuple[int, str, str, float, float, float, float, bool]] = []
    for s_int, a_str, b_str, a_hat, sig_th, u_gl in retained_amps_raw:
        is_lm = (a_str == "LM") or (b_str == "LM")
        f_use = f_lm_use if is_lm else float(cfg.sys_frac)
        sig_tot = float(
            math.sqrt(sig_th * sig_th + (f_use * a_hat) ** 2 + sig_ref_use * sig_ref_use)
        )
        amp_records.append((s_int, a_str, b_str, a_hat, sig_tot, sig_th, u_gl, is_lm))

    # §3.3.2 Scan-averaged non-redundant closure phases via 10-s bispectra
    # Record: (scan, r, a, b, psi, sig_psi, kappa, sig_th_sq, leg_amps(3), leg_u_gl(3))
    cp_records: List[
        Tuple[int, str, str, str, float, float, float, float, Tuple[float, float, float], Tuple[float, float, float]]
    ] = []
    sys_phase_rad = 2.0 * math.pi / 180.0

    for s_int, grp in df.groupby("scan_id", sort=True):
        s_val = int(s_int)
        stations_in_scan = sorted(set(grp["a"]) | set(grp["b"]))
        station_snr: Dict[str, float] = {}
        for st in stations_in_scan:
            sub = grp.loc[(grp["a"] == st) | (grp["b"] == st)]
            ratios = sub["amp"].to_numpy(dtype=np.float64) / sub["sigma"].to_numpy(dtype=np.float64)
            station_snr[st] = float(np.sqrt(np.sum(ratios * ratios)))

        site_best: Dict[str, Tuple[str, float]] = {}
        for st in stations_in_scan:
            site = SITE_MAP[st]
            snr_st = station_snr[st]
            if site not in site_best or snr_st > site_best[site][1]:
                site_best[site] = (st, snr_st)

        distinct_sites_stations = sorted([v[0] for v in site_best.values()])
        if len(distinct_sites_stations) < 3:
            continue

        r_anchor = max(distinct_sites_stations, key=lambda st: (station_snr[st], st))
        other_stations = sorted([st for st in distinct_sites_stations if st != r_anchor])

        time_vis: Dict[float, Dict[Tuple[str, str], Tuple[complex, float]]] = {}
        for row in grp.itertuples(index=False):
            v_complex = complex(row.amp * math.cos(row.phi_ab), row.amp * math.sin(row.phi_ab))
            t_map = time_vis.setdefault(float(row.time), {})
            t_map[(str(row.a), str(row.b))] = (v_complex, float(row.sigma))
            t_map[(str(row.b), str(row.a))] = (v_complex.conjugate(), float(row.sigma))

        for st_a, st_b in combinations(other_stations, 2):
            b_samples: List[complex] = []
            b_comp_vars: List[float] = []
            for vis_map in time_vis.values():
                if (
                    (r_anchor, st_a) in vis_map
                    and (st_a, st_b) in vis_map
                    and (st_b, r_anchor) in vis_map
                ):
                    v1, s1 = vis_map[(r_anchor, st_a)]
                    v2, s2 = vis_map[(st_a, st_b)]
                    v3, s3 = vis_map[(st_b, r_anchor)]
                    b_m = v1 * v2 * v3
                    b_samples.append(b_m)
                    a1, a2, a3 = (abs(v1) ** 2), (abs(v2) ** 2), (abs(v3) ** 2)
                    var_m = a2 * a3 * (s1 ** 2) + a1 * a3 * (s2 ** 2) + a1 * a2 * (s3 ** 2)
                    b_comp_vars.append(float(var_m))

            m_tri = len(b_samples)
            if m_tri >= 2:
                b_bar = sum(b_samples) / float(m_tri)
                sig_b = float(np.sqrt(np.sum(b_comp_vars)) / float(m_tri))
                b_abs = abs(b_bar)
                snr_b = b_abs / max(sig_b, 1e-30)
                if snr_b >= 2.0:
                    psi_obs = float(math.atan2(b_bar.imag, b_bar.real))
                    sig_psi_th_sq = 1.0 / (snr_b * snr_b)

                    legs_ordered = [(r_anchor, st_a), (st_a, st_b), (st_b, r_anchor)]
                    leg_keys = [
                        (s_val, x, y) if x < y else (s_val, y, x) for x, y in legs_ordered
                    ]
                    leg_amps = tuple(max(pair_amp_stats[k][0], 1e-6) for k in leg_keys)
                    leg_u_gl = tuple(pair_amp_stats[k][2] for k in leg_keys)

                    if cfg.propagate_scan_sigma_to_cp:
                        # Propagate scan-coherent non-thermal baseline variance (f*A_k)^2 + sig_ref^2
                        # to closure phase via sum_k Delta_sigma_k^2 / A_k^2.
                        # Note: station-level gain errors cancel in closure phases, so we use base sys_frac
                        # (not station-specific f_LM) + refractive scattering floor sig_ref.
                        extra_cp_var = sum(
                            ((cfg.sys_frac * a_k) ** 2 + sig_ref_use * sig_ref_use) / (a_k * a_k)
                            for a_k in leg_amps
                        )
                        sig_psi_sq = sig_psi_th_sq + extra_cp_var
                    else:
                        sig_psi_sq = sig_psi_th_sq + sys_phase_rad * sys_phase_rad

                    sig_psi = float(math.sqrt(sig_psi_sq))
                    kappa = float(min(1.0 / max(sig_psi_sq, 1e-12), 400.0))
                    cp_records.append(
                        (
                            s_val,
                            r_anchor,
                            st_a,
                            st_b,
                            psi_obs,
                            sig_psi,
                            kappa,
                            sig_psi_th_sq,
                            leg_amps,  # type: ignore[arg-type]
                            leg_u_gl,  # type: ignore[arg-type]
                        )
                    )

    # Split predicate: interleaved (scan_id % 5 == 3) or contiguous block
    contiguous_set = set(int(x) for x in cfg.contiguous_test_scans)

    def _is_test_scan(scan_id: int) -> bool:
        if cfg.split_mode == "interleaved":
            return (scan_id % 5) == 3
        if cfg.split_mode == "contiguous":
            return scan_id in contiguous_set
        raise ValueError(f"Unknown split_mode: {cfg.split_mode}")

    def _pack_split(is_test: bool):
        amps_sp = [rec for rec in amp_records if _is_test_scan(rec[0]) == is_test]
        cps_sp = [rec for rec in cp_records if _is_test_scan(rec[0]) == is_test]

        needed_pairs = set()
        for rec in amps_sp:
            needed_pairs.add((rec[0], rec[1], rec[2]))
        for rec in cps_sp:
            s_val, r_st, a_st, b_st = rec[0], rec[1], rec[2], rec[3]
            for x, y in ((r_st, a_st), (a_st, b_st), (b_st, r_st)):
                needed_pairs.add((s_val, x, y) if x < y else (s_val, y, x))

        sorted_pairs = sorted(needed_pairs)
        pair_to_idx = {p: idx for idx, p in enumerate(sorted_pairs)}
        uv_uniq = np.array([pair_uv[p] for p in sorted_pairs], dtype=np.float64)

        amp_uv_idx = np.array(
            [pair_to_idx[(rec[0], rec[1], rec[2])] for rec in amps_sp], dtype=np.int64
        )
        amp_obs = np.array([rec[3] for rec in amps_sp], dtype=np.float64)
        amp_sig = np.array([rec[4] for rec in amps_sp], dtype=np.float64)
        amp_sig_th = np.array([rec[5] for rec in amps_sp], dtype=np.float64)
        amp_u_gl = np.array([rec[6] for rec in amps_sp], dtype=np.float64)
        amp_is_lm = np.array([rec[7] for rec in amps_sp], dtype=np.bool_)
        amp_scan = np.array([rec[0] for rec in amps_sp], dtype=np.int64)

        def _leg(s_val: int, x: str, y: str) -> Tuple[int, float]:
            if x < y:
                return pair_to_idx[(s_val, x, y)], 1.0
            return pair_to_idx[(s_val, y, x)], -1.0

        i1, s1, i2, s2, i3, s3 = [], [], [], [], [], []
        for rec in cps_sp:
            s_val, r_st, a_st, b_st = rec[0], rec[1], rec[2], rec[3]
            idx_1, sgn_1 = _leg(s_val, r_st, a_st)
            idx_2, sgn_2 = _leg(s_val, a_st, b_st)
            idx_3, sgn_3 = _leg(s_val, b_st, r_st)
            i1.append(idx_1)
            s1.append(sgn_1)
            i2.append(idx_2)
            s2.append(sgn_2)
            i3.append(idx_3)
            s3.append(sgn_3)

        return (
            uv_uniq,
            amp_uv_idx,
            amp_obs,
            amp_sig,
            amp_scan,
            np.array(i1, dtype=np.int64),
            np.array(s1, dtype=np.float64),
            np.array(i2, dtype=np.int64),
            np.array(s2, dtype=np.float64),
            np.array(i3, dtype=np.int64),
            np.array(s3, dtype=np.float64),
            np.array([rec[4] for rec in cps_sp], dtype=np.float64),
            np.array([rec[5] for rec in cps_sp], dtype=np.float64),
            np.array([rec[6] for rec in cps_sp], dtype=np.float64),
            np.array([rec[0] for rec in cps_sp], dtype=np.int64),
            amp_sig_th,
            amp_u_gl,
            amp_is_lm,
            np.array([rec[7] for rec in cps_sp], dtype=np.float64),
            np.array([rec[8] for rec in cps_sp], dtype=np.float64).reshape(len(cps_sp), 3),
            np.array([rec[9] for rec in cps_sp], dtype=np.float64).reshape(len(cps_sp), 3),
        )

    tr_pack = _pack_split(is_test=False)
    te_pack = _pack_split(is_test=True)

    dataset = SgrADataset(
        csv_path=str(csv_path),
        F0=F0,
        n_scans=n_scans,
        n_train=int(len(tr_pack[2]) + len(tr_pack[11])),
        n_test=int(len(te_pack[2]) + len(te_pack[11])),
        uv_uniq_train=tr_pack[0],
        uv_uniq_test=te_pack[0],
        train_amp_uv_idx=tr_pack[1],
        train_amp_obs=tr_pack[2],
        train_amp_sigma=tr_pack[3],
        train_amp_scan=tr_pack[4],
        train_cp_idx1=tr_pack[5],
        train_cp_sgn1=tr_pack[6],
        train_cp_idx2=tr_pack[7],
        train_cp_sgn2=tr_pack[8],
        train_cp_idx3=tr_pack[9],
        train_cp_sgn3=tr_pack[10],
        train_cp_psi=tr_pack[11],
        train_cp_sigma=tr_pack[12],
        train_cp_kappa=tr_pack[13],
        train_cp_scan=tr_pack[14],
        test_amp_uv_idx=te_pack[1],
        test_amp_obs=te_pack[2],
        test_amp_sigma=te_pack[3],
        test_amp_scan=te_pack[4],
        test_cp_idx1=te_pack[5],
        test_cp_sgn1=te_pack[6],
        test_cp_idx2=te_pack[7],
        test_cp_sgn2=te_pack[8],
        test_cp_idx3=te_pack[9],
        test_cp_sgn3=te_pack[10],
        test_cp_psi=te_pack[11],
        test_cp_sigma=te_pack[12],
        test_cp_kappa=te_pack[13],
        test_cp_scan=te_pack[14],
        unit_flux=cfg.unit_flux,
        error_budget=cfg.error_budget,
        split_mode=cfg.split_mode,
        drop_az_lm=cfg.drop_az_lm,
        train_amp_sigma_th=tr_pack[15],
        test_amp_sigma_th=te_pack[15],
        train_amp_uvdist_gl=tr_pack[16],
        test_amp_uvdist_gl=te_pack[16],
        train_amp_is_lm=tr_pack[17],
        test_amp_is_lm=te_pack[17],
        train_cp_sig_th_sq=tr_pack[18],
        test_cp_sig_th_sq=te_pack[18],
        train_cp_leg_amp=tr_pack[19],
        test_cp_leg_amp=te_pack[19],
        train_cp_leg_uvdist_gl=tr_pack[20],
        test_cp_leg_uvdist_gl=te_pack[20],
        scan_utc_min=scan_utc_min,
        scan_utc_max=scan_utc_max,
        sys_frac=float(cfg.sys_frac),
        sys_frac_lm=float(f_lm_use),
        sys_ref=float(sig_ref_use),
    )

    if eff_cache_path is not None:
        eff_cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            eff_cache_path,
            csv_path=np.array(dataset.csv_path),
            F0=np.float64(dataset.F0),
            n_scans=np.int64(dataset.n_scans),
            n_train=np.int64(dataset.n_train),
            n_test=np.int64(dataset.n_test),
            uv_uniq_train=dataset.uv_uniq_train,
            uv_uniq_test=dataset.uv_uniq_test,
            train_amp_uv_idx=dataset.train_amp_uv_idx,
            train_amp_obs=dataset.train_amp_obs,
            train_amp_sigma=dataset.train_amp_sigma,
            train_amp_scan=dataset.train_amp_scan,
            train_cp_idx1=dataset.train_cp_idx1,
            train_cp_sgn1=dataset.train_cp_sgn1,
            train_cp_idx2=dataset.train_cp_idx2,
            train_cp_sgn2=dataset.train_cp_sgn2,
            train_cp_idx3=dataset.train_cp_idx3,
            train_cp_sgn3=dataset.train_cp_sgn3,
            train_cp_psi=dataset.train_cp_psi,
            train_cp_sigma=dataset.train_cp_sigma,
            train_cp_kappa=dataset.train_cp_kappa,
            train_cp_scan=dataset.train_cp_scan,
            test_amp_uv_idx=dataset.test_amp_uv_idx,
            test_amp_obs=dataset.test_amp_obs,
            test_amp_sigma=dataset.test_amp_sigma,
            test_amp_scan=dataset.test_amp_scan,
            test_cp_idx1=dataset.test_cp_idx1,
            test_cp_sgn1=dataset.test_cp_sgn1,
            test_cp_idx2=dataset.test_cp_idx2,
            test_cp_sgn2=dataset.test_cp_sgn2,
            test_cp_idx3=dataset.test_cp_idx3,
            test_cp_sgn3=dataset.test_cp_sgn3,
            test_cp_psi=dataset.test_cp_psi,
            test_cp_sigma=dataset.test_cp_sigma,
            test_cp_kappa=dataset.test_cp_kappa,
            test_cp_scan=dataset.test_cp_scan,
            unit_flux=np.bool_(dataset.unit_flux),
            error_budget=np.array(dataset.error_budget),
            split_mode=np.array(dataset.split_mode),
            drop_az_lm=np.bool_(dataset.drop_az_lm),
            train_amp_sigma_th=dataset.train_amp_sigma_th,
            test_amp_sigma_th=dataset.test_amp_sigma_th,
            train_amp_uvdist_gl=dataset.train_amp_uvdist_gl,
            test_amp_uvdist_gl=dataset.test_amp_uvdist_gl,
            train_amp_is_lm=dataset.train_amp_is_lm,
            test_amp_is_lm=dataset.test_amp_is_lm,
            train_cp_sig_th_sq=dataset.train_cp_sig_th_sq,
            test_cp_sig_th_sq=dataset.test_cp_sig_th_sq,
            train_cp_leg_amp=dataset.train_cp_leg_amp,
            test_cp_leg_amp=dataset.test_cp_leg_amp,
            train_cp_leg_uvdist_gl=dataset.train_cp_leg_uvdist_gl,
            test_cp_leg_uvdist_gl=dataset.test_cp_leg_uvdist_gl,
            scan_utc_min=dataset.scan_utc_min,
            scan_utc_max=dataset.scan_utc_max,
            sys_frac=np.float64(dataset.sys_frac),
            sys_frac_lm=np.float64(dataset.sys_frac_lm),
            sys_ref=np.float64(dataset.sys_ref),
        )

    return dataset
