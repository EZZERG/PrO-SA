"""EHT 2017 Sgr A* dataset loader and scan-level gain-invariant preprocessing (§3).

Implements exact preprocessing of the April 7, 2017 (day 097), Low Band (lo),
EHT-HOPS pipeline, lightcurve-normalized Stokes I visibility table from official
EHT release 2022-D02-01.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
import tarfile
from typing import Dict, List, Optional, Tuple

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
    train_amp_obs: np.ndarray        # float64 Jy
    train_amp_sigma: np.ndarray      # float64 Jy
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
    test_amp_obs: np.ndarray         # float64 Jy
    test_amp_sigma: np.ndarray       # float64 Jy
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


def preprocess_sgra_097_lo_hops(
    csv_path: Optional[Path] = None,
    cache_path: Optional[Path] = PROCESSED_CACHE_PATH,
    force_recompute: bool = False,
) -> SgrADataset:
    """Parse, filter, scan-group, and construct gain-invariant summaries (§3.2–3.4)."""
    if cache_path is not None and cache_path.exists() and not force_recompute:
        d = np.load(cache_path, allow_pickle=False)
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
        )

    if csv_path is None:
        csv_path = locate_sgra_csv()

    # §3.2.1 Parse columns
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

    # §3.2.2 Remove intra-site baselines (< 10^8 wavelengths)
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

    # Canonicalize unordered station pairs a < b (negating u, v, phi when T1 > T2)
    swap = df["T1"].to_numpy() > df["T2"].to_numpy()
    df["a"] = np.where(swap, df["T2"], df["T1"])
    df["b"] = np.where(swap, df["T1"], df["T2"])
    df["u_ab"] = np.where(swap, -df["u"], df["u"])
    df["v_ab"] = np.where(swap, -df["v"], df["v"])
    df["phi_ab"] = np.where(swap, -df["phi"], df["phi"])

    # §3.3.1 Debiased scan-averaged visibility amplitudes
    pair_uv: Dict[Tuple[int, str, str], Tuple[float, float]] = {}
    retained_amps_raw: List[Tuple[int, str, str, float, float]] = []
    for (s, a, b), grp in df.groupby(["scan_id", "a", "b"], sort=True):
        s_int = int(s)
        M = len(grp)
        u_bar = float(np.mean(grp["u_ab"].to_numpy(dtype=np.float64)))
        v_bar = float(np.mean(grp["v_ab"].to_numpy(dtype=np.float64)))
        amp_m = grp["amp"].to_numpy(dtype=np.float64)
        sig_m = grp["sigma"].to_numpy(dtype=np.float64)
        a_hat = float(np.sqrt(max(float(np.mean(amp_m * amp_m - sig_m * sig_m)), 0.0)))
        sig_th = float(np.sqrt(np.sum(sig_m * sig_m)) / float(M))
        pair_uv[(s_int, str(a), str(b))] = (u_bar, v_bar)
        if a_hat > 2.0 * sig_th:
            retained_amps_raw.append((s_int, str(a), str(b), a_hat, sig_th))

    F0 = float(np.percentile([x[3] for x in retained_amps_raw], 95.0))
    amp_records: List[Tuple[int, str, str, float, float]] = []
    for s_int, a, b, a_hat, sig_th in retained_amps_raw:
        sig_tot = float(
            np.sqrt(sig_th * sig_th + (0.02 * a_hat) ** 2 + (0.005 * F0) ** 2)
        )
        amp_records.append((s_int, a, b, a_hat, sig_tot))

    # §3.3.2 Scan-averaged non-redundant closure phases via 10-s bispectra
    cp_records: List[Tuple[int, str, str, str, float, float, float]] = []
    sys_phase_rad = 2.0 * np.pi / 180.0

    for s_int, grp in df.groupby("scan_id", sort=True):
        s_val = int(s_int)
        stations_in_scan = sorted(set(grp["a"]) | set(grp["b"]))
        # Station SNR in scan s (root-sum-square SNR across scan rows involving station)
        station_snr: Dict[str, float] = {}
        for st in stations_in_scan:
            sub = grp.loc[(grp["a"] == st) | (grp["b"] == st)]
            ratios = sub["amp"].to_numpy(dtype=np.float64) / sub["sigma"].to_numpy(dtype=np.float64)
            station_snr[st] = float(np.sqrt(np.sum(ratios * ratios)))

        # Deduplicate co-located stations keeping higher-SNR station per site
        site_best: Dict[str, Tuple[str, float]] = {}
        for st in stations_in_scan:
            site = SITE_MAP[st]
            snr_st = station_snr[st]
            if site not in site_best or snr_st > site_best[site][1]:
                site_best[site] = (st, snr_st)

        distinct_sites_stations = sorted([v[0] for v in site_best.values()])
        if len(distinct_sites_stations) < 3:
            continue

        # Anchor at highest-SNR station r in S_s
        r_anchor = max(distinct_sites_stations, key=lambda st: (station_snr[st], st))
        other_stations = sorted([st for st in distinct_sites_stations if st != r_anchor])

        # Build timestamp -> directed baseline -> (V_xy, sigma_xy)
        time_vis: Dict[float, Dict[Tuple[str, str], Tuple[complex, float]]] = {}
        for row in grp.itertuples(index=False):
            v_complex = complex(row.amp * np.cos(row.phi_ab), row.amp * np.sin(row.phi_ab))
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
                    # Propagate thermal bispectrum component variance
                    var_m = a2 * a3 * (s1 ** 2) + a1 * a3 * (s2 ** 2) + a1 * a2 * (s3 ** 2)
                    b_comp_vars.append(float(var_m))

            m_tri = len(b_samples)
            if m_tri >= 2:
                b_bar = sum(b_samples) / float(m_tri)
                sig_b = float(np.sqrt(np.sum(b_comp_vars)) / float(m_tri))
                b_abs = abs(b_bar)
                snr_b = b_abs / max(sig_b, 1e-30)
                if snr_b >= 2.0:
                    psi_obs = float(np.arctan2(b_bar.imag, b_bar.real))
                    sig_psi_th_sq = 1.0 / (snr_b * snr_b)
                    sig_psi = float(np.sqrt(sig_psi_th_sq + sys_phase_rad * sys_phase_rad))
                    kappa = float(min(1.0 / (sig_psi * sig_psi), 400.0))
                    cp_records.append((s_val, r_anchor, st_a, st_b, psi_obs, sig_psi, kappa))

    # §3.4 Interleaved scan-stratified split: test has scan_id % 5 == 3
    def _pack_split(is_test: bool):
        amps_sp = [rec for rec in amp_records if (rec[0] % 5 == 3) == is_test]
        cps_sp = [rec for rec in cp_records if (rec[0] % 5 == 3) == is_test]

        # Collect only the unique unordered (scan, a, b) baselines referenced by this split
        needed_pairs = set()
        for s_val, a, b, _, _ in amps_sp:
            needed_pairs.add((s_val, a, b))
        for s_val, r_st, a_st, b_st, _, _, _ in cps_sp:
            for x, y in ((r_st, a_st), (a_st, b_st), (b_st, r_st)):
                needed_pairs.add((s_val, x, y) if x < y else (s_val, y, x))

        sorted_pairs = sorted(needed_pairs)
        pair_to_idx = {p: idx for idx, p in enumerate(sorted_pairs)}
        uv_uniq = np.array([pair_uv[p] for p in sorted_pairs], dtype=np.float64)

        amp_uv_idx = np.array(
            [pair_to_idx[(s_val, a, b)] for s_val, a, b, _, _ in amps_sp], dtype=np.int64
        )
        amp_obs = np.array([rec[3] for rec in amps_sp], dtype=np.float64)
        amp_sig = np.array([rec[4] for rec in amps_sp], dtype=np.float64)
        amp_scan = np.array([rec[0] for rec in amps_sp], dtype=np.int64)

        def _leg(s_val: int, x: str, y: str) -> Tuple[int, float]:
            if x < y:
                return pair_to_idx[(s_val, x, y)], 1.0
            return pair_to_idx[(s_val, y, x)], -1.0

        i1, s1, i2, s2, i3, s3 = [], [], [], [], [], []
        for s_val, r_st, a_st, b_st, _, _, _ in cps_sp:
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
    )

    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            cache_path,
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
        )

    return dataset
