"""Shared atomic I/O, seed parsing, hardware reporting, and resume helpers for final paper jobs."""

from __future__ import annotations

import datetime as _dt
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
from typing import Any, Dict, List, Sequence

import numpy as np
import pandas as pd


REPO_ROOT = Path(__file__).resolve().parents[2]


def parse_seeds(spec: str) -> List[int]:
    """Parse seed specification like '0..9', '10..19', '0,2,5', or '0..3,7,9'."""
    out: List[int] = []
    for part in str(spec).split(","):
        tok = part.strip()
        if not tok:
            continue
        if ".." in tok:
            lo_s, hi_s = tok.split("..", 1)
            lo, hi = int(lo_s.strip()), int(hi_s.strip())
            if hi < lo:
                raise ValueError(f"Invalid descending seed range '{tok}'")
            out.extend(range(lo, hi + 1))
        elif "-" in tok and not tok.startswith("-"):
            lo_s, hi_s = tok.split("-", 1)
            lo, hi = int(lo_s.strip()), int(hi_s.strip())
            if hi < lo:
                raise ValueError(f"Invalid descending seed range '{tok}'")
            out.extend(range(lo, hi + 1))
        else:
            out.append(int(tok))
    # Preserve order, drop duplicates
    seen = set()
    uniq: List[int] = []
    for s in out:
        if s not in seen:
            seen.add(s)
            uniq.append(s)
    if not uniq:
        raise ValueError(f"Empty seed list from '{spec}'")
    return uniq


def _json_default(obj: Any) -> Any:
    if isinstance(obj, (np.floating, np.float32, np.float64)):
        v = float(obj)
        return v if np.isfinite(v) else None
    if isinstance(obj, (np.integer, np.int32, np.int64)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    return str(obj)


def _sanitize_for_json(obj: Any) -> Any:
    """Recursively convert NaN/Inf floats to None (valid strict JSON) and numpy scalars to builtins."""
    if isinstance(obj, dict):
        return {str(k): _sanitize_for_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_for_json(v) for v in obj]
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        v = float(obj)
        return v if np.isfinite(v) else None
    if isinstance(obj, np.ndarray):
        return _sanitize_for_json(obj.tolist())
    if isinstance(obj, Path):
        return str(obj)
    return obj


def atomic_save_json(path: Path, payload: Any, *, indent: int = 2) -> Path:
    """Atomically write JSON to `path` via a temp file + os.replace (never leaves partial files)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    text = json.dumps(_sanitize_for_json(payload), indent=indent, allow_nan=False, default=_json_default)
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(text)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    return path


def load_json(path: Path) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def atomic_save_npz(path: Path, *, compressed: bool = False, **arrays: Any) -> Path:
    """Atomically write NPZ to `path` via temp file + os.replace."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Keep .npz suffix on tmp file so numpy does not auto-append another .npz
    tmp = path.with_name(f".{path.stem}.tmp.{os.getpid()}.npz")
    if compressed:
        np.savez_compressed(tmp, **arrays)
    else:
        np.savez(tmp, **arrays)
    os.replace(tmp, path)
    return path


def atomic_save_csv(path: Path, df: pd.DataFrame) -> Path:
    """Atomically write DataFrame CSV via temp file + os.replace."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    df.to_csv(tmp, index=False)
    os.replace(tmp, path)
    return path


def detect_hardware_info() -> Dict[str, Any]:
    """Capture GPU, CPU, JAX, and Python version metadata for matched-kernel timing logs."""
    info: Dict[str, Any] = {
        "timestamp_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(),
        "hostname": platform.node(),
        "platform": platform.platform(),
        "python": sys.version.split()[0],
        "cpu_count": os.cpu_count(),
        "xla_flags": os.environ.get("XLA_FLAGS", ""),
    }
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        ).strip()
        info["gpus"] = [line.strip() for line in out.splitlines() if line.strip()]
    except Exception:
        info["gpus"] = []
    try:
        import jax
        info["jax_version"] = jax.__version__
        info["jax_devices"] = [str(d) for d in jax.devices()]
        info["jax_x64"] = bool(jax.config.jax_enable_x64)
    except Exception:
        pass
    try:
        sha = subprocess.check_output(
            ["git", "-C", str(REPO_ROOT), "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        ).strip()
        info["git_commit"] = sha
    except Exception:
        info["git_commit"] = "unknown"
    return info


def is_complete(paths: Sequence[Path]) -> bool:
    """Return True iff every path in `paths` exists and is non-empty."""
    return all(Path(p).exists() and Path(p).stat().st_size > 0 for p in paths)


def log(msg: str) -> None:
    ts = _dt.datetime.now(_dt.timezone.utc).strftime("%H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)
