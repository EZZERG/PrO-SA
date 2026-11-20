"""JAX runtime setup for field-level cosmology mixed-precision execution.

Enforces:
  - `jax_enable_x64 = True` so dual vectors, log-likelihood reductions, and MH energy
    differences run in `float64`, while 3D forward physics explicitly casts to `float32`.
  - `XLA_PYTHON_CLIENT_PREALLOCATE = false` and `TF_GPU_ALLOCATOR = cuda_malloc_async`
    to work cleanly under 16 GB consumer-GPU / WSL2 single-allocation limits.
  - Persistent compilation cache under `.jax_cache_field_level/`.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict

# Configure allocator before importing JAX
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("TF_GPU_ALLOCATOR", "cuda_malloc_async")

import jax

jax.config.update("jax_enable_x64", True)

_CACHE_DIR = Path(__file__).resolve().parents[3] / ".jax_cache_field_level"
_CACHE_DIR.mkdir(parents=True, exist_ok=True)
jax.config.update("jax_compilation_cache_dir", str(_CACHE_DIR))
os.environ.setdefault("JAX_COMPILATION_CACHE_DIR", str(_CACHE_DIR))


def get_gpu_memory_stats_mb() -> Dict[str, float]:
    """Return current and peak GPU allocator stats in MiB (or zeros on CPU)."""
    try:
        dev = jax.devices("gpu")[0]
        stats = dev.memory_stats()
        if stats is None:
            return {"bytes_in_use_mb": 0.0, "peak_bytes_in_use_mb": 0.0}
        return {
            "bytes_in_use_mb": float(stats.get("bytes_in_use", 0)) / (1024.0 * 1024.0),
            "peak_bytes_in_use_mb": float(stats.get("peak_bytes_in_use", 0))
            / (1024.0 * 1024.0),
        }
    except Exception:
        return {"bytes_in_use_mb": 0.0, "peak_bytes_in_use_mb": 0.0}


def get_cache_dir() -> Path:
    return _CACHE_DIR
