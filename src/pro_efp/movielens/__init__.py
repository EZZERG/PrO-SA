"""MovieLens-1M Ordinal Probabilistic Matrix Factorization (PrO-EFP) experiment package."""

from __future__ import annotations

import os
from pathlib import Path


def configure_jax_movielens() -> None:
    """Configure JAX for MovieLens-1M: strict IEEE float64, TF32 disabled, fast GPU atomics."""
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    os.environ.setdefault("TF_GPU_ALLOCATOR", "cuda_malloc_async")
    # Note: Do NOT force --xla_gpu_deterministic_ops=true here, as XLA's deterministic
    # scatter-add slows GPU sparse segment_sum by >10x and allocates multi-GB scratch buffers.
    # All parameters, scores, dual coordinates, log-densities, and MH tests stay strict IEEE float64.
    import jax

    jax.config.update("jax_enable_x64", True)
    jax.config.update("jax_default_matmul_precision", "highest")
    cache_dir = Path(__file__).resolve().parents[3] / ".jax_cache_ml1m"
    cache_dir.mkdir(parents=True, exist_ok=True)
    jax.config.update("jax_compilation_cache_dir", str(cache_dir))
    os.environ.setdefault("JAX_COMPILATION_CACHE_DIR", str(cache_dir))


configure_jax_movielens()
