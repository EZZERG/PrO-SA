"""Global JAX configuration (float64 mandate and persistent compilation cache)."""

import os
from pathlib import Path

# Avoid XLA trying to pre-allocate 75% of GPU memory at startup
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("TF_GPU_ALLOCATOR", "cuda_malloc_async")
os.environ.setdefault("XLA_FLAGS", "--xla_gpu_deterministic_ops=true")

import jax

# HANDOVER.md §4: Double precision is required before anything else.
jax.config.update("jax_enable_x64", True)
jax.config.update("jax_default_matmul_precision", "highest")

# Persistent compilation cache in workspace
_CACHE_DIR = Path(__file__).resolve().parents[2] / ".jax_cache_det"
_CACHE_DIR.mkdir(parents=True, exist_ok=True)
jax.config.update("jax_compilation_cache_dir", str(_CACHE_DIR))
os.environ.setdefault("JAX_COMPILATION_CACHE_DIR", str(_CACHE_DIR))
