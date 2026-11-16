"""Dataset loading, stratified splitting (seed 1729), permanent IDs, and GPU data augmentation (§1, §2.7, §7.1)."""

from __future__ import annotations

from dataclasses import dataclass
import gzip
import hashlib
import io
import math
import os
from pathlib import Path
import pickle
import struct
import tarfile
from typing import Dict, Optional, Tuple
import urllib.request

import jax
import jax.numpy as jnp
import numpy as np


DATA_ROOT = Path(__file__).resolve().parents[3] / "data" / "nn_datasets"

FMNIST_URLS = {
    "train_images": [
        "http://fashion-mnist.s3-website.eu-central-1.amazonaws.com/train-images-idx3-ubyte.gz",
        "https://github.com/zalandoresearch/fashion-mnist/raw/master/data/fashion/train-images-idx3-ubyte.gz",
    ],
    "train_labels": [
        "http://fashion-mnist.s3-website.eu-central-1.amazonaws.com/train-labels-idx1-ubyte.gz",
        "https://github.com/zalandoresearch/fashion-mnist/raw/master/data/fashion/train-labels-idx1-ubyte.gz",
    ],
    "test_images": [
        "http://fashion-mnist.s3-website.eu-central-1.amazonaws.com/t10k-images-idx3-ubyte.gz",
        "https://github.com/zalandoresearch/fashion-mnist/raw/master/data/fashion/t10k-images-idx3-ubyte.gz",
    ],
    "test_labels": [
        "http://fashion-mnist.s3-website.eu-central-1.amazonaws.com/t10k-labels-idx1-ubyte.gz",
        "https://github.com/zalandoresearch/fashion-mnist/raw/master/data/fashion/t10k-labels-idx1-ubyte.gz",
    ],
}

CIFAR10_URLS = [
    "https://huggingface.co/datasets/MIT-OL-AI-D/cifar-10-python/resolve/main/cifar-10-python.tar.gz",
    "https://huggingface.co/datasets/liangnanying/cifar-10-python/resolve/main/cifar-10-python.tar.gz",
    "https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz",
]

CIFAR100_URLS = [
    "https://huggingface.co/datasets/nakroy/cifar100-python/resolve/main/cifar-100-python.tar.gz",
    "https://huggingface.co/datasets/xingslong/cifar-100-python/resolve/main/cifar-100-python.tar.gz",
    "https://www.cs.toronto.edu/~kriz/cifar-100-python.tar.gz",
]

SVHN_TAR_URLS = [
    "https://huggingface.co/datasets/djghosh/wds_vtab-svhn_test/resolve/main/test/0.tar",
    "https://huggingface.co/datasets/djghosh/wds_vtab-svhn_test/resolve/main/test/1.tar",
    "https://huggingface.co/datasets/djghosh/wds_vtab-svhn_test/resolve/main/test/2.tar",
]

CIFAR10C_CORRUPTIONS = (
    "brightness",
    "contrast",
    "defocus_blur",
    "elastic_transform",
    "fog",
    "frost",
    "gaussian_noise",
    "glass_blur",
    "impulse_noise",
    "jpeg_compression",
    "motion_blur",
    "pixelate",
    "shot_noise",
    "snow",
    "zoom_blur",
)


@dataclass
class NNDataset:
    """Container for Tier 0/1/2 datasets with permanent integer training IDs 0..n-1."""

    name: str
    is_cifar: bool
    num_classes: int
    n_train: int
    n_val: int
    n_test: int
    train_ids: np.ndarray        # shape (n_train,), values 0..n_train-1
    train_images: jnp.ndarray    # shape (n_train, H, W, C), float32 on device
    train_labels: jnp.ndarray    # shape (n_train,), int32 on device
    val_images: jnp.ndarray      # shape (n_val, H, W, C), float32 on device
    val_labels: jnp.ndarray      # shape (n_val,), int32 on device
    test_images: jnp.ndarray     # shape (n_test, H, W, C), float32 on device
    test_labels: jnp.ndarray     # shape (n_test,), int32 on device
    mean: np.ndarray             # scalar or (1, 1, 1, 3)
    std: np.ndarray              # scalar or (1, 1, 1, 3)
    probe_4096_ids: jnp.ndarray  # shape (4096,), int32 training IDs for stiffness & d_t
    probe_1000_ids: jnp.ndarray  # shape (1000,), int32 training IDs for D_pred & JSD
    split_checksum: str          # SHA-256 hex digest of split indices & labels


def _download_with_fallback(urls: list[str], dest: Path, timeout: int = 60) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    tmp_dest = dest.with_suffix(dest.suffix + ".tmp")
    last_err = None
    for url in urls:
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=timeout) as resp, open(tmp_dest, "wb") as f:
                while True:
                    chunk = resp.read(1024 * 1024)
                    if not chunk:
                        break
                    f.write(chunk)
            os.replace(tmp_dest, dest)
            return dest
        except Exception as e:
            last_err = e
            if tmp_dest.exists():
                tmp_dest.unlink()
    raise RuntimeError(f"Failed to download {dest.name} from {urls}: {last_err}")


def _read_idx_images(gz_path: Path) -> np.ndarray:
    with gzip.open(gz_path, "rb") as f:
        magic, num, rows, cols = struct.unpack(">IIII", f.read(16))
        if magic != 2051:
            raise ValueError(f"Invalid IDX image magic {magic} in {gz_path}")
        buf = f.read()
        data = np.frombuffer(buf, dtype=np.uint8).reshape(num, rows, cols, 1)
    return data


def _read_idx_labels(gz_path: Path) -> np.ndarray:
    with gzip.open(gz_path, "rb") as f:
        magic, num = struct.unpack(">II", f.read(8))
        if magic != 2049:
            raise ValueError(f"Invalid IDX label magic {magic} in {gz_path}")
        buf = f.read()
        labels = np.frombuffer(buf, dtype=np.uint8).reshape(num)
    return labels


def stratified_train_val_split(
    labels: np.ndarray,
    n_train: int,
    n_val: int,
    seed: int = 1729,
) -> Tuple[np.ndarray, np.ndarray, str]:
    """Stratified split of official training set into n_train and n_val using split seed 1729 (§7.1)."""
    num_total = labels.shape[0]
    if n_train + n_val != num_total:
        raise ValueError(f"n_train ({n_train}) + n_val ({n_val}) != total ({num_total})")
    classes = np.unique(labels)
    k = len(classes)
    train_per_class = n_train // k
    val_per_class = n_val // k

    rng = np.random.default_rng(seed)
    train_idx_list = []
    val_idx_list = []
    for c in classes:
        c_idx = np.flatnonzero(labels == c)
        if len(c_idx) != train_per_class + val_per_class:
            raise ValueError(f"Class {c} has {len(c_idx)} items, expected {train_per_class + val_per_class}")
        perm = rng.permutation(c_idx)
        train_idx_list.append(perm[:train_per_class])
        val_idx_list.append(perm[train_per_class:])

    train_idx = np.concatenate(train_idx_list)
    val_idx = np.concatenate(val_idx_list)
    # Shuffle the combined class blocks deterministically with seed 1729 so classes are interleaved
    train_idx = rng.permutation(train_idx).astype(np.int32)
    val_idx = rng.permutation(val_idx).astype(np.int32)

    h = hashlib.sha256()
    h.update(train_idx.tobytes())
    h.update(val_idx.tobytes())
    h.update(labels[train_idx].astype(np.int32).tobytes())
    h.update(labels[val_idx].astype(np.int32).tobytes())
    return train_idx, val_idx, h.hexdigest()


def load_fashion_mnist(
    data_dir: Path = DATA_ROOT,
    split_seed: int = 1729,
    subset_n: Optional[int] = None,
) -> NNDataset:
    """Load Tier 0 FashionMNIST (55,000 train / 5,000 stratified val / 10,000 test; seed 1729)."""
    fmnist_dir = data_dir / "fmnist"
    paths = {
        k: _download_with_fallback(urls, fmnist_dir / Path(urls[0]).name)
        for k, urls in FMNIST_URLS.items()
    }
    raw_train_x = _read_idx_images(paths["train_images"]).astype(np.float32) / 255.0
    raw_train_y = _read_idx_labels(paths["train_labels"]).astype(np.int32)
    raw_test_x = _read_idx_images(paths["test_images"]).astype(np.float32) / 255.0
    raw_test_y = _read_idx_labels(paths["test_labels"]).astype(np.int32)

    train_idx, val_idx, checksum = stratified_train_val_split(
        raw_train_y, n_train=55_000, n_val=5_000, seed=split_seed
    )
    train_x = raw_train_x[train_idx]
    train_y = raw_train_y[train_idx]
    val_x = raw_train_x[val_idx]
    val_y = raw_train_y[val_idx]

    # §7.1: "one mean and sd from the training split"
    mean = np.array(np.mean(train_x, dtype=np.float64), dtype=np.float32)
    std = np.array(np.std(train_x, dtype=np.float64), dtype=np.float32)

    train_x = (train_x - mean) / std
    val_x = (val_x - mean) / std
    test_x = (raw_test_x - mean) / std

    if subset_n is not None:
        train_x = train_x[:subset_n]
        train_y = train_y[:subset_n]

    n_tr = train_x.shape[0]
    probe_rng = np.random.default_rng(split_seed + 1)
    p4096 = probe_rng.choice(n_tr, size=min(4096, n_tr), replace=False).astype(np.int32)
    p1000 = p4096[: min(1000, n_tr)].copy()

    return NNDataset(
        name="fmnist",
        is_cifar=False,
        num_classes=10,
        n_train=n_tr,
        n_val=val_x.shape[0],
        n_test=test_x.shape[0],
        train_ids=np.arange(n_tr, dtype=np.int32),
        train_images=jnp.asarray(train_x, dtype=jnp.float32),
        train_labels=jnp.asarray(train_y, dtype=jnp.int32),
        val_images=jnp.asarray(val_x, dtype=jnp.float32),
        val_labels=jnp.asarray(val_y, dtype=jnp.int32),
        test_images=jnp.asarray(test_x, dtype=jnp.float32),
        test_labels=jnp.asarray(raw_test_y, dtype=jnp.int32),
        mean=mean,
        std=std,
        probe_4096_ids=jnp.asarray(p4096, dtype=jnp.int32),
        probe_1000_ids=jnp.asarray(p1000, dtype=jnp.int32),
        split_checksum=checksum,
    )


def load_cifar10(
    data_dir: Path = DATA_ROOT,
    split_seed: int = 1729,
    subset_n: Optional[int] = None,
) -> NNDataset:
    """Load Tiers 1 & 2 CIFAR-10 (45,000 train / 5,000 stratified val / 10,000 test; seed 1729)."""
    cifar_dir = data_dir / "cifar10"
    tar_path = _download_with_fallback(CIFAR10_URLS, cifar_dir / "cifar-10-python.tar.gz")

    train_batches_x, train_batches_y = [], []
    test_x, test_y = None, None
    with tarfile.open(tar_path, "r:gz") as tar:
        for i in range(1, 6):
            member = tar.extractfile(f"cifar-10-batches-py/data_batch_{i}")
            d = pickle.load(member, encoding="bytes")
            x = d[b"data"].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
            y = np.array(d[b"labels"], dtype=np.int32)
            train_batches_x.append(x)
            train_batches_y.append(y)
        member = tar.extractfile("cifar-10-batches-py/test_batch")
        d = pickle.load(member, encoding="bytes")
        test_x = d[b"data"].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
        test_y = np.array(d[b"labels"], dtype=np.int32)

    raw_train_x = np.concatenate(train_batches_x, axis=0).astype(np.float32) / 255.0
    raw_train_y = np.concatenate(train_batches_y, axis=0).astype(np.int32)
    raw_test_x = test_x.astype(np.float32) / 255.0
    raw_test_y = test_y.astype(np.int32)

    train_idx, val_idx, checksum = stratified_train_val_split(
        raw_train_y, n_train=45_000, n_val=5_000, seed=split_seed
    )
    train_x = raw_train_x[train_idx]
    train_y = raw_train_y[train_idx]
    val_x = raw_train_x[val_idx]
    val_y = raw_train_y[val_idx]

    # §7.1: "per-channel mean and sd from the training split"
    mean = np.mean(train_x, axis=(0, 1, 2), keepdims=True, dtype=np.float64).astype(np.float32)
    std = np.std(train_x, axis=(0, 1, 2), keepdims=True, dtype=np.float64).astype(np.float32)

    train_x = (train_x - mean) / std
    val_x = (val_x - mean) / std
    test_x = (raw_test_x - mean) / std

    if subset_n is not None:
        train_x = train_x[:subset_n]
        train_y = train_y[:subset_n]

    n_tr = train_x.shape[0]
    probe_rng = np.random.default_rng(split_seed + 1)
    p4096 = probe_rng.choice(n_tr, size=min(4096, n_tr), replace=False).astype(np.int32)
    p1000 = p4096[: min(1000, n_tr)].copy()

    return NNDataset(
        name="cifar10",
        is_cifar=True,
        num_classes=10,
        n_train=n_tr,
        n_val=val_x.shape[0],
        n_test=test_x.shape[0],
        train_ids=np.arange(n_tr, dtype=np.int32),
        train_images=jnp.asarray(train_x, dtype=jnp.float32),
        train_labels=jnp.asarray(train_y, dtype=jnp.int32),
        val_images=jnp.asarray(val_x, dtype=jnp.float32),
        val_labels=jnp.asarray(val_y, dtype=jnp.int32),
        test_images=jnp.asarray(test_x, dtype=jnp.float32),
        test_labels=jnp.asarray(raw_test_y, dtype=jnp.int32),
        mean=mean,
        std=std,
        probe_4096_ids=jnp.asarray(p4096, dtype=jnp.int32),
        probe_1000_ids=jnp.asarray(p1000, dtype=jnp.int32),
        split_checksum=checksum,
    )


def augment_cifar_single(image: jnp.ndarray, ex_key: jax.Array) -> jnp.ndarray:
    """Random crop (pad 4) and horizontal flip for one (32, 32, 3) image given its per-example key."""
    k_crop, k_flip = jax.random.split(ex_key)
    padded = jnp.pad(image, ((4, 4), (4, 4), (0, 0)), mode="constant", constant_values=0.0)
    offsets = jax.random.randint(k_crop, shape=(2,), minval=0, maxval=9)
    cropped = jax.lax.dynamic_slice(padded, (offsets[0], offsets[1], 0), (32, 32, 3))
    do_flip = jax.random.bernoulli(k_flip, p=jnp.float32(0.5))
    flipped = jnp.where(do_flip, cropped[:, ::-1, :], cropped)
    return flipped


def augment_cifar_batch(
    images: jnp.ndarray,
    ids: jnp.ndarray,
    aug_key: jax.Array,
    per_example_seeds: Optional[jnp.ndarray] = None,
) -> jnp.ndarray:
    """Vectorized CIFAR augmentation on GPU (§2.7, §4.7, §8.6).
    Each example's random crop+flip is keyed by fold_in(aug_key, seed_m), where seed_m defaults to ids[m].
    Thus:
      - Current and reference control-variate terms sharing (C, aug_key) receive identical augmented images.
      - Permuting the batch order along with ids/per_example_seeds preserves exact per-example augmentations.
    """
    seeds = ids if per_example_seeds is None else per_example_seeds
    ex_keys = jax.vmap(lambda s: jax.random.fold_in(aug_key, s))(seeds)
    return jax.vmap(augment_cifar_single)(images, ex_keys)


def load_cifar100_test(
    cifar10_mean: np.ndarray,
    cifar10_std: np.ndarray,
    data_dir: Path = DATA_ROOT,
) -> jnp.ndarray:
    """Load CIFAR-100 test images (10,000, 32, 32, 3) normalized with CIFAR-10 train mean/std for OOD (§6.1)."""
    cifar100_dir = data_dir / "cifar100"
    tar_path = _download_with_fallback(CIFAR100_URLS, cifar100_dir / "cifar-100-python.tar.gz")
    with tarfile.open(tar_path, "r:gz") as tar:
        member = tar.extractfile("cifar-100-python/test")
        d = pickle.load(member, encoding="bytes")
        test_x = d[b"data"].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
    raw_test_x = test_x.astype(np.float32) / 255.0
    norm_x = (raw_test_x - cifar10_mean) / cifar10_std
    return jnp.asarray(norm_x, dtype=jnp.float32)


def load_svhn_test(
    cifar10_mean: np.ndarray,
    cifar10_std: np.ndarray,
    data_dir: Path = DATA_ROOT,
) -> jnp.ndarray:
    """Load SVHN test images (26,032, 32, 32, 3) normalized with CIFAR-10 train mean/std for OOD (§6.1)."""
    from PIL import Image

    svhn_dir = data_dir / "svhn"
    cache_npy = svhn_dir / "svhn_test_uint8.npy"
    if cache_npy.exists():
        imgs_u8 = np.load(cache_npy)
    else:
        imgs_list = []
        for idx, url in enumerate(SVHN_TAR_URLS):
            tar_path = _download_with_fallback([url], svhn_dir / f"test_{idx}.tar")
            with tarfile.open(tar_path, "r") as tar:
                members = sorted(
                    [m for m in tar.getmembers() if m.name.endswith((".jpg", ".png", ".jpeg", ".webp"))],
                    key=lambda m: m.name,
                )
                for m in members:
                    f = tar.extractfile(m)
                    img = Image.open(io.BytesIO(f.read())).convert("RGB")
                    if img.size != (32, 32):
                        img = img.resize((32, 32), Image.BILINEAR)
                    imgs_list.append(np.asarray(img, dtype=np.uint8))
        imgs_u8 = np.stack(imgs_list, axis=0)
        np.save(cache_npy, imgs_u8)

    raw_x = imgs_u8.astype(np.float32) / 255.0
    norm_x = (raw_x - cifar10_mean) / cifar10_std
    return jnp.asarray(norm_x, dtype=jnp.float32)


# ---------------------------------------------------------------------------
# Handoff §3, §5, §7: Stratified Validation Subdivision & Two-Stream Host Loaders
# ---------------------------------------------------------------------------

def _sha256_arrays(*arrays: np.ndarray) -> str:
    h = hashlib.sha256()
    for arr in arrays:
        a = np.ascontiguousarray(arr)
        h.update(str(a.shape).encode("utf-8"))
        h.update(str(a.dtype).encode("utf-8"))
        h.update(a.tobytes())
    return h.hexdigest()


def stratified_fmnist_val_subdivision(
    val_labels: np.ndarray,
    seed: int = 1729,
) -> Dict[str, Any]:
    """Reproducible stratified subdivision of the 5,000 validation examples (§5):
      - 1,024 for calibration / DE checkpoint selection (cal_1024)
      - 1,928 for validation curves (curve_1928)
      - 2,048 for held-out tracker checks (heldout_2048)
      - 256 fixed stratified diagnostic subset within cal_1024 (audit_256)
    """
    n_val = int(val_labels.shape[0])
    if n_val != 5_000:
        raise ValueError(f"Expected 5,000 validation examples, got {n_val}")

    classes = np.unique(val_labels)
    if len(classes) != 10:
        raise ValueError(f"Expected 10 classes, got {len(classes)}")

    # Exact per-class counts summing to 1024, 1928, 2048 (and 500 per class):
    # cal_1024: 4 classes with 103, 6 classes with 102 -> 412 + 612 = 1024
    # heldout_2048: 2 classes with 204, 8 classes with 205 -> 408 + 1640 = 2048
    # curve_1928: remainder 500 - cal - heldout -> 1928
    # audit_256 (within cal_1024): 6 classes with 26, 4 classes with 25 -> 156 + 100 = 256
    cal_counts = [103 if c < 4 else 102 for c in range(10)]
    held_counts = [204 if c < 2 else 205 for c in range(10)]
    audit_counts = [26 if c < 6 else 25 for c in range(10)]

    rng = np.random.default_rng(seed + 100)
    cal_list = []
    curve_list = []
    held_list = []

    for c_idx, c in enumerate(classes):
        c_pos = np.flatnonzero(val_labels == c)
        if len(c_pos) != 500:
            raise ValueError(f"Class {c} has {len(c_pos)} val examples, expected 500")
        perm = rng.permutation(c_pos)
        n_cal = cal_counts[c_idx]
        n_held = held_counts[c_idx]
        cal_list.append(perm[:n_cal])
        held_list.append(perm[n_cal : n_cal + n_held])
        curve_list.append(perm[n_cal + n_held :])

    cal_1024_idx = rng.permutation(np.concatenate(cal_list)).astype(np.int32)
    heldout_2048_idx = rng.permutation(np.concatenate(held_list)).astype(np.int32)
    curve_1928_idx = rng.permutation(np.concatenate(curve_list)).astype(np.int32)

    assert cal_1024_idx.shape == (1024,)
    assert curve_1928_idx.shape == (1928,)
    assert heldout_2048_idx.shape == (2048,)

    # Stratified 256-example audit subset inside cal_1024
    cal_labels = val_labels[cal_1024_idx]
    audit_in_cal_list = []
    for c_idx, c in enumerate(classes):
        c_rel = np.flatnonzero(cal_labels == c)
        perm_rel = rng.permutation(c_rel)
        audit_in_cal_list.append(perm_rel[: audit_counts[c_idx]])
    audit_256_in_cal_idx = np.sort(np.concatenate(audit_in_cal_list)).astype(np.int32)
    audit_256_idx = cal_1024_idx[audit_256_in_cal_idx].astype(np.int32)
    assert audit_256_idx.shape == (256,)

    return {
        "cal_1024_idx": cal_1024_idx,
        "curve_1928_idx": curve_1928_idx,
        "heldout_2048_idx": heldout_2048_idx,
        "audit_256_idx": audit_256_idx,
        "audit_256_in_cal_idx": audit_256_in_cal_idx,
        "hashes": {
            "cal_1024": _sha256_arrays(cal_1024_idx, val_labels[cal_1024_idx]),
            "curve_1928": _sha256_arrays(curve_1928_idx, val_labels[curve_1928_idx]),
            "heldout_2048": _sha256_arrays(heldout_2048_idx, val_labels[heldout_2048_idx]),
            "audit_256": _sha256_arrays(audit_256_idx, val_labels[audit_256_idx]),
        },
    }


class HostArrayBatchSource:
    """Bounded host-memory or memory-mapped batch source (§5, §7).
    Never places the full dataset on the JAX device; returns only bounded (x_batch, y_batch) tensors.
    """

    def __init__(self, images: np.ndarray, labels: np.ndarray, name: str = "host_array"):
        self.images = images  # np.ndarray or np.memmap on host
        self.labels = labels  # np.ndarray or np.memmap on host
        self.n_rows = int(images.shape[0])
        self.image_shape = tuple(int(d) for d in images.shape[1:])
        self.name = name

    def get_batch_by_indices(self, indices: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        idx = np.asarray(indices, dtype=np.int64)
        x_b = np.asarray(self.images[idx], dtype=np.float32)
        y_b = np.asarray(self.labels[idx], dtype=np.int32)
        return x_b, y_b

    def sample_fresh_batch(self, key: np.ndarray, batch_size: int) -> Tuple[np.ndarray, np.ndarray]:
        jk = jnp.asarray(key, dtype=jnp.uint32)
        idx = np.asarray(
            jax.random.randint(jk, shape=(int(batch_size),), minval=0, maxval=self.n_rows, dtype=jnp.int32),
            dtype=np.int64,
        )
        return self.get_batch_by_indices(idx)


class StatelessGeneratorBatchSource:
    """Stateless finite procedural generator (§7 Gate 2: Data-size independence).
    Drawing an index in [0, n_rows) deterministically regenerates its example on the fly;
    no O(n_rows) array is ever allocated in host RAM or device memory.
    Only (x_batch, y_batch) reach the trainer.
    """

    def __init__(
        self,
        n_rows: int,
        image_shape: Tuple[int, ...] = (28, 28, 1),
        num_classes: int = 10,
        seed: int = 1729,
        noise_scale: float = 0.5,
    ):
        self.n_rows = int(n_rows)
        self.image_shape = tuple(int(d) for d in image_shape)
        self.num_classes = int(num_classes)
        self.seed = int(seed)
        self.noise_scale = float(noise_scale)
        self.name = f"stateless_gen_{self.n_rows}"

        d_in = int(np.prod(self.image_shape))
        rng = np.random.default_rng(self.seed)
        # Fixed class prototypes / linear generating logits of size O(d_in * K), independent of n_rows
        self.w_gen = rng.normal(0.0, 1.0 / math.sqrt(float(d_in)), size=(d_in, self.num_classes)).astype(np.float32)
        self.b_gen = np.zeros((self.num_classes,), dtype=np.float32)
        self._base_key = jax.random.PRNGKey(self.seed + 99_999)
        self._d_in = d_in

        @jax.jit
        def _gen_from_indices(indices_arr: jnp.ndarray) -> Tuple[jnp.ndarray, jnp.ndarray]:
            def _one(idx_val: jnp.ndarray):
                k_row = jax.random.fold_in(self._base_key, idx_val)
                k_x, k_y = jax.random.split(k_row)
                x_flat = jax.random.normal(k_x, shape=(self._d_in,), dtype=jnp.float32)
                logits = (x_flat @ jnp.asarray(self.w_gen)) + jnp.asarray(self.b_gen)
                y_val = jax.random.categorical(k_y, logits / jnp.float32(max(self.noise_scale, 1e-3))).astype(jnp.int32)
                return x_flat.reshape(self.image_shape), y_val

            return jax.vmap(_one)(indices_arr)

        self._gen_fn = _gen_from_indices

    def get_batch_by_indices(self, indices: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        idx_mod = np.mod(np.asarray(indices, dtype=np.int64), self.n_rows).astype(np.int32)
        x_b, y_b = self._gen_fn(jnp.asarray(idx_mod, dtype=jnp.int32))
        return np.asarray(x_b, dtype=np.float32), np.asarray(y_b, dtype=np.int32)

    def sample_fresh_batch(self, key: np.ndarray, batch_size: int) -> Tuple[np.ndarray, np.ndarray]:
        jk = jnp.asarray(key, dtype=jnp.uint32)
        idx = np.asarray(
            jax.random.randint(jk, shape=(int(batch_size),), minval=0, maxval=self.n_rows, dtype=jnp.int32),
            dtype=np.int64,
        )
        return self.get_batch_by_indices(idx)


class FreshStreamBatchSource:
    """ID-free IID synthetic classification stream with known generating logits (§3, §7 Gate 1 & Gate 2).
    Generates fresh observations directly from the stream PRNG key without example IDs.
    """

    def __init__(
        self,
        n_rows_nominal: int = 55_000,
        image_shape: Tuple[int, ...] = (4, 4, 1),
        num_classes: int = 4,
        seed: int = 1729,
        temperature: float = 0.5,
    ):
        self.n_rows = int(n_rows_nominal)
        self.image_shape = tuple(int(d) for d in image_shape)
        self.num_classes = int(num_classes)
        self.seed = int(seed)
        self.temperature = float(temperature)
        self.name = "fresh_iid_stream"

        d_in = int(np.prod(self.image_shape))
        rng = np.random.default_rng(self.seed)
        self.w_true = rng.normal(0.0, 1.5 / math.sqrt(float(d_in)), size=(d_in, self.num_classes)).astype(np.float32)
        self.b_true = rng.normal(0.0, 0.2, size=(self.num_classes,)).astype(np.float32)
        self._d_in = d_in

        @jax.jit
        def _gen_fresh(k_batch: jax.Array, bsz_arr: jnp.ndarray) -> Tuple[jnp.ndarray, jnp.ndarray]:
            def _one(i_val: jnp.ndarray):
                ki = jax.random.fold_in(k_batch, i_val)
                kx, ky = jax.random.split(ki)
                x_flat = jax.random.normal(kx, shape=(self._d_in,), dtype=jnp.float32)
                logits = (x_flat @ jnp.asarray(self.w_true)) + jnp.asarray(self.b_true)
                y_val = jax.random.categorical(ky, logits / jnp.float32(max(self.temperature, 1e-3))).astype(jnp.int32)
                return x_flat.reshape(self.image_shape), y_val

            return jax.vmap(_one)(bsz_arr)

        @jax.jit
        def _gen_fresh_multi(k_batches: jax.Array, bsz_arr: jnp.ndarray) -> Tuple[jnp.ndarray, jnp.ndarray]:
            return jax.vmap(lambda kb: _gen_fresh(kb, bsz_arr))(k_batches)

        self._gen_fresh_fn = _gen_fresh
        self._gen_fresh_multi_fn = _gen_fresh_multi

    def true_log_probs(self, x: np.ndarray) -> np.ndarray:
        """Return exact generating log-probabilities log p_true(c | x) of shape (batch, num_classes)."""
        bsz = x.shape[0]
        x_flat = np.asarray(x, dtype=np.float64).reshape(bsz, self._d_in)
        logits = (x_flat @ self.w_true.astype(np.float64)) + self.b_true.astype(np.float64)[None, :]
        scaled = logits / max(self.temperature, 1e-3)
        scaled = scaled - np.max(scaled, axis=-1, keepdims=True)
        log_z = np.log(np.sum(np.exp(scaled), axis=-1, keepdims=True))
        return scaled - log_z

    def sample_fresh_batch(self, key: np.ndarray, batch_size: int) -> Tuple[np.ndarray, np.ndarray]:
        jk = jnp.asarray(key, dtype=jnp.uint32)
        ar = jnp.arange(int(batch_size), dtype=jnp.int32)
        x_b, y_b = self._gen_fresh_fn(jk, ar)
        return np.asarray(x_b, dtype=np.float32), np.asarray(y_b, dtype=np.int32)

    def sample_fresh_particle_batches(self, keys: np.ndarray, batch_size: int) -> Tuple[np.ndarray, np.ndarray]:
        jks = jnp.asarray(keys, dtype=jnp.uint32)
        ar = jnp.arange(int(batch_size), dtype=jnp.int32)
        x_b, y_b = self._gen_fresh_multi_fn(jks, ar)
        return np.asarray(x_b, dtype=np.float32), np.asarray(y_b, dtype=np.int32)

    def get_batch_by_indices(self, indices: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        # Fallback if indexed: deterministic fold_in per index
        base_k = jax.random.PRNGKey(self.seed + 77_777)
        idx_j = jnp.asarray(indices, dtype=jnp.int32)
        x_b, y_b = self._gen_fresh_fn(base_k, idx_j)
        return np.asarray(x_b, dtype=np.float32), np.asarray(y_b, dtype=np.int32)


class TwoStreamBatchLoader:
    """Independently seeded uniform-with-replacement samplers for particle moves (B_theta)
    and tracker updates (B_z) (§3, §5, §7).
    Each particle j=0..N-1 has its own independent particle-data stream.
    Only bounded input and label batches (x, y) are returned to the trainer.
    """

    def __init__(
        self,
        source: HostArrayBatchSource | StatelessGeneratorBatchSource | FreshStreamBatchSource,
        n_particles: int,
        seed: int = 11,
        use_id_free_draws: bool = False,
        particle_data_keys: Optional[np.ndarray] = None,
        particle_positions: Optional[np.ndarray] = None,
        tracker_data_key: Optional[np.ndarray] = None,
        tracker_position: int = 0,
    ):
        self.source = source
        self.n_particles = int(n_particles)
        self.seed = int(seed)
        self.use_id_free_draws = bool(use_id_free_draws or isinstance(source, FreshStreamBatchSource))

        root = jax.random.PRNGKey(3_000_000 * int(seed) + 17)
        k_p_root, k_z_root = jax.random.split(root, 2)

        if particle_data_keys is None:
            p_keys = jax.random.split(k_p_root, self.n_particles)
            self.particle_data_keys = np.array(p_keys, dtype=np.uint32, copy=True)
        else:
            self.particle_data_keys = np.array(particle_data_keys, dtype=np.uint32, copy=True)

        if particle_positions is None:
            self.particle_positions = np.zeros((self.n_particles,), dtype=np.int64)
        else:
            self.particle_positions = np.array(particle_positions, dtype=np.int64, copy=True)

        if tracker_data_key is None:
            self.tracker_data_key = np.array(k_z_root, dtype=np.uint32, copy=True)
        else:
            self.tracker_data_key = np.array(tracker_data_key, dtype=np.uint32, copy=True)

        self.tracker_position = int(tracker_position)

    def get_state(self) -> Dict[str, Any]:
        return {
            "particle_data_keys": self.particle_data_keys.copy(),
            "particle_positions": self.particle_positions.copy(),
            "tracker_data_key": self.tracker_data_key.copy(),
            "tracker_position": int(self.tracker_position),
        }

    def set_state(
        self,
        particle_data_keys: np.ndarray,
        particle_positions: np.ndarray,
        tracker_data_key: np.ndarray,
        tracker_position: int,
    ) -> None:
        self.particle_data_keys = np.array(particle_data_keys, dtype=np.uint32, copy=True)
        self.particle_positions = np.array(particle_positions, dtype=np.int64, copy=True)
        self.tracker_data_key = np.array(tracker_data_key, dtype=np.uint32, copy=True)
        self.tracker_position = int(tracker_position)

    def sample_particle_batches(self, b_theta: int) -> Tuple[np.ndarray, np.ndarray]:
        """Draw independent uniform-with-replacement minibatch B_{theta, j} of size b_theta for each particle j=0..N-1.
        Returns (x_particles, y_particles) of shapes (N, b_theta, H, W, C) and (N, b_theta).
        """
        bsz = int(b_theta)
        n_rows = int(self.source.n_rows)
        keys_jnp = jnp.asarray(self.particle_data_keys, dtype=jnp.uint32)
        pairs = jax.vmap(jax.random.split)(keys_jnp)  # (N, 2, 2)
        k_use = np.asarray(pairs[:, 0, :], dtype=np.uint32)
        self.particle_data_keys = np.array(pairs[:, 1, :], dtype=np.uint32, copy=True)
        self.particle_positions += 1

        if self.use_id_free_draws:
            if hasattr(self.source, "sample_fresh_particle_batches"):
                return self.source.sample_fresh_particle_batches(k_use, bsz)
            xs, ys = [], []
            for j in range(self.n_particles):
                xj, yj = self.source.sample_fresh_batch(k_use[j], bsz)
                xs.append(xj)
                ys.append(yj)
            return np.stack(xs, axis=0), np.stack(ys, axis=0)

        idx_bank = np.asarray(
            jax.vmap(
                lambda k: jax.random.randint(k, shape=(bsz,), minval=0, maxval=n_rows, dtype=jnp.int32)
            )(jnp.asarray(k_use, dtype=jnp.uint32)),
            dtype=np.int64,
        )  # (N, bsz)
        flat_idx = idx_bank.reshape(-1)
        x_flat, y_flat = self.source.get_batch_by_indices(flat_idx)
        x_out = x_flat.reshape((self.n_particles, bsz) + self.source.image_shape)
        y_out = y_flat.reshape((self.n_particles, bsz))
        return x_out, y_out

    def sample_tracker_batch(self, b_z: int) -> Tuple[np.ndarray, np.ndarray]:
        """Draw an independent uniform-with-replacement minibatch B_z of size b_z for tracker fitting.
        Returns (x_z, y_z) of shapes (b_z, H, W, C) and (b_z,).
        """
        bsz = int(b_z)
        n_rows = int(self.source.n_rows)
        kt = jnp.asarray(self.tracker_data_key, dtype=jnp.uint32)
        k_use, k_next = jax.random.split(kt)
        self.tracker_data_key = np.array(k_next, dtype=np.uint32, copy=True)
        self.tracker_position += 1

        if self.use_id_free_draws:
            return self.source.sample_fresh_batch(np.asarray(k_use, dtype=np.uint32), bsz)

        idx_z = np.asarray(
            jax.random.randint(k_use, shape=(bsz,), minval=0, maxval=n_rows, dtype=jnp.int32),
            dtype=np.int64,
        )
        return self.source.get_batch_by_indices(idx_z)


@dataclass
class HostFashionMNISTSplits:
    """Host-backed / mmap FashionMNIST splits with sealed test set and stratified 5,000-val subdivision (§5)."""

    n_train: int
    n_val: int
    n_test: int
    num_classes: int
    mean: float
    std: float
    train_source: HostArrayBatchSource
    val_x: np.ndarray
    val_y: np.ndarray
    cal_1024_x: np.ndarray
    cal_1024_y: np.ndarray
    curve_1928_x: np.ndarray
    curve_1928_y: np.ndarray
    heldout_2048_x: np.ndarray
    heldout_2048_y: np.ndarray
    audit_256_x: np.ndarray
    audit_256_y: np.ndarray
    cal_1024_idx: np.ndarray
    curve_1928_idx: np.ndarray
    heldout_2048_idx: np.ndarray
    audit_256_idx: np.ndarray
    audit_256_in_cal_idx: np.ndarray
    split_checksum: str
    split_hashes: Dict[str, str]
    mmap_dir: Path
    _test_x_sealed: np.ndarray
    _test_y_sealed: np.ndarray
    test_sealed: bool = True

    def get_test_split(self, unseal_override: bool = False) -> Tuple[np.ndarray, np.ndarray]:
        if self.test_sealed and not unseal_override:
            raise PermissionError(
                "Test set is sealed for the diagnostic night (handoff §5, §9). Do not evaluate test labels."
            )
        return self._test_x_sealed, self._test_y_sealed

    @property
    def cal_1024_hash(self) -> str:
        return self.split_hashes["cal_1024"]

    @property
    def curve_1928_hash(self) -> str:
        return self.split_hashes["curve_1928"]

    @property
    def heldout_2048_hash(self) -> str:
        return self.split_hashes["heldout_2048"]

    @property
    def audit_256_hash(self) -> str:
        return self.split_hashes["audit_256"]


def load_host_fashion_mnist_splits(
    data_dir: Path = DATA_ROOT,
    split_seed: int = 1729,
    use_mmap: bool = True,
    seed: Optional[int] = None,
) -> HostFashionMNISTSplits:
    """Prepare or load pre-split memory-mapped FashionMNIST on the host (§5).
    Preserves the stratified 55,000 / 5,000 / 10,000 split (seed 1729), train-set normalization,
    and subdivides the 5,000 validation examples into 1,024 / 1,928 / 2,048 (plus 256 audit).
    """
    if seed is not None:
        split_seed = int(seed)
    fmnist_dir = data_dir / "fmnist"
    paths = {
        k: _download_with_fallback(urls, fmnist_dir / Path(urls[0]).name)
        for k, urls in FMNIST_URLS.items()
    }
    raw_train_x = _read_idx_images(paths["train_images"]).astype(np.float32) / 255.0
    raw_train_y = _read_idx_labels(paths["train_labels"]).astype(np.int32)
    raw_test_x = _read_idx_images(paths["test_images"]).astype(np.float32) / 255.0
    raw_test_y = _read_idx_labels(paths["test_labels"]).astype(np.int32)

    train_idx, val_idx, checksum = stratified_train_val_split(
        raw_train_y, n_train=55_000, n_val=5_000, seed=split_seed
    )
    train_x = raw_train_x[train_idx]
    train_y = raw_train_y[train_idx]
    val_x = raw_train_x[val_idx]
    val_y = raw_train_y[val_idx]

    mean = float(np.mean(train_x, dtype=np.float64))
    std = float(np.std(train_x, dtype=np.float64))
    mean_f32 = np.float32(mean)
    std_f32 = np.float32(std)

    train_x = ((train_x - mean_f32) / std_f32).astype(np.float32)
    val_x = ((val_x - mean_f32) / std_f32).astype(np.float32)
    test_x = ((raw_test_x - mean_f32) / std_f32).astype(np.float32)

    subdiv = stratified_fmnist_val_subdivision(val_y, seed=split_seed)
    cal_idx = subdiv["cal_1024_idx"]
    curve_idx = subdiv["curve_1928_idx"]
    held_idx = subdiv["heldout_2048_idx"]
    audit_idx = subdiv["audit_256_idx"]
    audit_in_cal_idx = subdiv["audit_256_in_cal_idx"]

    mmap_dir = fmnist_dir / f"presplit_seed{split_seed}"
    mmap_dir.mkdir(parents=True, exist_ok=True)
    train_x_path = mmap_dir / "train_x.npy"
    train_y_path = mmap_dir / "train_y.npy"
    if not train_x_path.exists() or not train_y_path.exists():
        np.save(train_x_path, train_x)
        np.save(train_y_path, train_y)

    if use_mmap:
        train_x_host = np.load(train_x_path, mmap_mode="r")
        train_y_host = np.load(train_y_path, mmap_mode="r")
    else:
        train_x_host = train_x
        train_y_host = train_y

    split_hashes = {
        "train_val_split_checksum": checksum,
        "train_55000_labels": _sha256_arrays(train_idx, train_y),
        "val_5000_labels": _sha256_arrays(val_idx, val_y),
        "cal_1024": subdiv["hashes"]["cal_1024"],
        "curve_1928": subdiv["hashes"]["curve_1928"],
        "heldout_2048": subdiv["hashes"]["heldout_2048"],
        "audit_256": subdiv["hashes"]["audit_256"],
        "test_10000_sealed": _sha256_arrays(raw_test_y),
    }

    return HostFashionMNISTSplits(
        n_train=55_000,
        n_val=5_000,
        n_test=10_000,
        num_classes=10,
        mean=mean,
        std=std,
        train_source=HostArrayBatchSource(train_x_host, train_y_host, name="fmnist_train_mmap"),
        val_x=val_x,
        val_y=val_y,
        cal_1024_x=val_x[cal_idx],
        cal_1024_y=val_y[cal_idx],
        curve_1928_x=val_x[curve_idx],
        curve_1928_y=val_y[curve_idx],
        heldout_2048_x=val_x[held_idx],
        heldout_2048_y=val_y[held_idx],
        audit_256_x=val_x[audit_idx],
        audit_256_y=val_y[audit_idx],
        cal_1024_idx=cal_idx,
        curve_1928_idx=curve_idx,
        heldout_2048_idx=held_idx,
        audit_256_idx=audit_idx,
        audit_256_in_cal_idx=audit_in_cal_idx,
        split_checksum=checksum,
        split_hashes=split_hashes,
        mmap_dir=mmap_dir,
        _test_x_sealed=test_x,
        _test_y_sealed=raw_test_y,
        test_sealed=True,
    )


@dataclass
class HeterogeneousFashionMNISTSplits(HostFashionMNISTSplits):
    """4-domain heterogeneous FashionMNIST splits for Experiment F3-B (v7 §6.1).
    No domain label is ever exposed by `train_source` (which returns only (x_batch, y_batch)).
    Validation domain arrays are stored purely for post-hoc evaluation of R_{j, domain} (v7 §6.2).
    """

    val_domains: Optional[np.ndarray] = None
    cal_1024_domains: Optional[np.ndarray] = None
    curve_1928_domains: Optional[np.ndarray] = None
    heldout_2048_domains: Optional[np.ndarray] = None
    audit_256_domains: Optional[np.ndarray] = None
    _test_domains_sealed: Optional[np.ndarray] = None


def _apply_four_domain_transforms(images: np.ndarray, domains: np.ndarray) -> np.ndarray:
    """Apply the 4 deterministic orientation + polarity transforms (v7 §6.1):
      - Domain 0: 0 deg upright positive (x)
      - Domain 1: 90 deg clockwise rotated (rot90 k=-1)
      - Domain 2: 180 deg inverted + polarity inversion (-rot90 k=2)
      - Domain 3: 270 deg clockwise rotated + polarity inversion (-rot90 k=1)
    """
    out = np.empty_like(images, dtype=np.float32)
    m0 = domains == 0
    m1 = domains == 1
    m2 = domains == 2
    m3 = domains == 3
    if np.any(m0):
        out[m0] = images[m0]
    if np.any(m1):
        out[m1] = np.rot90(images[m1], k=-1, axes=(1, 2))
    if np.any(m2):
        out[m2] = -np.rot90(images[m2], k=2, axes=(1, 2))
    if np.any(m3):
        out[m3] = -np.rot90(images[m3], k=1, axes=(1, 2))
    return out


def _assign_balanced_domains(labels: np.ndarray, seed: int) -> np.ndarray:
    """Assign balanced 25% domain IDs in {0, 1, 2, 3} stratified within each class."""
    rng = np.random.default_rng(seed)
    domains = np.zeros(labels.shape[0], dtype=np.int32)
    for c in np.unique(labels):
        c_idx = np.flatnonzero(labels == c)
        base_doms = np.arange(len(c_idx), dtype=np.int32) % 4
        domains[c_idx] = rng.permutation(base_doms)
    return domains


def load_fmnist_heterogeneous_splits(
    data_dir: Path = DATA_ROOT,
    split_seed: int = 1729,
    domain_seed: int = 2026,
    use_mmap: bool = True,
) -> HeterogeneousFashionMNISTSplits:
    """Construct the 4-domain heterogeneous FashionMNIST benchmark for Experiment F3-B (v7 §6.1)."""
    base = load_host_fashion_mnist_splits(data_dir=data_dir, split_seed=split_seed, use_mmap=False)
    train_x_raw = np.asarray(base.train_source.images, dtype=np.float32)
    train_y = np.asarray(base.train_source.labels, dtype=np.int32)

    train_domains = _assign_balanced_domains(train_y, seed=domain_seed)
    val_domains = _assign_balanced_domains(base.val_y, seed=domain_seed + 1)
    test_domains = _assign_balanced_domains(base._test_y_sealed, seed=domain_seed + 2)

    het_train_x = _apply_four_domain_transforms(train_x_raw, train_domains)
    het_val_x = _apply_four_domain_transforms(base.val_x, val_domains)
    het_test_x = _apply_four_domain_transforms(base._test_x_sealed, test_domains)

    het_mmap_dir = base.mmap_dir / f"heterogeneous_dom{domain_seed}"
    het_mmap_dir.mkdir(parents=True, exist_ok=True)
    tx_path = het_mmap_dir / "train_x.npy"
    ty_path = het_mmap_dir / "train_y.npy"
    if not tx_path.exists() or not ty_path.exists():
        np.save(tx_path, het_train_x)
        np.save(ty_path, train_y)

    if use_mmap:
        tx_host = np.load(tx_path, mmap_mode="r")
        ty_host = np.load(ty_path, mmap_mode="r")
    else:
        tx_host = het_train_x
        ty_host = train_y

    cal_idx = base.cal_1024_idx
    curve_idx = base.curve_1928_idx
    held_idx = base.heldout_2048_idx
    audit_idx = base.audit_256_idx

    return HeterogeneousFashionMNISTSplits(
        n_train=base.n_train,
        n_val=base.n_val,
        n_test=base.n_test,
        num_classes=base.num_classes,
        mean=base.mean,
        std=base.std,
        train_source=HostArrayBatchSource(tx_host, ty_host, name="fmnist_heterogeneous_mmap"),
        val_x=het_val_x,
        val_y=base.val_y,
        cal_1024_x=het_val_x[cal_idx],
        cal_1024_y=base.val_y[cal_idx],
        curve_1928_x=het_val_x[curve_idx],
        curve_1928_y=base.val_y[curve_idx],
        heldout_2048_x=het_val_x[held_idx],
        heldout_2048_y=base.val_y[held_idx],
        audit_256_x=het_val_x[audit_idx],
        audit_256_y=base.val_y[audit_idx],
        cal_1024_idx=cal_idx,
        curve_1928_idx=curve_idx,
        heldout_2048_idx=held_idx,
        audit_256_idx=audit_idx,
        audit_256_in_cal_idx=base.audit_256_in_cal_idx,
        split_checksum=base.split_checksum,
        split_hashes=base.split_hashes,
        mmap_dir=het_mmap_dir,
        _test_x_sealed=het_test_x,
        _test_y_sealed=base._test_y_sealed,
        test_sealed=True,
        val_domains=val_domains,
        cal_1024_domains=val_domains[cal_idx],
        curve_1928_domains=val_domains[curve_idx],
        heldout_2048_domains=val_domains[held_idx],
        audit_256_domains=val_domains[audit_idx],
        _test_domains_sealed=test_domains,
    )


@dataclass
class HostCIFAR100Splits:
    """Host-backed CIFAR-100 splits (K=100, seed=1729):
      - n_train = 45,000 stratified (450/class)
      - n_val = 5,000 stratified (50/class), subdivided stratified into cal_1024 + eval_3976
      - n_test = 10,000 official test set (sealed until post-ep300 evaluation)
    """

    n_train: int
    n_val: int
    n_test: int
    num_classes: int
    mean: np.ndarray            # (1, 1, 1, 3) float32
    std: np.ndarray             # (1, 1, 1, 3) float32
    train_source: HostArrayBatchSource
    val_5000_x: np.ndarray
    val_5000_y: np.ndarray
    cal_1024_x: np.ndarray
    cal_1024_y: np.ndarray
    eval_3976_x: np.ndarray
    eval_3976_y: np.ndarray
    cal_1024_idx: np.ndarray
    eval_3976_idx: np.ndarray
    split_checksum: str
    split_hashes: Dict[str, str]
    _test_x_sealed: np.ndarray
    _test_y_sealed: np.ndarray
    test_sealed: bool = True

    def get_test_split(self, unseal_override: bool = False) -> Tuple[np.ndarray, np.ndarray]:
        if self.test_sealed and not unseal_override:
            raise PermissionError(
                "CIFAR-100 official test_10000 split is sealed until post-ep300 evaluation."
            )
        return self._test_x_sealed, self._test_y_sealed


def load_host_cifar100_splits(
    data_dir: Path = DATA_ROOT,
    split_seed: int = 1729,
) -> HostCIFAR100Splits:
    """Load CIFAR-100 (K=100), stratified split (seed=1729) into 45,000 train,
    5,000 val (cal_1024 + eval_3976), and 10,000 sealed test, normalized by
    training per-channel mean and SD.
    """
    cifar100_dir = data_dir / "cifar100"
    tar_path = _download_with_fallback(CIFAR100_URLS, cifar100_dir / "cifar-100-python.tar.gz")

    with tarfile.open(tar_path, "r:gz") as tar:
        tr_member = tar.extractfile("cifar-100-python/train")
        tr_d = pickle.load(tr_member, encoding="bytes")
        raw_train_x = tr_d[b"data"].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1).astype(np.float32) / 255.0
        raw_train_y = np.asarray(tr_d[b"fine_labels"], dtype=np.int32)

        te_member = tar.extractfile("cifar-100-python/test")
        te_d = pickle.load(te_member, encoding="bytes")
        raw_test_x = te_d[b"data"].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1).astype(np.float32) / 255.0
        raw_test_y = np.asarray(te_d[b"fine_labels"], dtype=np.int32)

    train_idx, val_idx, checksum = stratified_train_val_split(
        raw_train_y, n_train=45_000, n_val=5_000, seed=split_seed
    )
    train_x = raw_train_x[train_idx]
    train_y = raw_train_y[train_idx]
    val_x = raw_train_x[val_idx]
    val_y = raw_train_y[val_idx]

    mean = np.mean(train_x, axis=(0, 1, 2), keepdims=True, dtype=np.float64).astype(np.float32)
    std = np.std(train_x, axis=(0, 1, 2), keepdims=True, dtype=np.float64).astype(np.float32)

    train_x = ((train_x - mean) / std).astype(np.float32)
    val_x = ((val_x - mean) / std).astype(np.float32)
    test_x = ((raw_test_x - mean) / std).astype(np.float32)

    # Stratified subdivision of 5,000 val (50/class across 100 classes) into cal_1024 + eval_3976:
    # 24 classes receive 11 cal examples, 76 classes receive 10 cal examples -> 264 + 760 = 1,024.
    cal_counts = [11 if c < 24 else 10 for c in range(100)]
    rng = np.random.default_rng(split_seed + 200)
    cal_list, eval_list = [], []
    for c in range(100):
        c_pos = np.flatnonzero(val_y == c)
        if len(c_pos) != 50:
            raise ValueError(f"CIFAR-100 val class {c} has {len(c_pos)} items, expected 50")
        perm = rng.permutation(c_pos)
        n_cal = cal_counts[c]
        cal_list.append(perm[:n_cal])
        eval_list.append(perm[n_cal:])

    cal_idx = rng.permutation(np.concatenate(cal_list)).astype(np.int32)
    eval_idx = rng.permutation(np.concatenate(eval_list)).astype(np.int32)
    assert cal_idx.shape == (1024,) and eval_idx.shape == (3976,)

    split_hashes = {
        "train_val_split_checksum": checksum,
        "train_45000_labels": _sha256_arrays(train_idx, train_y),
        "val_5000_labels": _sha256_arrays(val_idx, val_y),
        "cal_1024": _sha256_arrays(cal_idx, val_y[cal_idx]),
        "eval_3976": _sha256_arrays(eval_idx, val_y[eval_idx]),
        "test_10000_sealed": _sha256_arrays(raw_test_y),
    }

    return HostCIFAR100Splits(
        n_train=45_000,
        n_val=5_000,
        n_test=10_000,
        num_classes=100,
        mean=mean,
        std=std,
        train_source=HostArrayBatchSource(train_x, train_y, name="cifar100_train_host"),
        val_5000_x=val_x,
        val_5000_y=val_y,
        cal_1024_x=val_x[cal_idx],
        cal_1024_y=val_y[cal_idx],
        eval_3976_x=val_x[eval_idx],
        eval_3976_y=val_y[eval_idx],
        cal_1024_idx=cal_idx,
        eval_3976_idx=eval_idx,
        split_checksum=checksum,
        split_hashes=split_hashes,
        _test_x_sealed=test_x,
        _test_y_sealed=raw_test_y,
        test_sealed=True,
    )
