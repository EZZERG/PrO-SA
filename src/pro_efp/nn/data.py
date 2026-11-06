"""Dataset loading, stratified splitting (seed 1729), permanent IDs, and GPU data augmentation (§1, §2.7, §7.1)."""

from __future__ import annotations

from dataclasses import dataclass
import gzip
import hashlib
import io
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
