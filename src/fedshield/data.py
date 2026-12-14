"""Datasets and federated (non-IID) partitioning.

* ``fashion_mnist`` / ``mnist`` are downloaded once as raw IDX files, verified
  against their published MD5 checksums and cached as ``.npz``.
* ``synthetic`` is an offline Gaussian-mixture task used by the test-suite/CI.

Non-IID splits follow the standard Dirichlet label-skew protocol
(Hsu, Qi & Brown, 2019): for every class ``c`` a vector
``p_c ~ Dir(α · 1_n)`` decides which share of that class each client gets.
Small ``α`` → highly skewed clients; ``α → ∞`` → IID.
"""

from __future__ import annotations

import gzip
import hashlib
import os
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np

_IDX_SOURCES: dict[str, dict] = {
    "fashion_mnist": {
        "mirrors": [
            "http://fashion-mnist.s3-website.eu-central-1.amazonaws.com/",
            "https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/",
        ],
        "files": {
            "train_images": ("train-images-idx3-ubyte.gz", "8d4fb7e6c68d591d4c3dfef9ec88bf0d"),
            "train_labels": ("train-labels-idx1-ubyte.gz", "25c81989df183df01b3e8a0aad5dffbe"),
            "test_images": ("t10k-images-idx3-ubyte.gz", "bef4ecab320f06d8554ea6380940ec79"),
            "test_labels": ("t10k-labels-idx1-ubyte.gz", "bb300cfdad3c16e7a12a480ee83cd310"),
        },
    },
    "mnist": {
        "mirrors": [
            "https://ossci-datasets.s3.amazonaws.com/mnist/",
            "https://storage.googleapis.com/cvdf-datasets/mnist/",
        ],
        "files": {
            "train_images": ("train-images-idx3-ubyte.gz", "f68b3c2dcbeaaa9fbdd348bbdeb94873"),
            "train_labels": ("train-labels-idx1-ubyte.gz", "d53e105ee54ea40749a09fcbcd1e9432"),
            "test_images": ("t10k-images-idx3-ubyte.gz", "9fb629c4189551a2d022fa330f9573f3"),
            "test_labels": ("t10k-labels-idx1-ubyte.gz", "ec29112dd5afa0611ce80d1b7f02629c"),
        },
    },
}

DATASETS = ("synthetic", *_IDX_SOURCES)


@dataclass
class Dataset:
    name: str
    X_train: np.ndarray
    y_train: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    num_classes: int

    @property
    def num_features(self) -> int:
        return self.X_train.shape[1]


# ----------------------------------------------------------------- downloads
def default_data_dir() -> Path:
    return Path(os.environ.get("FEDSHIELD_DATA", Path.home() / ".cache" / "fedshield"))


def _md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _download(filename: str, md5: str, mirrors: list[str], target_dir: Path) -> Path:
    target = target_dir / filename
    if target.exists() and _md5(target) == md5:
        return target
    target_dir.mkdir(parents=True, exist_ok=True)
    errors = []
    for mirror in mirrors:
        tmp = target.with_suffix(target.suffix + ".part")
        try:
            with urllib.request.urlopen(mirror + filename, timeout=60) as resp, open(tmp, "wb") as out:
                out.write(resp.read())
            if _md5(tmp) != md5:
                raise OSError(f"MD5 mismatch for {filename} from {mirror}")
            tmp.replace(target)
            return target
        except OSError as exc:  # URLError is a subclass of OSError
            errors.append(f"{mirror}: {exc}")
            tmp.unlink(missing_ok=True)
    raise RuntimeError(f"could not download {filename}:\n  " + "\n  ".join(errors))


def _parse_idx(path: Path) -> np.ndarray:
    with gzip.open(path, "rb") as fh:
        raw = fh.read()
    magic = int.from_bytes(raw[0:4], "big")
    if magic >> 8 != 0x08:  # 0x08 = unsigned byte payload
        raise ValueError(f"{path.name}: unsupported IDX magic {magic:#x}")
    ndim = magic & 0xFF
    dims = [int.from_bytes(raw[4 + 4 * i: 8 + 4 * i], "big") for i in range(ndim)]
    data = np.frombuffer(raw, dtype=np.uint8, offset=4 + 4 * ndim)
    if data.size != int(np.prod(dims)):
        raise ValueError(f"{path.name}: truncated IDX payload")
    return data.reshape(dims)


def _load_idx_dataset(name: str, data_dir: Path) -> Dataset:
    cache = data_dir / f"{name}.npz"
    if not cache.exists():
        spec = _IDX_SOURCES[name]
        arrays = {key: _parse_idx(_download(fname, md5, spec["mirrors"], data_dir / name))
                  for key, (fname, md5) in spec["files"].items()}
        np.savez_compressed(cache, **arrays)
    with np.load(cache) as z:
        Xtr = z["train_images"].reshape(len(z["train_images"]), -1).astype(np.float64) / 255.0
        Xte = z["test_images"].reshape(len(z["test_images"]), -1).astype(np.float64) / 255.0
        ytr = z["train_labels"].astype(np.int64)
        yte = z["test_labels"].astype(np.int64)
    # Global (data-independent w.r.t. any single client) standardisation statistics.
    mean, std = Xtr.mean(), Xtr.std()
    return Dataset(name, (Xtr - mean) / std, ytr, (Xte - mean) / std, yte, 10)


def make_synthetic(num_train: int = 4000, num_test: int = 1000, dim: int = 32,
                   num_classes: int = 10, class_sep: float = 4.0, seed: int = 0) -> Dataset:
    """Gaussian mixture with a non-linear warp: offline, fast, not linearly trivial."""
    rng = np.random.default_rng(seed)
    means = rng.normal(size=(num_classes, dim))
    means *= class_sep / np.linalg.norm(means, axis=1, keepdims=True)
    mix = rng.normal(size=(dim, dim)) / np.sqrt(dim)

    def sample(n: int) -> tuple[np.ndarray, np.ndarray]:
        y = rng.integers(0, num_classes, size=n)
        z = means[y] + rng.normal(size=(n, dim))
        return np.tanh(z @ mix) + 0.1 * z, y

    Xtr, ytr = sample(num_train)
    Xte, yte = sample(num_test)
    mu, sd = Xtr.mean(axis=0), Xtr.std(axis=0) + 1e-8
    return Dataset("synthetic", (Xtr - mu) / sd, ytr, (Xte - mu) / sd, yte, num_classes)


def load_dataset(name: str, data_dir: str | os.PathLike | None = None, seed: int = 0) -> Dataset:
    if name == "synthetic":
        return make_synthetic(seed=seed)
    if name not in _IDX_SOURCES:
        raise ValueError(f"unknown dataset {name!r}; choose from {DATASETS}")
    return _load_idx_dataset(name, Path(data_dir) if data_dir else default_data_dir())


def stratified_subset(y: np.ndarray, size: int, rng: np.random.Generator) -> np.ndarray:
    """Indices of a class-balanced random subset (as balanced as ``size`` allows)."""
    if size >= len(y):
        return rng.permutation(len(y))
    classes = np.unique(y)
    per_class = np.full(len(classes), size // len(classes))
    per_class[: size % len(classes)] += 1
    chosen = [rng.choice(np.flatnonzero(y == c), size=min(k, int((y == c).sum())), replace=False)
              for c, k in zip(classes, per_class)]
    return rng.permutation(np.concatenate(chosen))


# -------------------------------------------------------------- partitioning
def iid_partition(num_samples: int, num_clients: int, rng: np.random.Generator) -> list[np.ndarray]:
    return [np.sort(p) for p in np.array_split(rng.permutation(num_samples), num_clients)]


def dirichlet_partition(labels: np.ndarray, num_clients: int, alpha: float,
                        rng: np.random.Generator, min_size: int = 10,
                        max_retries: int = 1000) -> list[np.ndarray]:
    """Dirichlet label-skew partition; re-sampled until every client has ``min_size`` points."""
    if alpha <= 0:
        raise ValueError("alpha must be positive")
    if num_clients * min_size > len(labels):
        raise ValueError("not enough samples for num_clients * min_size")
    classes = np.unique(labels)
    for _ in range(max_retries):
        buckets: list[list[np.ndarray]] = [[] for _ in range(num_clients)]
        for c in classes:
            idx = rng.permutation(np.flatnonzero(labels == c))
            props = rng.dirichlet(np.full(num_clients, alpha))
            cuts = (np.cumsum(props)[:-1] * len(idx)).astype(int)
            for client, part in enumerate(np.split(idx, cuts)):
                buckets[client].append(part)
        parts = [np.sort(np.concatenate(b)) for b in buckets]
        if min(len(p) for p in parts) >= min_size:
            return parts
    raise RuntimeError("dirichlet_partition: could not satisfy min_size; increase alpha or data")
