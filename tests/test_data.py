import gzip

import numpy as np
import pytest

from fedshield.data import _parse_idx, dirichlet_partition, iid_partition, make_synthetic, stratified_subset


def _label_entropy(parts, labels, num_classes):
    ent = []
    for p in parts:
        freq = np.bincount(labels[p], minlength=num_classes) / len(p)
        nz = freq[freq > 0]
        ent.append(-(nz * np.log(nz)).sum())
    return float(np.mean(ent))


def test_dirichlet_partition_is_a_partition_and_respects_min_size():
    labels = np.random.default_rng(0).integers(0, 10, size=5000)
    parts = dirichlet_partition(labels, 20, 0.3, np.random.default_rng(1), min_size=40)
    allidx = np.concatenate(parts)
    assert len(allidx) == len(labels) and len(np.unique(allidx)) == len(labels)
    assert min(len(p) for p in parts) >= 40


def test_smaller_alpha_means_more_label_skew():
    labels = np.random.default_rng(0).integers(0, 10, size=10000)
    skewed = _label_entropy(dirichlet_partition(labels, 20, 0.1, np.random.default_rng(2)), labels, 10)
    mild = _label_entropy(dirichlet_partition(labels, 20, 100.0, np.random.default_rng(2)), labels, 10)
    assert skewed < 0.6 * mild
    assert mild == pytest.approx(np.log(10), rel=0.02)


def test_dirichlet_validation():
    with pytest.raises(ValueError):
        dirichlet_partition(np.zeros(10, dtype=int), 5, 0.0, np.random.default_rng(0))
    with pytest.raises(ValueError):
        dirichlet_partition(np.zeros(10, dtype=int), 5, 1.0, np.random.default_rng(0), min_size=3)


def test_iid_partition_and_stratified_subset():
    parts = iid_partition(103, 10, np.random.default_rng(0))
    assert sorted(np.concatenate(parts).tolist()) == list(range(103))
    y = np.repeat(np.arange(5), 100)
    sub = stratified_subset(y, 50, np.random.default_rng(0))
    assert np.all(np.bincount(y[sub]) == 10) and len(np.unique(sub)) == 50


def test_idx_parser_roundtrip(tmp_path):
    arr = np.arange(2 * 3 * 4, dtype=np.uint8).reshape(2, 3, 4)
    header = bytes([0, 0, 0x08, 3]) + b"".join(int(d).to_bytes(4, "big") for d in arr.shape)
    path = tmp_path / "x-idx3-ubyte.gz"
    with gzip.open(path, "wb") as fh:
        fh.write(header + arr.tobytes())
    np.testing.assert_array_equal(_parse_idx(path), arr)


def test_synthetic_is_standardised_and_deterministic():
    a, b = make_synthetic(seed=3), make_synthetic(seed=3)
    np.testing.assert_array_equal(a.X_train, b.X_train)
    np.testing.assert_allclose(a.X_train.mean(0), 0, atol=1e-10)
    np.testing.assert_allclose(a.X_train.std(0), 1, atol=1e-6)
