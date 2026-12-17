"""Unit tests for penultimate-layer Mahalanobis OOD detection."""

from __future__ import annotations

import numpy as np
import pytest

from tvac.ood import CosineKNNOOD
from tvac.ood import MahalanobisOOD


def test_mahalanobis_ood_separates_shifted_cluster_and_roundtrips(tmp_path):
    rng = np.random.default_rng(0)
    c0 = rng.normal(loc=0.0, scale=0.4, size=(80, 16))
    c1 = rng.normal(loc=5.0, scale=0.4, size=(80, 16))
    emb = np.concatenate([c0, c1], axis=0)
    labels = np.array([0] * 80 + [1] * 80, dtype=np.int64)

    ood = MahalanobisOOD.fit(emb, labels, ("possum", "mustelid"), quantile=0.95)
    assert ood.classes == ("possum", "mustelid")
    assert ood.means.shape == (2, 16)
    assert ood.inv_cov.shape == (16, 16)
    assert ood.threshold > 0.0

    id_query = rng.normal(loc=0.0, scale=0.4, size=(20, 16))
    ood_query = rng.normal(loc=-8.0, scale=0.4, size=(20, 16))
    d_id = ood.score(id_query)
    d_ood = ood.score(ood_query)
    assert float(np.median(d_ood)) > 3.0 * float(np.median(d_id))
    assert ood.is_ood(ood_query).all()
    assert ood.is_ood(id_query).mean() < 0.25

    saved = ood.save(tmp_path / "ood_stats.npz")
    reloaded = MahalanobisOOD.load(saved)
    assert reloaded.classes == ood.classes
    assert np.allclose(reloaded.score(ood_query), d_ood, atol=1e-5)
    assert reloaded.threshold == pytest.approx(ood.threshold, rel=1e-5)


def test_mahalanobis_ood_rejects_empty_inputs():
    with pytest.raises(ValueError, match="non-empty"):
        MahalanobisOOD.fit(np.zeros((0, 8)), np.zeros((0,), dtype=int), ("a",))


def test_cosine_knn_ood_separates_orthogonal_cluster_and_roundtrips(tmp_path):
    rng = np.random.default_rng(1)
    c0 = rng.normal(loc=0.0, scale=0.1, size=(60, 16))
    c0[:, 0] += 3.0
    c1 = rng.normal(loc=0.0, scale=0.1, size=(60, 16))
    c1[:, 1] += 3.0
    emb = np.concatenate([c0, c1], axis=0)

    knn = CosineKNNOOD.fit(emb, k=5, quantile=0.95)
    id_q = rng.normal(loc=0.0, scale=0.1, size=(15, 16))
    id_q[:, 0] += 3.0
    ood_q = rng.normal(loc=0.0, scale=0.1, size=(15, 16))
    ood_q[:, 2] += 3.0

    assert float(np.median(knn.score(ood_q))) > 5.0 * float(
        np.median(knn.score(id_q))
    )
    assert knn.is_ood(ood_q).all()

    saved = knn.save(tmp_path / "knn_ood.npz")
    reloaded = CosineKNNOOD.load(saved)
    assert reloaded.k == 5
    assert np.allclose(reloaded.score(ood_q), knn.score(ood_q), atol=1e-6)
    assert reloaded.threshold == pytest.approx(knn.threshold, rel=1e-6)
