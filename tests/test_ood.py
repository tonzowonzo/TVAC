"""Unit tests for penultimate-layer Mahalanobis OOD detection."""

from __future__ import annotations

import numpy as np
import pytest

from tvac.ood import BiosecurityMonitor
from tvac.ood import CosineKNNOOD
from tvac.ood import MahalanobisOOD
from tvac.ood import PhysicsScaleOOD
from tvac.ood import combine_ood_scores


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


def test_cosine_knn_joint_physics_catches_scale_mismatch_and_roundtrips(
    tmp_path,
):
    """A query matching class A visually and class B physically is OOD."""
    rng = np.random.default_rng(2)
    # Class A (e.g. wallaby): emb dim 0, small physics
    e_a = rng.normal(0.0, 0.05, size=(50, 8))
    e_a[:, 0] += 3.0
    p_a = rng.normal(0.0, 0.1, size=(50, 4))
    p_a[:, 0] -= 2.0
    # Class B (e.g. deer): emb dim 1, large physics
    e_b = rng.normal(0.0, 0.05, size=(50, 8))
    e_b[:, 1] += 3.0
    p_b = rng.normal(0.0, 0.1, size=(50, 4))
    p_b[:, 0] += 2.0

    knn = CosineKNNOOD.fit(
        np.concatenate([e_a, e_b], axis=0),
        physics=np.concatenate([p_a, p_b], axis=0),
        physics_weight=0.5,
        k=5,
    )
    # ID query (class A visual + class A physics)
    q_id_e = rng.normal(0.0, 0.05, size=(10, 8))
    q_id_e[:, 0] += 3.0
    q_id_p = rng.normal(0.0, 0.1, size=(10, 4))
    q_id_p[:, 0] -= 2.0
    # Mismatched OOD query (wallaby visual + deer physics)
    q_ood_e = rng.normal(0.0, 0.05, size=(10, 8))
    q_ood_e[:, 0] += 3.0
    q_ood_p = rng.normal(0.0, 0.1, size=(10, 4))
    q_ood_p[:, 0] += 2.0

    assert knn.is_ood(q_ood_e, physics=q_ood_p).all()
    assert float(np.median(knn.score(q_ood_e, physics=q_ood_p))) > 2.0 * float(
        np.median(knn.score(q_id_e, physics=q_id_p))
    )

    saved = knn.save(tmp_path / "joint_knn.npz")
    reloaded = CosineKNNOOD.load(saved)
    assert reloaded.physics_weight == pytest.approx(0.5)
    assert np.allclose(
        reloaded.score(q_ood_e, physics=q_ood_p),
        knn.score(q_ood_e, physics=q_ood_p),
        atol=1e-6,
    )


def test_physics_scale_ood_catches_scale_anomaly_and_roundtrips(tmp_path):
    rng = np.random.default_rng(3)
    p0 = rng.normal(loc=10.0, scale=1.5, size=(60, 6))
    p1 = rng.normal(loc=25.0, scale=2.0, size=(60, 6))
    phys = np.concatenate([p0, p1], axis=0)
    labels = np.array([0] * 60 + [1] * 60, dtype=np.int64)

    pood = PhysicsScaleOOD.fit(phys, labels, ("possum", "wallaby"))
    q_id = rng.normal(loc=10.0, scale=1.5, size=(15, 6))
    q_cow = rng.normal(loc=180.0, scale=10.0, size=(15, 6))

    assert pood.is_ood(q_cow).all()
    assert float(np.median(pood.score(q_cow))) > 3.0 * float(
        np.median(pood.score(q_id))
    )
    saved = pood.save(tmp_path / "phys_ood.npz")
    reloaded = PhysicsScaleOOD.load(saved)
    assert np.allclose(reloaded.score(q_cow), pood.score(q_cow), atol=1e-5)

    fused = combine_ood_scores(
        np.array([0.1, 0.9]),
        np.array([2.0, 20.0]),
        visual_scale=(0.2, 0.1),
        physics_scale=(3.0, 1.0),
        physics_weight=0.35,
    )
    assert fused[1] > fused[0]


def test_biosecurity_monitor_flags_novel_and_local_incursion():
    mon = BiosecurityMonitor(
        class_names=("bird", "kiwi", "mustelid", "false-positive"),
        expected_species=frozenset({"bird", "kiwi"}),
        ood_threshold=0.50,
        incursion_threshold=0.50,
    )
    probs = np.array(
        [
            [0.90, 0.05, 0.03, 0.02],  # normal expected bird
            [0.05, 0.05, 0.85, 0.05],  # stoat incursion on sanctuary island
            [0.80, 0.10, 0.05, 0.05],  # novel species OOD (e.g. wombat)
            [0.05, 0.05, 0.80, 0.10],  # both novel OOD and unexpected class
            [0.05, 0.05, 0.05, 0.85],  # false-positive (ignored for incursion)
        ],
        dtype=np.float64,
    )
    oods = np.array([0.10, 0.15, 0.85, 0.90, 0.10], dtype=np.float64)
    alerts = mon.evaluate(probs, oods)
    assert [a.alert_type for a in alerts] == [
        "none",
        "local_incursion",
        "novel_species_ood",
        "both",
        "none",
    ]
