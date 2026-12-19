"""Unit tests for v9 Pillar 5: V9_CLASSES mouse/rat split & augmentations."""

from __future__ import annotations

import numpy as np
import pytest

from tvac.data import classes
from tvac.data import crops
from tvac.features import physics


def test_v9_classes_splits_rodent_and_folds_back_to_v8():
    assert len(classes.V9_CLASSES) == 20
    assert "mouse" in classes.V9_CLASSES
    assert "rat" in classes.V9_CLASSES
    assert "rodent" not in classes.V9_CLASSES
    assert classes.by_count(20) == classes.V9_CLASSES

    assert (
        classes.track_class(["mouse"], class_set=classes.V9_CLASSES) == "mouse"
    )
    assert classes.track_class(["rat"], class_set=classes.V9_CLASSES) == "rat"
    assert (
        classes.track_class(["rat"], class_set=classes.V8_CLASSES) == "rodent"
    )

    rng = np.random.default_rng(0)
    p_v9 = rng.dirichlet(np.ones(len(classes.V9_CLASSES)), size=10)
    p_v8 = classes.fold_v9_to_v8(p_v9)
    assert p_v8.shape == (10, len(classes.V8_CLASSES))
    assert np.allclose(p_v8.sum(axis=-1), 1.0, atol=1e-6)
    rodent_i = classes.V8_CLASSES.index("rodent")
    mouse_i = classes.V9_CLASSES.index("mouse")
    rat_i = classes.V9_CLASSES.index("rat")
    assert np.allclose(p_v8[:, rodent_i], p_v9[:, mouse_i] + p_v9[:, rat_i])

    with pytest.raises(ValueError, match="expected last dim"):
        classes.fold_v9_to_v8(np.zeros((2, 19)))


def test_jitter_regions_stays_in_bounds_and_preserves_extra_columns():
    regs = np.array(
        [[10, 12, 26, 28, 0, 50, 0], [148, 108, 159, 119, 1, 45, 0]],
        dtype=np.int64,
    )
    rng = np.random.default_rng(42)
    j = crops.jitter_regions(
        regs,
        width=160,
        height=120,
        scale_jitter=0.15,
        center_jitter_px=2.0,
        rng=rng,
    )
    assert j.shape == regs.shape
    assert np.array_equal(j[:, 4:], regs[:, 4:])
    assert (j[:, 0] >= 0).all() and (j[:, 1] >= 0).all()
    assert (j[:, 2] <= 160).all() and (j[:, 3] <= 120).all()
    assert (j[:, 2] - j[:, 0] >= 2).all() and (j[:, 3] - j[:, 1] >= 2).all()


def test_augment_physics_adds_noise_and_dropout_without_mutating_input():
    rng = np.random.default_rng(7)
    x = np.ones((200, 76), dtype=np.float32)
    aug = physics.augment_physics(
        x, noise_std=0.15, feature_dropout=0.10, rng=rng
    )
    assert np.all(x == 1.0)
    zero_frac = float((aug == 0.0).mean())
    assert 0.07 < zero_frac < 0.13
    kept = aug[aug != 0.0]
    assert 0.12 < float(np.std(kept)) < 0.18
