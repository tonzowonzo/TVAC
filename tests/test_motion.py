import numpy as np
import pytest

from tvac.features import motion


def test_straight_line_at_constant_speed():
    pts = [(10 + 2 * i, 50, i) for i in range(10)]
    f = motion.point_features(pts, fps=9, width=160, height=120)
    assert f["v_med"] == pytest.approx(18.0)
    assert f["straightness"] == pytest.approx(1.0)
    assert f["turn_mean"] == 0
    assert f["still_frac"] == 0
    assert f["vert_ratio"] == pytest.approx(0.0)
    assert f["duration"] == pytest.approx(1.0)
    assert f["start_edge"] == 10


def test_stationary_track():
    f = motion.point_features([(80, 60, i) for i in range(5)], 9, 160, 120)
    assert f["still_frac"] == 1
    assert f["v_max"] == 0
    assert f["path_len"] == 0


def test_gaps_and_reversal():
    pts = [(10, 10, 0), (20, 10, 2), (30, 10, 4), (20, 10, 6), (10, 10, 8)]
    f = motion.point_features(pts, 9, 160, 120)
    assert f["gap_frac"] == pytest.approx(1 - 5 / 9)
    assert f["v_med"] == pytest.approx(10 / (2 / 9))
    assert f["turn_med"] == pytest.approx(0.0)
    assert f["turn_mean"] == pytest.approx(np.pi / 3)
    assert f["straightness"] == pytest.approx(0.0)


def test_single_point_is_rejected():
    with pytest.raises(ValueError, match="at least 2"):
        motion.point_features([(1, 1, 0)], 9, 160, 120)
