import numpy as np
import pandas as pd
import pytest

from tvac.fusion import pooling

FP = 2


def _logp(rows):
    return np.log(np.array(rows, dtype=float))


def test_clip_pool_moves_animal_tracks_towards_their_clip_mates():
    logp = _logp([[0.6, 0.3, 0.1], [0.4, 0.5, 0.1], [0.1, 0.1, 0.8]])
    tracks = pd.DataFrame({"clip": [1, 1, 1]})
    out = pooling.clip_pool(logp, tracks, beta=1.0, fp_class=FP)
    assert out[1].argmax() == 0
    expected = pooling.log_softmax((logp[1] + logp[0])[None])[0]
    np.testing.assert_allclose(out[1], expected)
    np.testing.assert_allclose(out[2], logp[2])


def test_clip_pool_leaves_single_track_clips_alone():
    logp = _logp([[0.6, 0.3, 0.1], [0.4, 0.5, 0.1]])
    out = pooling.clip_pool(logp, pd.DataFrame({"clip": [1, 2]}), 1.0, FP)
    np.testing.assert_allclose(out, logp)


@pytest.mark.parametrize(
    ("other_site", "other_t", "pulled"),
    [
        (7, 100.0, True),
        (7, 301.0, False),
        (8, 100.0, False),
        (7, np.nan, False),
    ],
)
def test_visit_smooth_uses_same_site_clips_within_window(
    other_site, other_t, pulled
):
    logp = _logp([[0.45, 0.55, 0.0001], [0.9, 0.05, 0.05]])
    tracks = pd.DataFrame(
        {"clip": [1, 2], "site": [7, other_site], "t": [0.0, other_t]}
    )
    out = pooling.visit_smooth(logp, tracks, beta=1.0, fp_class=FP)
    assert bool(out[0].argmax() == 0) == pulled


def test_visit_window_is_inclusive():
    logp = _logp([[0.45, 0.55, 0.0001], [0.9, 0.05, 0.05]])
    tracks = pd.DataFrame({"clip": [1, 2], "site": [7, 7], "t": [0.0, 300.0]})
    out = pooling.visit_smooth(logp, tracks, beta=1.0, fp_class=FP)
    assert out[0].argmax() == 0


def test_false_positive_neighbour_still_contributes_to_visit_mean():
    logp = _logp([[0.5, 0.45, 0.05], [0.01, 0.01, 0.98]])
    tracks = pd.DataFrame({"clip": [1, 2], "site": [7, 7], "t": [0.0, 10.0]})
    out = pooling.visit_smooth(logp, tracks, beta=1.0, fp_class=FP)
    assert out[0].argmax() == FP
    np.testing.assert_allclose(out[1], pooling.log_softmax(logp[1:2])[0])


def test_non_finite_log_probabilities_are_rejected():
    logp = _logp([[0.6, 0.3, 0.1], [0.4, 0.5, 0.1]])
    logp[0, 0] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        pooling.clip_pool(logp, pd.DataFrame({"clip": [1, 1]}), 1.0, FP)
