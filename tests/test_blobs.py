import numpy as np
import pytest

from tvac.features import blobs


def _frame(x1=70, y1=50, x2=80, y2=56, value=200):
    f = np.zeros((120, 160), np.uint8)
    f[y1:y2, x1:x2] = value
    return f


def test_blob_stats_measures_the_nearest_blob():
    filtered = _frame()
    filtered[52:54, 96:98] = 250
    raw = filtered.copy()
    raw[raw == 0] = 40
    values = blobs.blob_stats(filtered, raw, 75, 53)
    stats = dict(zip(blobs.STATS, values, strict=True))
    assert (stats["area"], stats["bw"], stats["bh"]) == (60, 10, 6)
    assert stats["fill"] == 1.0
    assert stats["contrast"] == pytest.approx(160)


def test_blob_stats_none_without_heat():
    f = np.zeros((120, 160), np.uint8)
    assert blobs.blob_stats(f, f, 80, 60) is None


def test_gait_frequency_of_a_pulsing_blob():
    fps, hz = 9.0, 2.0
    rows = [
        (100 + 50 * np.sin(2 * np.pi * hz * i / fps),) + (1.0,) * 8
        for i in range(36)
    ]
    out = blobs.summarise(rows, fps)
    assert out["gait_hz"] == pytest.approx(hz, abs=fps / 36)
    assert out["blob_found_frac"] == 1.0


def test_summarise_needs_three_blobs():
    assert blobs.summarise([None, (1.0,) * 9, None], 9) == {
        "blob_found_frac": pytest.approx(1 / 3)
    }


def test_track_blob_features_ignores_negative_frames():
    frames = np.stack([_frame() for _ in range(3)])
    pts = [(75, 53, -1), (75, 53, 0), (75, 53, 1)]
    assert blobs.track_blob_features(frames, frames, pts, 9.0) == {}
