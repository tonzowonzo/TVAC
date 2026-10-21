import numpy as np
import pytest

from tvac.data import crops


def _regions(frames, cx=80, cy=60):
    rows = [[cx - 2, cy - 2, cx + 2, cy + 2, f, 1, 0] for f in frames]
    return np.array(rows, np.int64).reshape(-1, 7)


def test_usable_regions_drops_ffc_and_out_of_range_frames():
    r = _regions(range(10))
    kept = crops.usable_regions(r, n_frames=8, skip_frames=np.array([1, 2]))
    assert kept[:, 4].tolist() == [0, 3, 4, 5, 6, 7]


def test_usable_regions_keeps_ffc_when_too_few_clean_frames():
    r = _regions(range(3))
    kept = crops.usable_regions(r, n_frames=8, skip_frames=np.array([0, 1]))
    assert kept[:, 4].tolist() == [0, 1, 2]


def test_track_crops_centre_on_box_and_shift_at_border():
    thermals = np.full((4, 120, 160), 29500, np.uint16)
    thermals[:, 60, 80] = 29500 + 1400
    thermals[:, 2, 2] = 29500 + 1400
    centred = crops.track_crops(thermals, _regions([0, 1]), 100.0, 4, 48)
    assert centred.shape == (4, 48, 48)
    assert centred[0, 24, 24] == 255
    assert centred[0, 0, 0] == 31

    corner = crops.track_crops(thermals, _regions([0], 1, 1), 100.0, 1, 48)
    assert corner[0, 2, 2] == 255


def test_usable_regions_drops_negative_frames():
    kept = crops.usable_regions(_regions([-1, 0, 1, 2]), 8, np.array([]))
    assert kept[:, 4].tolist() == [0, 1, 2]


def test_track_crops_rejects_empty_track():
    with pytest.raises(ValueError, match="no usable boxes"):
        crops.track_crops(
            np.zeros((2, 120, 160), np.uint16), _regions([]), 100.0
        )


@pytest.mark.parametrize(
    ("box", "shape"),
    [
        ((10, 20, 30, 25), (5, 20)),
        ((-5, -5, 3, 2), (2, 3)),
        ((-8, -6, -2, -1), (0, 0)),
        ((150, 110, 170, 130), (10, 10)),
        ((50, 50, 50, 50), (1, 1)),
    ],
)
def test_box_pixels_clamps_without_wrapping(box, shape):
    frame = np.zeros((120, 160), np.uint16)
    assert crops.box_pixels(frame, *box).shape == shape
