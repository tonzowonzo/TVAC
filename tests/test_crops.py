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


def _box_regions(frames, cx, cy, half):
    rows = [
        [cx - half, cy - half, cx + half, cy + half, f, 1, 0] for f in frames
    ]
    return np.array(rows, np.int64).reshape(-1, 7)


def test_v3_tube_centres_an_edge_box_by_padding_not_shifting():
    thermals = np.full((4, 120, 160), 29500, np.uint16)
    thermals[:, 2, 2] += 1000
    background = np.full((120, 160), 29500, np.float32)
    tube = crops.track_tube_v3(
        thermals, _box_regions(range(4), 2, 2, 2), 100.0, background, 4
    )
    assert tube.shape == (4, 3, 56, 56) and tube.dtype == np.uint8
    hot = np.unravel_index(tube[0, 0].argmax(), (56, 56))
    assert abs(hot[0] - 28) <= 1 and abs(hot[1] - 28) <= 1
    assert tube[0, 0, 0, 0] == round(2 / 16 * 255)


def test_v3_tube_stretches_a_faint_animal_to_full_contrast():
    thermals = np.full((4, 120, 160), 29500, np.uint16)
    thermals[:, 58:62, 78:82] += 60
    background = thermals[0].astype(np.float32) - 60 * (thermals[0] > 29500)
    tube = crops.track_tube_v3(
        thermals, _box_regions(range(4), 80, 60, 2), 100.0, background, 4
    )
    fixed, stretched = tube[0, 0], tube[0, 1]
    assert fixed.max() - fixed.min() < 15
    assert stretched.max() == 255 and stretched[0, 0] == 0


def test_v3_stretch_has_a_floor_so_noise_stays_dim():
    rng = np.random.default_rng(0)
    thermals = (29500 + rng.normal(0, 3, (4, 120, 160))).astype(np.uint16)
    background = np.full((120, 160), 29500, np.float32)
    tube = crops.track_tube_v3(
        thermals, _box_regions(range(4), 80, 60, 2), 100.0, background, 4
    )
    assert np.percentile(tube[:, 1], 99) < 40


def test_v3_window_grows_with_large_boxes():
    assert crops.track_window(_box_regions(range(3), 80, 60, 5)) == 48
    assert crops.track_window(_box_regions(range(3), 80, 60, 30)) == 1.4 * 60
    thermals = np.full((2, 120, 160), 29500, np.uint16)
    thermals[:, 30:90, 50:110] += 800
    background = np.full((120, 160), 29500, np.float32)
    tube = crops.track_tube_v3(
        thermals, _box_regions(range(2), 80, 60, 30), 100.0, background, 2
    )
    view = tube[0, 0, 4:52, 4:52]
    assert view[24, 24] > 100 and view[2, 24] < 60 and view[24, 2] < 60


def test_v3_motion_channel_ignores_static_warmth():
    thermals = np.full((6, 120, 160), 29500, np.uint16)
    thermals[:, 50:54, 90:94] += 500
    for f in range(6):
        thermals[f, 58:62, 70 + 2 * f : 74 + 2 * f] += 500
    background = crops.clip_background(thermals, np.array([], np.int64))
    regions = np.array(
        [[70 + 2 * f, 58, 74 + 2 * f, 62, f, 1, 0] for f in range(6)], np.int64
    )
    tube = crops.track_tube_v3(thermals, regions, 100.0, background, 6)
    centre = tube[3, 2, 26:30, 26:30]
    static_y, static_x = 51 - 32, 91 - 50
    assert centre.max() == 255
    assert tube[3, 2, static_y, static_x] < 30
    assert tube[3, 0, static_y, static_x] > 100


def test_clip_background_skips_ffc_frames():
    thermals = np.full((5, 4, 4), 1000, np.uint16)
    thermals[[1, 2, 3]] = 5000
    bg = crops.clip_background(thermals, np.array([1, 2, 3]))
    assert (bg == 1000).all()


def test_v3_motion_channel_ignores_whole_frame_drift():
    thermals = np.full((6, 120, 160), 29500, np.uint16)
    thermals[3:] += 80
    for f in range(6):
        thermals[f, 58:62, 70 + 2 * f : 74 + 2 * f] += 500
    background = crops.clip_background(thermals[:3], np.array([], np.int64))
    regions = np.array(
        [[70 + 2 * f, 58, 74 + 2 * f, 62, f, 1, 0] for f in range(6)], np.int64
    )
    tube = crops.track_tube_v3(thermals, regions, 100.0, background, 6)
    assert tube[4, 2, 26:30, 26:30].max() == 255
    assert tube[4, 2, :8, :8].max() < 10


def test_v3_min_window_zooms_in_on_small_boxes():
    thermals = np.full((2, 120, 160), 29500, np.uint16)
    thermals[:, 56:64, 76:84] += 1000
    background = np.full((120, 160), 29500, np.float32)
    regions = _box_regions(range(2), 80, 60, 4)
    w48 = crops.track_tube_v3(thermals, regions, 100.0, background, 2)
    w32 = crops.track_tube_v3(
        thermals, regions, 100.0, background, 2, min_window=32
    )
    hot48 = (w48[0, 0] > 100).sum()
    hot32 = (w32[0, 0] > 100).sum()
    assert hot32 > 1.8 * hot48
