import numpy as np
import pytest

from tvac.data import crops
from tvac.data import hdf5
from tvac.data import metadata
from tvac.data import mp4
from tvac.data import thermal


def _video(n=3, blobs=((80, 60, 6),)):
    v = np.zeros((n, 118, 158), np.uint8)
    for f in range(n):
        for x, y, side in blobs:
            x0 = x - mp4.BORDER_PX - side // 2
            y0 = y - mp4.BORDER_PX - side // 2
            v[f, y0 : y0 + side, x0 : x0 + side] = 200
    return v


def test_track_regions_size_the_box_from_the_blob_and_drop_the_border():
    regions = mp4.track_regions([[80, 60, f] for f in range(3)], _video())
    assert regions.shape == (3, 7) and regions.dtype == np.int64
    x1, y1, x2, y2, frame = regions[0, :5]
    assert ((x1 + x2) / 2, (y1 + y2) / 2) == (79, 59)
    assert x2 - x1 == y2 - y1 == 10
    assert list(regions[:, 4]) == [0, 1, 2]


def test_track_regions_keep_a_half_pixel_centre():
    regions = mp4.track_regions([[80.5, 60.5, 0]], _video(1))
    x1, y1, x2, y2 = regions[0, :4]
    assert ((x1 + x2) / 2, (y1 + y2) / 2) == (79.5, 59.5)


def test_points_without_a_blob_take_the_track_median_side():
    video = _video(3, blobs=((80, 60, 6),))
    video[1] = 0
    regions = mp4.track_regions([[80, 60, f] for f in range(3)], video)
    sides = regions[:, 2] - regions[:, 0]
    assert list(sides) == [10, 10, 10]


def test_a_track_without_any_blob_gets_the_default_side():
    regions = mp4.track_regions([[80, 60, 0], [82, 60, 1]], _video(2, ()))
    assert list(regions[:, 2] - regions[:, 0]) == [mp4.DEFAULT_SIDE_PX] * 2


def test_points_past_the_last_frame_are_dropped():
    regions = mp4.track_regions([[80, 60, 0], [80, 60, 5]], _video(3))
    assert list(regions[:, 4]) == [0]


PARITY_TRACKS = (
    (646299, 0), (1490925, 0), (866217, 4), (1093732, 0), (952867, 0),
    (664900, 4), (254238, 0), (30299, 0), (817571, 1), (989112, 0),
    (182554, 1), (16642, 0),
)  # fmt: skip


def test_mp4_tubes_follow_the_hdf5_tubes(data_dir):
    if not (data_dir / "full" / "videos").is_dir():
        pytest.skip("LILA videos not found")
    windows, stretched = [], []
    for clip_id, track in PARITY_TRACKS:
        md = metadata.load_clip_metadata(
            data_dir / "full" / "individual-metadata", clip_id
        )
        clip = hdf5.read_clip(data_dir / "hdf" / f"{clip_id}.hdf5")
        normal, filtered = mp4.read_videos(data_dir / "full" / "videos", md)
        assert normal.shape == (
            len(clip.thermals),
            clip.thermals.shape[1] - 2 * mp4.BORDER_PX,
            clip.thermals.shape[2] - 2 * mp4.BORDER_PX,
        )
        points = md["tracks"][track]["points"]
        hdf = crops.usable_regions(
            hdf5.match_track(clip.tracks, points[0]).regions,
            len(clip.thermals),
            clip.ffc_frames,
        )
        skip = mp4.calibration_frames(md)
        ours = crops.usable_regions(
            mp4.track_regions(points, filtered), len(normal), skip
        )
        assert list(ours[:, 4]) == list(hdf[:, 4])
        n = min(64, len(hdf))
        a = crops.track_tube_v3(
            clip.thermals,
            hdf,
            thermal.kelvin_scale(clip.thermals[0]),
            crops.clip_background(clip.thermals, clip.ffc_frames),
            n,
        )
        b = crops.track_tube_v3(
            normal,
            ours,
            mp4.GREY_PER_K,
            crops.clip_background(normal, skip),
            n,
        )
        windows.append(crops.track_window(ours) / crops.track_window(hdf))
        stretched.append(
            np.corrcoef(a[:, 1].ravel(), b[:, 1].ravel().astype(float))[0, 1]
        )
    assert np.mean(np.abs(np.array(windows) - 1) < 0.1) >= 0.75
    assert np.median(stretched) >= 0.8
