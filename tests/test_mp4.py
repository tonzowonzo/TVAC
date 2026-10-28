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


def _scene(n_frames, gains, offsets):
    rng = np.random.default_rng(0)
    scene = np.cumsum(rng.normal(0, 1, (118, 158)), axis=1)
    scene = (scene - scene.min()) / np.ptp(scene)
    frames = np.stack(
        [g * scene + o for g, o in zip(gains, offsets, strict=True)]
    )
    for f in range(n_frames):
        frames[f, 50:56, 20 + 10 * f : 26 + 10 * f] += 0.5 * gains[f]
    return frames.astype(np.float32), scene


def test_align_gain_puts_differently_stretched_frames_on_one_scale():
    gains, offsets = [200, 60, 120, 90], [10, 40, 0, 25]
    frames, scene = _scene(4, gains, offsets)
    out = mp4.align_gain(frames, np.array([], np.int64))
    background = np.ones(scene.shape, bool)
    background[50:56] = False
    for f in range(1, 4):
        assert np.abs(out[f] - out[0])[background].max() < 0.5


def test_align_gain_skipped_and_flat_frames_borrow_the_nearest_mapping():
    gains, offsets = [200, 60, 120, 90], [10, 40, 0, 25]
    frames, _ = _scene(4, gains, offsets)
    frames[3] = 7.0
    skip = np.array([1])
    out = mp4.align_gain(frames, skip)
    q = np.percentile(frames.reshape(4, -1), mp4.GAIN_PERCENTILES, axis=1).T
    target = np.median(q[[0, 2]], axis=0)
    gain = (target[1] - target[0]) / (q[0, 1] - q[0, 0])
    assert np.allclose(out[1], frames[1] * gain + target[0] - gain * q[0, 0])
    gain = (target[1] - target[0]) / (q[2, 1] - q[2, 0])
    assert np.allclose(out[3], frames[3] * gain + target[0] - gain * q[2, 0])


def test_align_gain_leaves_unfittable_clips_alone():
    frames = np.full((3, 118, 158), 9, np.uint8)
    out = mp4.align_gain(frames, np.array([], np.int64))
    assert out.dtype == np.float32 and (out == 9).all()


def test_blob_side_leaves_out_cooler_warmth_touching_the_animal():
    frame = np.zeros((118, 158), np.uint8)
    frame[50:60, 70:80] = 100
    frame[55:57, 40:70] = 40
    frame[20:24, 100:104] = 250
    assert mp4.blob_side(frame, 75, 55) == 10


def test_blob_side_takes_the_blob_under_the_point():
    frame = np.zeros((118, 158), np.uint8)
    frame[58:64, 60:80] = 200
    frame[52:56, 62:66] = 200
    assert mp4.blob_side(frame, 62, 60) == 20
    assert mp4.blob_side(frame, 63, 53) == 4


def test_track_regions_size_the_box_from_the_blob_and_drop_the_border():
    regions = mp4.track_regions([[80, 60, f] for f in range(3)], _video())
    assert regions.shape == (3, 5) and regions.dtype == np.int64
    x1, y1, x2, y2, _ = regions[0]
    assert ((x1 + x2) / 2, (y1 + y2) / 2) == (79, 59)
    assert x2 - x1 == y2 - y1 == 10
    assert list(regions[:, 4]) == [0, 1, 2]


def test_track_regions_keep_a_half_pixel_centre():
    regions = mp4.track_regions([[80.5, 60.5, 0]], _video(1))
    x1, y1, x2, y2 = regions[0, :4]
    assert ((x1 + x2) / 2, (y1 + y2) / 2) == (79.5, 59.5)
    assert abs((x2 - x1) - 10) <= 1


def test_every_box_takes_the_tracks_low_percentile_side():
    sides = (30, 6, 12, 18, 30)
    video = np.zeros((len(sides) + 1, 118, 158), np.uint8)
    for f, side in enumerate(sides):
        video[f : f + 1] = _video(1, blobs=((80, 60, side),))
    points = [[80, 60, f] for f in range(len(video))]
    regions = mp4.track_regions(points, video)
    assert list(regions[:, 2] - regions[:, 0]) == [22] * len(video)


def test_a_track_without_any_blob_gets_the_default_side():
    regions = mp4.track_regions([[80, 60, 0], [82, 60, 1]], _video(2, ()))
    assert list(regions[:, 2] - regions[:, 0]) == [mp4.DEFAULT_SIDE_PX] * 2


def test_points_past_the_last_frame_are_dropped():
    regions = mp4.track_regions([[80, 60, 0], [80, 60, 5]], _video(3))
    assert list(regions[:, 4]) == [0]


# Official-train tracks: the first 8 have HDF5 boxes of 34 px or more, so
# their view is wider than the 48 px floor; the rest sit on the floor.
PARITY_TRACKS = (
    (1327185, 1), (675406, 5), (1406322, 0), (1019226, 8), (1047321, 0),
    (1198910, 5), (1147596, 0), (1083433, 0),
    (752149, 0), (1275722, 1), (1501388, 0), (662088, 2), (1232295, 0),
    (1339069, 1), (1473980, 0), (1460584, 0),
)  # fmt: skip


def _corr(a, b):
    return np.corrcoef(a.ravel().astype(float), b.ravel().astype(float))[0, 1]


@pytest.fixture(scope="module")
def parity(data_dir):
    if not (data_dir / "full" / "videos").is_dir():
        pytest.skip("LILA videos not found")
    out = []
    for clip_id, track in PARITY_TRACKS:
        md = metadata.load_clip_metadata(
            data_dir / "full" / "individual-metadata", clip_id
        )
        clip = hdf5.read_clip(data_dir / "hdf" / f"{clip_id}.hdf5")
        normal, filtered = mp4.read_videos(data_dir / "full" / "videos", md)
        skip = mp4.calibration_frames(md)
        points = md["tracks"][track]["points"]
        out.append((clip, normal, filtered, skip, points))
    return out


def test_mp4_frames_are_the_hdf5_frames_without_the_border(parity):
    for clip, normal, _, skip, _ in parity:
        assert list(skip) == list(clip.ffc_frames)
        assert len(normal) == len(clip.thermals)
        f = len(normal) // 2
        h, w = normal.shape[1:]
        shifted = [
            _corr(normal[f], clip.thermals[f, d : d + h, d : d + w])
            for d in range(3)
        ]
        assert np.argmax(shifted) == mp4.BORDER_PX


def test_align_gain_follows_the_hdf5_temperatures(parity):
    raw, aligned = [], []
    for clip, normal, _, skip, _ in parity:
        b = mp4.BORDER_PX
        h = clip.thermals[:, b:-b, b:-b]
        raw.append(_corr(normal, h))
        aligned.append(_corr(mp4.align_gain(normal, skip), h))
    assert np.median(aligned) >= 0.95 > np.median(raw)


def test_mp4_tubes_follow_the_hdf5_tubes(parity):
    windows, motion, fixed = [], [], []
    for clip, normal, filtered, skip, points in parity:
        hdf = crops.usable_regions(
            hdf5.match_track(clip.tracks, points[0]).regions,
            len(clip.thermals),
            clip.ffc_frames,
        )
        ours = crops.usable_regions(
            mp4.track_regions(points, filtered), len(normal), skip
        )
        assert list(ours[:, 4]) == list(hdf[:, 4])
        aligned = mp4.align_gain(normal, skip)
        n = min(64, len(hdf))
        a = crops.track_tube_v3(
            clip.thermals,
            hdf,
            thermal.kelvin_scale(clip.thermals[0]),
            crops.clip_background(clip.thermals, clip.ffc_frames),
            n,
        )
        b = crops.track_tube_v3(
            aligned,
            ours,
            mp4.GREY_PER_K,
            crops.clip_background(aligned, skip),
            n,
        )
        windows.append((crops.track_window(hdf), crops.track_window(ours)))
        motion.append(_corr(a[:, 2], b[:, 2]))
        lit = (a[:, 0] < 250) & (b[:, 0] < 250)
        fixed.append(np.polyfit(a[:, 0][lit], b[:, 0][lit], 1)[0])
    w = np.array(windows)
    big = np.abs(np.log(w[:8, 1] / w[:8, 0])).mean()
    constant = np.abs(np.log(crops.V3_MIN_WINDOW / w[:8, 0])).mean()
    assert big < 0.5 * constant
    assert (w[8:, 1] == crops.V3_MIN_WINDOW).mean() >= 0.75
    assert np.median(motion) >= 0.65
    assert 0.55 <= np.median(fixed) <= 1.5
