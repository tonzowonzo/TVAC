import numpy as np

from tvac.data import splits
from tvac.evaluation import cameras


def test_named_sites_are_their_own_unit_and_location_0_is_cut_at_jumps():
    sites = np.array([7, 0, 0, 0, 0, 7, 12, 0])
    clips = np.array([50, 100, 3100, 6101, 100, 9000, 20, 6200])
    units = cameras.camera_units(sites, clips)
    assert units.tolist() == [7, -1, -1, -2, -1, 7, 12, -2]
    assert units.dtype == np.int64
    assert cameras.camera_units(sites, clips, gap=50).tolist() == [
        7,
        -1,
        -2,
        -3,
        -1,
        7,
        12,
        -4,
    ]


def test_batches_depend_on_the_clips_given():
    sites = np.zeros(3, int)
    clips = np.array([100, 2000, 4000])
    assert cameras.camera_units(sites, clips).tolist() == [-1, -1, -1]
    assert cameras.camera_units(sites[[0, 2]], clips[[0, 2]]).tolist() == [
        -1,
        -2,
    ]


def test_tracks_without_location_0_keep_their_sites():
    sites = np.array([3, 3, 9])
    assert cameras.camera_units(sites, np.arange(3)).tolist() == [3, 3, 9]
    assert len(cameras.camera_units(sites[:0], sites[:0])) == 0


def test_official_test_split_has_the_published_camera_units(track_table):
    official = splits.test_rows(track_table, "official")
    assert len(official) == 30118
    unit = np.full(len(track_table), np.iinfo(np.int64).max)
    unit[official] = cameras.camera_units(
        track_table["site"].to_numpy()[official],
        track_table["clip"].to_numpy()[official],
    )
    whole = np.unique(unit[official])
    assert ((whole < 0).sum(), (whole >= 0).sum()) == (76, 62)
    dev = np.unique(unit[splits.test_rows(track_table, "official-dev")])
    held = np.unique(unit[splits.test_rows(track_table, "official-heldout")])
    assert (held < 0).sum() == 69
    shared = np.intersect1d(dev, held)
    assert len(shared) == 58 and (shared < 0).all()
