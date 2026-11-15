import numpy as np
import pytest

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
    assert cameras.site_units(np.array([0, 5])).tolist() == [0, 5]


def test_sites_must_be_non_negative_integers():
    clips = np.arange(2)
    for bad in (np.array([1.0, np.nan]), np.array(["0", "7"])):
        with pytest.raises(ValueError, match="must be integers"):
            cameras.camera_units(bad, clips)
        with pytest.raises(ValueError, match="must be integers"):
            cameras.official_test_units(bad, clips)
    with pytest.raises(ValueError, match="negative sites"):
        cameras.site_units(np.array([-1, 0]))


def test_official_test_units_use_the_frozen_batches():
    frozen = splits.official_test_camera_batches()
    assert len(frozen) == 15253
    assert sorted(set(frozen.values())) == list(range(76))
    clips = np.array(sorted(frozen))
    batch = np.array([frozen[c] for c in clips])
    assert (np.diff(batch) >= 0).all()
    assert ((np.diff(clips) > cameras.BATCH_GAP) == (np.diff(batch) == 1)).all()
    some = clips[[0, len(clips) // 2, -1]]
    sites = np.array([0, 0, 0, 44])
    units = cameras.official_test_units(sites, np.append(some, 5))
    assert units.tolist() == [-1, -1 - frozen[some[1]], -76, 44]
    assert cameras.official_test_units(sites[[1]], some[[1]]).tolist() == [
        -1 - frozen[some[1]]
    ]
    with pytest.raises(ValueError, match="1 location-less tracks"):
        cameras.official_test_units(np.array([0, 0]), np.array([some[0], -5]))


def test_official_test_split_has_the_published_camera_units(track_table):
    official = splits.test_rows(track_table, "official")
    assert len(official) == 30118
    sites = track_table["site"].to_numpy()
    clips = track_table["clip"].to_numpy()
    unit = cameras.site_units(sites)
    unit[official] = cameras.official_test_units(
        sites[official], clips[official]
    )
    assert np.array_equal(
        unit[official], cameras.camera_units(sites[official], clips[official])
    )
    whole = np.unique(unit[official])
    assert ((whole < 0).sum(), (whole >= 0).sum()) == (76, 62)
    dev = np.unique(unit[splits.test_rows(track_table, "official-dev")])
    held = np.unique(unit[splits.test_rows(track_table, "official-heldout")])
    assert (held < 0).sum() == 69
    shared = np.intersect1d(dev, held)
    assert len(shared) == 58 and (shared < 0).all()
