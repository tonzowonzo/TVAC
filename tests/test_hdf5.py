import json

import h5py
import numpy as np
import pandas as pd
import pytest

from tvac.data import hdf5
from tvac.data import metadata


def _box(cx, cy, frame, half=4):
    return [cx - half, cy - half, cx + half, cy + half, frame, 10, 0]


@pytest.fixture
def clip_file(tmp_path):
    path = tmp_path / "7.hdf5"
    with h5py.File(path, "w") as f:
        f.attrs.update(
            clip_id=7,
            start_time="2022-04-26T20:43:18+12:00",
            model="lepton3",
            ffc_frames=np.array([3], np.uint16),
        )
        f["frames/thermals"] = np.full((10, 120, 160), 3000, np.uint16)
        tracks = {
            "1": ([_box(50, 40, i) for i in range(2, 6)], ["rat"]),
            "2": ([_box(50, 40, i) for i in range(2, 9)], ["possum"]),
            "3": ([_box(100, 80, i) for i in range(0, 9)], []),
        }
        for k, (rows, tags) in tracks.items():
            g = f.create_group(f"tracks/{k}")
            g["regions"] = np.array(rows, np.uint16)
            g.attrs["id"] = int(k)
            if tags:
                g.attrs["human_tags"] = np.array(tags, dtype=object)
    return path


def test_read_clip(clip_file):
    clip = hdf5.read_clip(clip_file)
    assert clip.id == 7
    assert clip.thermals.shape == (10, 120, 160)
    assert clip.ffc_frames.tolist() == [3]
    assert [t.human_tags for t in clip.tracks] == [("rat",), ("possum",), ()]
    assert clip.tracks[0].regions.dtype == np.int64


def test_read_clip_without_frames(clip_file):
    clip = hdf5.read_clip(clip_file, frames=False)
    assert clip.thermals.size == 0
    assert len(clip.tracks) == 3


def test_match_track_prefers_longest_track_at_the_point(clip_file):
    tracks = hdf5.read_clip(clip_file, frames=False).tracks
    assert hdf5.match_track(tracks, (50.0, 40.0, 2)).id == 2
    assert hdf5.match_track(tracks, (100.5, 80.5, 4)).id == 3


def test_match_track_prefers_a_track_starting_at_the_point(tmp_path):
    path = tmp_path / "9.hdf5"
    with h5py.File(path, "w") as f:
        f.attrs.update(clip_id=9, start_time="2022-04-26T20:43:18+12:00")
        f["frames/thermals"] = np.full((30, 120, 160), 3000, np.uint16)
        for k, frames in {"1": range(0, 30), "2": range(10, 20)}.items():
            g = f.create_group(f"tracks/{k}")
            g["regions"] = np.array(
                [_box(60, 60, i) for i in frames], np.uint16
            )
            g.attrs["id"] = int(k)
    tracks = hdf5.read_clip(path, frames=False).tracks
    assert hdf5.match_track(tracks, (60.0, 60.0, 10)).id == 2
    assert hdf5.match_track(tracks, (60.0, 60.0, 11)).id == 2
    assert hdf5.match_track(tracks, (60.0, 60.0, 15)).id == 1


def test_match_track_prefers_an_exact_start_over_one_a_frame_away(tmp_path):
    path = tmp_path / "9.hdf5"
    with h5py.File(path, "w") as f:
        f.attrs.update(clip_id=9, start_time="2022-04-26T20:43:18+12:00")
        f["frames/thermals"] = np.full((60, 120, 160), 3000, np.uint16)
        for k, frames in {"1": range(8, 58), "2": range(9, 40)}.items():
            g = f.create_group(f"tracks/{k}")
            g["regions"] = np.array(
                [_box(45, 68, i) for i in frames], np.uint16
            )
            g.attrs["id"] = int(k)
    tracks = hdf5.read_clip(path, frames=False).tracks
    assert hdf5.match_track(tracks, (45.0, 68.0, 9)).id == 2


@pytest.mark.parametrize(
    "point", [(50.0, 40.0, 9), (52.0, 40.0, 2), (0.0, 0.0, 0)]
)
def test_match_track_none_when_no_box_at_point(clip_file, point):
    tracks = hdf5.read_clip(clip_file, frames=False).tracks
    assert hdf5.match_track(tracks, point) is None


def test_tracks_compare_by_identity(clip_file):
    clip = hdf5.read_clip(clip_file, frames=False)
    assert clip.tracks[2] in clip.tracks


def test_tag_labels_map_each_metadata_track_to_its_hdf5_tags(clip_file):
    clip = hdf5.read_clip(clip_file, frames=False)
    points = [(50.0, 40.0, 2), (100.5, 80.5, 4), (0.0, 0.0, 0)]
    assert hdf5.tag_labels(clip, points) == ["possum", None, None]


def test_tag_labels_keep_hierarchical_kiwi_tags(tmp_path):
    path = tmp_path / "8.hdf5"
    with h5py.File(path, "w") as f:
        f.attrs.update(clip_id=8, start_time="2022-04-26T20:43:18+12:00")
        f["frames/thermals"] = np.full((4, 120, 160), 3000, np.uint16)
        g = f.create_group("tracks/1")
        g["regions"] = np.array([_box(30, 30, i) for i in range(4)], np.uint16)
        g.attrs["id"] = 1
        g.attrs["human_tags"] = np.array(["bird/kiwi"], dtype=object)
    clip = hdf5.read_clip(path, frames=False)
    assert hdf5.tag_labels(clip, [(30.0, 30.0, 1)]) == ["kiwi"]


@pytest.mark.parametrize("workers", [1, 2])
def test_hdf5_labels_align_with_the_table_and_record_unreadable_clips(
    clip_file, tmp_path, workers
):
    meta_dir = tmp_path / "meta"
    meta_dir.mkdir()
    points = [{"points": [[50.0, 40.0, 2]]}, {"points": [[100.5, 80.5, 4]]}]
    for clip_id in (7, 99):
        (meta_dir / f"{clip_id}_metadata.json").write_text(
            json.dumps({"id": clip_id, "tracks": points})
        )
    table = pd.DataFrame(
        {"clip": [99, 7, 7], "track": [0, 1, 0]}, index=[30, 10, 20]
    )
    labels, errors = metadata.hdf5_labels(
        table, meta_dir, clip_file.parent, workers
    )
    assert labels.loc[[10, 20, 30]].tolist() == [None, "possum", None]
    assert list(errors) == [99]


def test_label_indices_mark_missing_hdf5_labels():
    t = pd.DataFrame(
        {"label": ["bird", "bird", "cat"], "label_hdf5": ["kiwi", None, "cat"]}
    )
    assert metadata.label_indices(t).tolist() == [0, 0, 1]
    assert metadata.label_indices(t, "hdf5").tolist() == [8, -1, 1]


def test_label_indices_reject_unknown_classes_and_missing_columns():
    with pytest.raises(ValueError, match="horse"):
        metadata.label_indices(pd.DataFrame({"label": ["bird", "horse"]}))
    with pytest.raises(KeyError, match="--hdf5-labels"):
        metadata.label_indices(pd.DataFrame({"label": ["bird"]}), "hdf5")
