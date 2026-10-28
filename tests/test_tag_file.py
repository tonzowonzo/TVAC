import gzip
import pathlib

import numpy as np
import pandas as pd
import pytest

from tvac.data import hdf5
from tvac.data import metadata

SHIPPED = pathlib.Path(__file__).parent.parent / "labels" / "hdf5_tags.csv.gz"


def _tracks(labels):
    return pd.DataFrame(
        {
            "clip": [10, 10, 11],
            "track": [0, 1, 0],
            "label_hdf5": pd.Series(labels, dtype=object),
        }
    )


def test_tag_file_round_trips_with_its_notice(tmp_path):
    tracks = _tracks(["bird", None, "kiwi"])
    path = tmp_path / "tags.csv.gz"
    metadata.write_tag_file(tracks, path)
    with gzip.open(path, "rt") as f:
        head = f.read(len(metadata.TAG_FILE_NOTICE))
    assert head == metadata.TAG_FILE_NOTICE
    assert "Permissive 1.0" in head and "changed" in head
    assert metadata.read_tag_file(path, tracks).tolist() == [
        "bird",
        None,
        "kiwi",
    ]


def test_tag_file_aligns_by_clip_and_track(tmp_path):
    path = tmp_path / "tags.csv.gz"
    metadata.write_tag_file(_tracks(["bird", "cat", "kiwi"]), path)
    tracks = pd.DataFrame({"clip": [11, 12, 10], "track": [0, 0, 1]})
    out = metadata.read_tag_file(path, tracks)
    assert out.tolist() == ["kiwi", None, "cat"]
    assert list(out.index) == list(tracks.index)


def test_tag_file_refuses_a_track_listed_twice(tmp_path):
    path = tmp_path / "tags.csv.gz"
    tracks = _tracks(["bird", "cat", "kiwi"])
    tracks.loc[2, ["clip", "track"]] = [10, 0]
    metadata.write_tag_file(tracks, path)
    with pytest.raises(ValueError, match="more than once"):
        metadata.read_tag_file(path, tracks)


def test_shipped_tags_match_the_hdf5_files(data_dir):
    if not (data_dir / "hdf").is_dir():
        pytest.skip("HDF5 clips not found")
    tags = pd.read_csv(SHIPPED, comment="#", dtype={"label_hdf5": object})
    assert not tags.duplicated(["clip", "track"]).any()
    clips = np.unique(tags["clip"])[::3000]
    for clip_id in clips:
        rows = tags[tags["clip"] == clip_id].sort_values("track")
        md = metadata.load_clip_metadata(
            data_dir / "full" / "individual-metadata", int(clip_id)
        )
        clip = hdf5.read_clip(data_dir / "hdf" / f"{clip_id}.hdf5", False)
        points = [md["tracks"][k]["points"][0] for k in rows["track"]]
        expected = hdf5.tag_labels(clip, points)
        got = [None if pd.isna(v) else v for v in rows["label_hdf5"]]
        assert got == expected, clip_id
