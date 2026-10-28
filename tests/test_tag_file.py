import gzip
import pathlib

import pandas as pd
import pytest

from tvac.data import hdf5
from tvac.data import metadata

SHIPPED = pathlib.Path(__file__).parent.parent / "labels" / "hdf5_tags.csv.gz"


def _tracks(tags):
    return pd.DataFrame(
        {
            "clip": [10, 10, 11, 12],
            "track": [0, 1, 0, 0],
            "hdf5_tags": pd.Series(tags, dtype=object),
        }
    )


TAGS = [("bird/kiwi",), ("bird/kiwi", "bird"), None, ("possum",)]


@pytest.mark.parametrize("name", ["tags.csv.gz", "tags.csv"])
def test_tag_file_round_trips_through_the_class_mapping(tmp_path, name):
    tracks = _tracks(TAGS)
    path = tmp_path / name
    metadata.write_tag_file(tracks, path)
    with gzip.open(path, "rt") as f:
        assert f.read(len(metadata.TAG_FILE_NOTICE)) == metadata.TAG_FILE_NOTICE
    labels = metadata.read_tag_file(path, tracks)
    assert labels.tolist() == ["kiwi", None, None, "possum"]


def test_tag_file_bytes_depend_only_on_the_rows(tmp_path):
    metadata.write_tag_file(_tracks(TAGS), tmp_path / "a.csv.gz")
    metadata.write_tag_file(_tracks(TAGS), tmp_path / "b.csv.gz")
    a = (tmp_path / "a.csv.gz").read_bytes()
    assert a == (tmp_path / "b.csv.gz").read_bytes()


def test_tag_file_aligns_by_clip_and_track(tmp_path):
    path = tmp_path / "tags.csv.gz"
    metadata.write_tag_file(_tracks(TAGS), path)
    tracks = pd.DataFrame({"clip": [12, 10], "track": [0, 0]}, index=[5, 7])
    out = metadata.read_tag_file(path, tracks)
    assert out.tolist() == ["possum", "kiwi"] and list(out.index) == [5, 7]


def test_tag_file_refuses_tracks_it_does_not_list(tmp_path):
    path = tmp_path / "tags.csv.gz"
    metadata.write_tag_file(_tracks(TAGS), path)
    tracks = pd.DataFrame({"clip": [10, 13], "track": [0, 0]})
    with pytest.raises(ValueError, match="1 tracks are not in"):
        metadata.read_tag_file(path, tracks)


def test_tag_file_refuses_duplicates_and_unwritable_tags(tmp_path):
    tracks = _tracks(TAGS)
    tracks.loc[3, ["clip", "track"]] = [10, 0]
    with pytest.raises(ValueError, match="more than once"):
        metadata.write_tag_file(tracks, tmp_path / "t.csv.gz")
    with pytest.raises(ValueError, match="cannot write"):
        metadata.write_tag_file(
            _tracks([("a|b",), None, None, None]), tmp_path / "t.csv.gz"
        )


def test_shipped_tags_match_the_hdf5_files(data_dir):
    if not (data_dir / "hdf").is_dir():
        pytest.skip("HDF5 clips not found")
    rows = pd.read_csv(
        SHIPPED, comment="#", dtype={"human_tags": str}, keep_default_na=False
    )
    labels = metadata.read_tag_file(SHIPPED, rows)
    kiwi = rows["clip"][labels == "kiwi"].unique()[::50]
    untagged = rows["clip"][labels.isna()].unique()
    spread = rows["clip"].unique()[::5000]
    clips = sorted({*kiwi, *untagged, *spread})
    assert len(kiwi) >= 10 and len(untagged) >= 5
    for clip_id in clips:
        mine = rows[rows["clip"] == clip_id].sort_values("track")
        md = metadata.load_clip_metadata(
            data_dir / "full" / "individual-metadata", int(clip_id)
        )
        clip = hdf5.read_clip(data_dir / "hdf" / f"{clip_id}.hdf5", False)
        points = [md["tracks"][k]["points"][0] for k in mine["track"]]
        expected = [
            metadata.TAG_SEPARATOR.join(t or ())
            for t in hdf5.track_tags(clip, points)
        ]
        assert mine["human_tags"].tolist() == expected, clip_id
