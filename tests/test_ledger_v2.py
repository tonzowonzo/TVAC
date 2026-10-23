import h5py
import numpy as np
from labels_scene import scene

from tvac.labels import ledger
from tvac.labels import transfer


def _write_clip(path, thermals, regions, tags):
    with h5py.File(path, "w") as f:
        f.attrs.update(
            clip_id=1, start_time="2022-04-26T20:00:00+12:00", model="lepton3.5"
        )
        f["frames/thermals"] = thermals
        for i, (r, tag) in enumerate(zip(regions, tags, strict=True)):
            g = f.create_group(f"tracks/{i}")
            g["regions"] = r.astype(np.uint16)
            g.attrs["id"] = i
            g.attrs["human_tags"] = np.array([tag], dtype=object)
            g.attrs["human_tag_confidence"] = 0.5 + i / 10
            g.attrs["ai_tag"] = f"ai-{tag}"


def test_v2_rows_explain_a_verified_flip(tmp_path):
    possum = [(f, 30, 30, 5.0) for f in range(20)]
    blob = [(f, 120, 90, 4.0) for f in range(5, 15)]
    th, regions = scene(20, [possum, blob])
    _write_clip(tmp_path / "1.hdf5", th, regions, ["possum", "false-positive"])
    meta = {"labels": ["possum"], "location": 7, "tracks": []}
    trajectories = {1: (np.arange(2, 8), np.full(6, 0.9))}
    rows = ledger.clip_rows(
        meta,
        tmp_path / "1.hdf5",
        "train",
        "train",
        rules=transfer.RULES_V2,
        trajectories=trajectories,
    )
    blob_row = next(r for r in rows if r["orig_label"] == "false-positive")
    assert blob_row["rule"] == "clip-animal"
    assert blob_row["new_label"] == "possum"
    assert blob_row["changed"]
    assert "full-frame animal-ness is 0.90" in blob_row["reason"]
    assert blob_row["rules_version"] == "v2"
    assert blob_row["animalness"] == 0.9
    assert blob_row["hot_K"] == 4.0
    v1_rows = ledger.clip_rows(
        meta, tmp_path / "1.hdf5", "train", "train", rules=transfer.RULES_V1
    )
    assert {r["rule"] for r in v1_rows} == {"animal", "clip-animal"}
    assert "rules_version" not in v1_rows[0]


def _rows(tmp_path, tracks, tags, n_frames, rules, trajectories=None):
    th, regions = scene(n_frames, tracks)
    _write_clip(tmp_path / "1.hdf5", th, regions, tags)
    meta = {"labels": [], "location": 7, "tracks": []}
    return ledger.clip_rows(
        meta,
        tmp_path / "1.hdf5",
        "train",
        "train",
        rules=rules,
        trajectories=trajectories or {},
    )


def test_v2_merged_piece_takes_its_longest_sources_label(tmp_path):
    short = [(f, 20 + 2 * f, 60, 4.0) for f in range(6)]
    long = [(f, 20 + 2 * f, 60, 4.0) for f in range(10, 30)]
    tracks, tags = [short, long], ["rat", "possum"]
    (v1,) = _rows(tmp_path, tracks, tags, 30, transfer.RULES_V1)
    (v2,) = _rows(tmp_path, tracks, tags, 30, transfer.RULES_V2)
    assert v1["op"] == v2["op"] == "merged"
    assert (v1["orig_label"], v1["orig_cacophony_ai_tag"]) == (
        "rodent",
        "ai-rat",
    )
    assert v1["orig_tag_conf"] == 0.5
    assert (v2["orig_label"], v2["orig_cacophony_ai_tag"]) == (
        "possum",
        "ai-possum",
    )
    assert v2["orig_tag_conf"] == 0.6


def test_v2_split_ignores_boxes_past_the_clip(tmp_path):
    track = [(f, 40, 40, 4.0) for f in range(20)]
    th, regions = scene(20, [track])
    beyond = np.array([[37, 37, 43, 43, f, 36, 0] for f in range(20, 30)])
    regions = [np.concatenate([regions[0], beyond])]
    _write_clip(tmp_path / "1.hdf5", th, regions, ["possum"])
    meta = {"labels": ["possum"], "location": 7, "tracks": []}
    args = (meta, tmp_path / "1.hdf5", "train", "train")
    (v1,) = ledger.clip_rows(*args, rules=transfer.RULES_V1)
    (v2,) = ledger.clip_rows(*args, rules=transfer.RULES_V2, trajectories={})
    assert v1["op"] == "split"
    assert v2["op"] == "unchanged"


def test_v1_reasons_ignore_animalness(tmp_path):
    blob = [(f, 120, 90, 4.0) for f in range(5, 15)]
    th, regions = scene(20, [blob])
    _write_clip(tmp_path / "1.hdf5", th, regions, ["false-positive"])
    meta = {"labels": ["possum"], "location": 7, "tracks": []}
    (row,) = ledger.clip_rows(
        meta,
        tmp_path / "1.hdf5",
        "train",
        "train",
        rules=transfer.RULES_V1,
        trajectories={0: (np.arange(2, 8), np.full(6, 0.9))},
    )
    assert row["rule"] == "clip-animal"
    assert "animal-ness" not in row["reason"]
