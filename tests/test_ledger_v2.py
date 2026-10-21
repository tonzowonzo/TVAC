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


def test_v2_rows_explain_a_blocked_flip(tmp_path):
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
    assert blob_row["rule"] == "fp-species-tracked"
    assert blob_row["new_label"] == "false-positive"
    assert not blob_row["changed"]
    assert "'possum' is already tracked" in blob_row["reason"]
    assert blob_row["rules_version"] == "v2"
    assert blob_row["animalness"] == 0.9
    assert blob_row["hot_K"] == 4.0
    v1_rows = ledger.clip_rows(
        meta, tmp_path / "1.hdf5", "train", "train", rules=transfer.RULES_V1
    )
    assert {r["rule"] for r in v1_rows} == {"animal", "clip-animal"}
    assert "rules_version" not in v1_rows[0]
