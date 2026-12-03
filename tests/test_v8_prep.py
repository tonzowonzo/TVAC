import importlib.util
import pathlib

import h5py
import numpy as np
import pandas as pd
import pytest

from tvac.data import hdf5
from tvac.features import physics
from tvac.fusion import pooling
from tvac.labels import repair
from tvac.labels import transfer
from tvac.tracking import fullframe

AUDIT_SCRIPT = (
    pathlib.Path(__file__).parent.parent / "scripts" / "audit_drop.py"
)


def _audit_mod():
    spec = importlib.util.spec_from_file_location("audit_drop", AUDIT_SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _write_hdf5(
    path: pathlib.Path,
    clip_id: int,
    *,
    model: str = "lepton3.5",
    shape: tuple[int, int, int] = (6, 120, 160),
    tracks: list[tuple[int, tuple[str, ...]]] | None = None,
) -> None:
    with h5py.File(path, "w") as f:
        f.attrs["clip_id"] = clip_id
        f.attrs["start_time"] = "2026-01-10T21:00:00+13:00"
        f.attrs["model"] = model
        f.attrs["ffc_frames"] = np.array([1], dtype=np.int64)
        f.create_dataset(
            "frames/thermals", data=np.full(shape, 29500, dtype=np.uint16)
        )
        if tracks is not None:
            grp = f.create_group("tracks")
            for tid, tags in tracks:
                tg = grp.create_group(str(tid))
                tg.attrs["id"] = tid
                tg.attrs["human_tags"] = np.array(tags, dtype="S")
                regs = np.array(
                    [[10, 10, 20, 20, i, 50, 0] for i in range(shape[0])],
                    dtype=np.int64,
                )
                tg.create_dataset("regions", data=regs)


def test_read_clip_handles_missing_tracks_group(tmp_path):
    p = tmp_path / "101.hdf5"
    _write_hdf5(p, 101, tracks=None)
    clip = hdf5.read_clip(p, frames=False)
    assert clip.id == 101
    assert clip.tracks == ()


def test_heat_ffc_frac_is_measured_before_usable_filtering():
    thermals = np.full((6, 120, 160), 29500, dtype=np.uint16)
    thermals[:, 10:20, 10:20] = 30000
    regs = np.array(
        [[10, 10, 20, 20, i, 50, 0] for i in range(6)], dtype=np.int64
    )
    clip = hdf5.Clip(
        id=1,
        thermals=thermals,
        ffc_frames=np.array([1, 2], dtype=np.int64),
        start_time="2026-01-10T21:00:00+13:00",
        model="lepton3.5",
        tracks=(hdf5.HdfTrack(id=1, regions=regs, human_tags=(), ai_tag=None),),
    )
    feats = physics._heat(clip, [15.0, 15.0, 0], 100.0)
    assert feats["hdf_ffc_frac"] == pytest.approx(2 / 6)


def test_track_physics_handles_mp4_less_metadata():
    meta = {
        "frame_rate": 9.0,
        "width": 160,
        "height": 120,
        "tracks": [{"points": [[10.0, 10.0, 0], [12.0, 10.0, 1]]}],
    }
    notes: list[str] = []
    out = physics.track_physics(meta, None, "/nonexistent", [0], notes=notes)
    assert 0 in out
    assert "v_mean" in out[0]
    assert any("KeyError" in n for n in notes)


def test_visit_smooth_can_skip_unknown_site_zero():
    logp = np.log(
        np.array(
            [
                [0.45, 0.55, 0.0001],
                [0.9, 0.05, 0.05],
                [0.45, 0.55, 0.0001],
                [0.9, 0.05, 0.05],
            ],
            dtype=float,
        )
    )
    tracks = pd.DataFrame(
        {
            "clip": [1, 2, 3, 4],
            "site": [0, 0, 7, 7],
            "t": [0.0, 10.0, 0.0, 10.0],
        }
    )
    out = pooling.visit_smooth(
        logp, tracks, beta=1.0, fp_class=2, skip_unknown_site=True
    )
    assert out[0].argmax() == 1
    assert out[2].argmax() == 0


def test_fullframe_box_cells_supports_non_160x120_resolution():
    rows, cols = fullframe.box_cells(
        160, 120, 320, 240, frame_h=240, frame_w=320
    )
    assert rows.start == fullframe.GRID_H // 2
    assert rows.stop == fullframe.GRID_H
    assert cols.start == fullframe.GRID_W // 2
    assert cols.stop == fullframe.GRID_W


def test_repair_inverted_box_and_velocity_frame_delta():
    inverted = np.array([[20, 20, 10, 10, 0, 10, 0]], dtype=np.int64)
    assert repair._median_area(inverted) == 1.0
    ra = np.array(
        [[10, 10, 20, 20, 0, 10, 0], [20, 10, 30, 20, 10, 10, 0]],
        dtype=np.int64,
    )
    rb = np.array([[25, 10, 35, 20, 15, 10, 0]], dtype=np.int64)
    ha = np.full(len(ra), 3.0)
    hb = np.full(len(rb), 3.0)
    d = repair._join_distance(
        (ra, ha, frozenset({0})),
        (rb, hb, frozenset({1})),
        repair.RepairParams(),
    )
    assert d == pytest.approx(0.0)


def test_transfer_nan_heat_fp_is_not_mislabeled_fp_but_hot():
    nt = np.array([[10, 10, 20, 20, f, 10, 0] for f in range(5)], np.int64)
    old = [
        transfer.LabelledTrack(id=1, regions=nt.copy(), label="false-positive"),
        transfer.LabelledTrack(
            id=2,
            regions=np.array(
                [[80, 80, 90, 90, f, 10, 0] for f in range(5)], np.int64
            ),
            label="possum",
        ),
    ]
    res = transfer._first_pass(
        nt,
        old,
        clip_animals={"possum"},
        thermals=None,
        scale=100.0,
        rules=transfer.Rules(),
        cut=False,
    )
    assert res.label == "false-positive"
    assert res.rule == "fp"


def test_audit_drop_detects_unmapped_tags_and_leakage(tmp_path, monkeypatch):
    from tvac.data import splits

    _write_hdf5(
        tmp_path / "10.hdf5",
        10,
        tracks=[(1, ("possum",)), (2, ("mystery_goat",))],
    )
    _write_hdf5(
        tmp_path / "20.hdf5",
        20,
        model="lepton3.5",
        shape=(6, 240, 320),
        tracks=[(3, ("deer",))],
    )
    _write_hdf5(tmp_path / "30.hdf5", 30, tracks=None)

    lila = tmp_path / "tracks.parquet"
    pd.DataFrame({"clip": [10, 20], "official": ["test", "train"]}).to_parquet(
        lila
    )
    monkeypatch.setattr(splits, "official_test_dev_clips", lambda: frozenset())

    mod = _audit_mod()
    rep = mod.audit_directory(tmp_path, lila_tracks=lila, workers=1)
    assert rep["n_files"] == 3
    assert rep["n_ok"] == 3
    assert rep["resolutions"]["240x320"] == 1
    assert rep["unmapped_tags"] == {"mystery_goat": 1}
    assert rep["leakage"]["overlap_cacophony_heldout"] == 1
    assert rep["leakage"]["overlap_lila_train"] == 1
