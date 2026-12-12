import datetime
import json
import pathlib
import subprocess
import types

import numpy as np
import pytest

from tvac.data import classes
from tvac.data import cptv


def test_v8_classes_preserve_chicken_and_weka_without_breaking_v7():
    assert len(classes.CACOPHONY_CLASSES) == 16
    assert len(classes.CLASSES) == 17
    assert len(classes.CACOPHONY_V8_CLASSES) == 18
    assert len(classes.V8_CLASSES) == 19
    assert "chicken" in classes.CACOPHONY_V8_CLASSES
    assert "weka" in classes.CACOPHONY_V8_CLASSES

    # Default 17-class LILA parity unchanged.
    assert classes.track_class(["chicken"]) == "bird"
    assert classes.track_class(["stoat"]) == "mustelid"

    # 18/19-class v8 preserves chicken and weka while still regrouping aliases.
    assert (
        classes.track_class(["chicken"], class_set=classes.V8_CLASSES)
        == "chicken"
    )
    assert classes.track_class(["weka"], class_set=classes.V8_CLASSES) == "weka"
    assert (
        classes.track_class(["stoat"], class_set=classes.V8_CLASSES)
        == "mustelid"
    )


def test_parse_positions_order_and_frame_number_and_blank():
    pos = [
        {"x": 10, "y": 20, "width": 8, "height": 6, "order": 5, "mass": 12},
        {"x": 11, "y": 20, "width": 8, "height": 6, "order": 6, "blank": True},
        {"x": 12, "y": 21, "width": 7, "height": 5, "frame_number": 3},
        {"x": 0, "y": 0, "width": 0, "height": 5, "order": 7},
    ]
    arr = cptv._parse_positions(pos)
    assert arr.dtype == np.int64
    assert arr.shape == (2, 7)
    # Sorted by frame index (3 then 5).
    assert arr[0].tolist() == [12, 21, 19, 26, 3, 0, 0]
    assert arr[1].tolist() == [10, 20, 18, 26, 5, 12, 0]


def test_parse_human_tags_ignores_automatic():
    raw_tags = [
        {"automatic": True, "what": "possum", "confidence": 0.99},
        {"automatic": False, "what": "Mustelid", "confidence": 0.8},
        {"automatic": False, "what": "mustelid", "confidence": 0.9},
    ]
    tags, conf = cptv._parse_human_tags(raw_tags)
    assert tags == ("mustelid",)
    assert conf == 0.9


def test_read_clip_skips_background_and_detects_ffc(tmp_path, monkeypatch):
    def _fr(val, bg=False, on_s=100.0, ffc_s=0.0):
        return types.SimpleNamespace(
            pix=np.full((120, 160), val, dtype=np.uint16),
            background_frame=bg,
            time_on=datetime.timedelta(seconds=on_s),
            last_ffc_time=datetime.timedelta(seconds=ffc_s),
        )

    fake_frames = [
        _fr(29000, bg=True, on_s=0.0, ffc_s=0.0),
        _fr(29100, bg=False, on_s=100.0, ffc_s=95.0),  # FFC (5s < 10s)
        _fr(29200, bg=False, on_s=100.1, ffc_s=50.0),  # clean
    ]

    class _FakeReader:
        model = b"lepton3.5"
        timestamp = datetime.datetime(2024, 1, 2, 3, 4, 5, tzinfo=datetime.UTC)

        def __init__(self, _fh):
            pass

        def __iter__(self):
            return iter(fake_frames)

    monkeypatch.setattr(cptv, "CPTVReader", _FakeReader)
    clip_path = tmp_path / "12345-test.cptv"
    clip_path.write_bytes(b"stub")
    meta_path = tmp_path / "12345-test.txt"
    meta_path.write_text(
        json.dumps(
            {
                "id": 12345,
                "model": "lepton3.5",
                "recordingDateTime": "2024-01-02T03:04:05Z",
                "Tracks": [
                    {
                        "id": 99,
                        "positions": [
                            {
                                "x": 10,
                                "y": 10,
                                "width": 12,
                                "height": 12,
                                "order": 1,
                                "mass": 20,
                            }
                        ],
                        "tags": [
                            {"automatic": True, "what": "rodent"},
                            {
                                "automatic": False,
                                "what": "weka",
                                "confidence": 0.85,
                            },
                        ],
                    }
                ],
            }
        )
    )

    clip = cptv.read_clip_any(clip_path)
    assert clip.id == 12345
    assert clip.model == "lepton3.5"
    assert clip.thermals.shape == (2, 120, 160)
    assert int(clip.thermals[0, 0, 0]) == 29100
    assert clip.ffc_frames.tolist() == [0]
    assert len(clip.tracks) == 1
    assert clip.tracks[0].human_tags == ("weka",)
    assert clip.tracks[0].human_confidence == 0.85
    assert clip.tracks[0].regions.shape == (1, 7)


def test_classes_for_run_and_by_count(tmp_path):
    assert classes.for_run(tmp_path) == classes.CLASSES
    (tmp_path / "classes.json").write_text(json.dumps(list(classes.V8_CLASSES)))
    assert classes.for_run(tmp_path) == classes.V8_CLASSES
    assert classes.by_count(17) == classes.CLASSES
    assert classes.by_count(19) == classes.V8_CLASSES
    with pytest.raises(ValueError, match="unsupported class count"):
        classes.by_count(12)


def test_run_cloud_v8_help():
    script = (
        pathlib.Path(__file__).resolve().parents[1]
        / "scripts"
        / ("run_cloud_v8.sh")
    )
    res = subprocess.run(
        ["bash", str(script), "--help"],
        check=True,
        capture_output=True,
        text=True,
    )
    assert "--stage" in res.stdout
    assert "v8" in res.stdout.lower()


def test_v8_physics_token_columns_and_features():
    from tvac.features import heat
    from tvac.features import motion
    from tvac.features import physics

    assert len(physics.TOKEN_COLUMNS) == 71
    assert len(physics.V8_TOKEN_COLUMNS) == 76
    assert (
        physics.token_columns_for_frame(physics.TOKEN_COLUMNS)
        == physics.TOKEN_COLUMNS
    )
    assert (
        physics.token_columns_for_frame(physics.V8_TOKEN_COLUMNS)
        == physics.V8_TOKEN_COLUMNS
    )
    assert physics.token_columns_by_count(0) == ()
    assert physics.token_columns_by_count(71) == physics.TOKEN_COLUMNS
    assert physics.token_columns_by_count(76) == physics.V8_TOKEN_COLUMNS
    with pytest.raises(ValueError, match="unsupported physics feature count"):
        physics.token_columns_by_count(42)

    # Synthetic 20-frame thermal clip with a pre-existing warm spot & cooling.
    thermals = np.full((20, 40, 40), 29000, dtype=np.uint16)
    thermals[0:6, 10:18, 10:18] = 29400  # +4 K pre-track heat
    for t in range(6, 20):
        thermals[t, 10:18, 10:18] = 29500 - 20 * (t - 6)
    regs = np.array(
        [[10, 10, 18, 18, f, 20, 0] for f in range(6, 20)], dtype=np.int64
    )
    hf = heat.track_heat_features(
        thermals, regs, np.array([], dtype=np.int64), 100.0
    )
    assert np.isclose(hf["hdf_dt_pre_track"], 4.0, atol=0.1)
    assert hf["hdf_dt_trend"] < 0.0

    # Oscillating vertical motion triggers vy_sign_flips == 1.0.
    pts = [
        [10.0 + i, 10.0 + (2.0 if i % 2 else 0.0), float(i)] for i in range(8)
    ]
    mf = motion.point_features(pts, 9.0, 40, 40)
    assert np.isclose(mf["vy_sign_flips"], 1.0)

    merged = {**hf, **mf}
    physics.add_v8_derived(merged)
    assert np.isfinite(merged["v_body_len"]) and merged["v_body_len"] > 0.0


@pytest.mark.parametrize("endian", [">i2", "<i2"])
def test_compat_cptv_reader_decodes_both_endianness_bw16(endian):
    import struct

    reader = object.__new__(cptv.CPTVReader)
    reader.x_resolution = 8
    reader.y_resolution = 6
    n_pix = reader.x_resolution * reader.y_resolution
    rng = np.random.default_rng(7)
    # Realistic smooth thermal frame in centi-kelvin around 29,000 (~17 C)
    deltas = rng.integers(-40, 41, size=n_pix - 1, dtype=np.int16)
    s0 = 29100
    expected_linear = np.cumsum(
        np.concatenate(([s0], deltas.astype(np.int32)))
    ).astype(np.int16)
    expected_pix = expected_linear[reader._get_snake()].astype(np.uint16)

    payload = struct.pack("<i", s0) + deltas.astype(endian).tobytes()
    source = np.frombuffer(payload, dtype=np.uint8)
    current = np.zeros(n_pix, dtype=np.int16)
    decoded = reader._decompress_frame(current, source, packed_bit_width=16)
    np.testing.assert_array_equal(decoded, expected_pix)


def test_patch_bw16_crops_affected_rows_and_help():
    import sys

    import pandas as pd

    from scripts import patch_bw16_crops

    phys = pd.DataFrame(
        {"hdf_dt_max_med": [2.5, 325.0, float("nan"), 12.0, 318.4]}
    )
    rows = patch_bw16_crops.affected_rows(phys, threshold_k=100.0)
    np.testing.assert_array_equal(rows, np.array([1, 4]))

    script = (
        pathlib.Path(__file__).resolve().parents[1]
        / "scripts"
        / "patch_bw16_crops.py"
    )
    res = subprocess.run(
        [sys.executable, str(script), "--help"],
        check=True,
        capture_output=True,
        text=True,
    )
    assert "--dt-threshold" in res.stdout
    assert "--dry-run" in res.stdout
