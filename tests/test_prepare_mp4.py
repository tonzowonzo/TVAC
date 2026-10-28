import importlib.util
import pathlib
import sys

import numpy as np
import pytest

SCRIPT = pathlib.Path(__file__).parent.parent / "scripts" / "prepare.py"


def _prepare():
    spec = importlib.util.spec_from_file_location("prepare_script", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_mp4_source_needs_v3_inputs(tmp_path, capsys):
    module = _prepare()
    argv = sys.argv
    sys.argv = ["prepare.py", "--run", str(tmp_path)]
    sys.argv += ["--pool", "official-train", "--source", "mp4"]
    try:
        with pytest.raises(SystemExit) as e:
            module.main()
    finally:
        sys.argv = argv
    assert e.value.code == 2
    assert "--source mp4 needs --inputs v3" in capsys.readouterr().err


# Official-train tracks: three plain clips, one with flat-field corrections
# (752149) and two tracks of a clip with an FFC mid-track and a second
# animal (1006217).
TRACKS = (
    (1501388, 0), (1232295, 0), (1473980, 0), (752149, 0),
    (1006217, 0), (1006217, 1),
)  # fmt: skip


@pytest.fixture
def full_data(data_dir):
    for sub in ("full/videos", "hdf"):
        if not (data_dir / sub).is_dir():
            pytest.skip(f"{sub} not found")
    return data_dir


def _corr(a, b):
    return np.corrcoef(a.ravel().astype(float), b.ravel().astype(float))[0, 1]


def test_mp4_jobs_cut_the_same_tracks_as_hdf5_jobs(full_data):
    module = _prepare()
    for clip_id, track in TRACKS:
        out = {}
        for source in ("hdf5", "mp4"):
            job = module.Job(
                full_data,
                clip_id,
                [(0, track)],
                frozenset({0}),
                inputs="v3",
                source=source,
            )
            (result,), error = module._inputs(job)
            assert error is None
            out[source] = result
        a, b = out["hdf5"], out["mp4"]
        assert b.crop.shape == a.crop.shape == (32, 3, 48, 48)
        assert b.tube.shape == a.tube.shape
        assert np.isnan(b.start) and not np.isnan(a.start)
        assert "v_med" in b.features and "area_med" in b.features
        assert not any(k.startswith("hdf_") for k in b.features)
        fixed, stretched, motion = (
            _corr(a.crop[:, c], b.crop[:, c]) for c in range(3)
        )
        assert min(fixed, stretched) >= 0.75 and motion >= 0.4, clip_id


def test_unreadable_videos_keep_the_motion_features(full_data, tmp_path):
    module = _prepare()
    (tmp_path / "full" / "videos").mkdir(parents=True)
    (tmp_path / "full" / "individual-metadata").symlink_to(
        (full_data / "full" / "individual-metadata").resolve()
    )
    job = module.Job(
        tmp_path, 1501388, [(0, 0)], frozenset({0}), inputs="v3", source="mp4"
    )
    (result,), error = module._inputs(job)
    assert result.crop is None and result.tube is None
    assert "v_med" in result.features and "area_med" not in result.features
    assert error.startswith("mp4: ")
