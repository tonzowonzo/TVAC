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


# Official-train clips with one track each and no flat-field corrections.
CLIPS = ((1501388, 0), (1232295, 0), (1473980, 0))


def test_mp4_jobs_cut_the_same_tracks_as_hdf5_jobs(data_dir):
    if not (data_dir / "full" / "videos").is_dir():
        pytest.skip("LILA videos not found")
    module = _prepare()
    stretched = []
    for clip_id, track in CLIPS:
        out = {}
        for source in ("hdf5", "mp4"):
            job = module.Job(
                data_dir,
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
        stretched.append(
            np.corrcoef(
                a.crop[:, 1].ravel().astype(float),
                b.crop[:, 1].ravel().astype(float),
            )[0, 1]
        )
    assert np.median(stretched) >= 0.7
