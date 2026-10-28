import pathlib

import numpy as np
import pandas as pd
import pytest

from tvac.data import metadata
from tvac.features import physics

GOLDEN = pd.read_csv(pathlib.Path(__file__).with_name("golden_physics.csv"))


def test_golden_file_has_every_column():
    assert set(physics.PHYSICS_COLUMNS) <= set(GOLDEN.columns)


@pytest.mark.parametrize(
    "row",
    GOLDEN.to_dict("records"),
    ids=lambda r: f"{r['clip']}-{r['track']}",
)
def test_physics_matches_published_features(data_dir, row):
    meta = metadata.load_clip_metadata(
        data_dir / "full" / "individual-metadata", row["clip"]
    )
    got = physics.clip_physics(
        meta,
        data_dir / "hdf" / f"{row['clip']}.hdf5",
        data_dir / "full" / "videos",
        [row["track"]],
    )[row["track"]]
    want = {c: row[c] for c in physics.PHYSICS_COLUMNS}
    got = {c: got.get(c, np.nan) for c in physics.PHYSICS_COLUMNS}
    np.testing.assert_allclose(
        list(got.values()), list(want.values()), rtol=1e-5, atol=1e-6
    )


def test_clip_without_hdf5_keeps_motion_and_blob_features(data_dir, tmp_path):
    meta = metadata.load_clip_metadata(
        data_dir / "full" / "individual-metadata", 732119
    )
    got = physics.clip_physics(
        meta,
        tmp_path / "732119.hdf5",
        data_dir / "full" / "videos",
        [0],
    )[0]
    assert "v_med" in got and "area_med" in got
    assert not any(k.startswith("hdf_") for k in got)
