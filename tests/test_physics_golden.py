import pathlib

import numpy as np
import pandas as pd
import pytest

from tvac.data import metadata
from tvac.features import physics

GOLDEN = pd.read_csv(pathlib.Path(__file__).with_name("golden_physics.csv"))


def test_golden_file_has_every_column():
    assert set(physics.PHYSICS_COLUMNS) <= set(GOLDEN.columns)


@pytest.mark.parametrize("row", GOLDEN.to_dict("records"), ids=str)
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
