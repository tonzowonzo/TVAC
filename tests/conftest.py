import os
import pathlib

import pandas as pd
import pytest

from tvac.data import metadata
from tvac.data import splits


@pytest.fixture(scope="session")
def data_dir() -> pathlib.Path:
    root = pathlib.Path(os.environ.get("TVAC_DATA", "data"))
    if not (root / "full" / "individual-metadata").is_dir():
        pytest.skip("LILA data not found; set TVAC_DATA")
    return root


@pytest.fixture(scope="session")
def track_table(data_dir) -> pd.DataFrame:
    t = metadata.track_table(data_dir / "full" / "individual-metadata")
    official = splits.official_split(
        data_dir
        / "splits_official"
        / "new-zealand-wildlife-thermal-imaging-splits.json"
    )
    return splits.assign_splits(t, official)
