import os
import pathlib

import pytest


@pytest.fixture(scope="session")
def data_dir() -> pathlib.Path:
    root = pathlib.Path(os.environ.get("TVAC_DATA", "data"))
    if not (root / "full" / "individual-metadata").is_dir():
        pytest.skip("LILA data not found; set TVAC_DATA")
    return root
