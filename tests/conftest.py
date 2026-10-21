import os
import pathlib

import pytest

DATA = pathlib.Path(os.environ.get("TVAC_DATA", "data"))

needs_data = pytest.mark.skipif(
    not (DATA / "full" / "individual-metadata").is_dir(),
    reason="LILA data not found; set TVAC_DATA",
)
