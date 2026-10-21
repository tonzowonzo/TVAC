"""Rebuilds ledger rows and compares them with the published ledger.

Runs when both `TVAC_DATA` and `TVAC_RUNS` (with labels/ledger.parquet) are
set.
"""

import os
import pathlib

import pandas as pd
import pytest

from tvac.data import metadata
from tvac.labels import ledger

RUNS = pathlib.Path(os.environ.get("TVAC_RUNS", "runs"))
PUBLISHED = RUNS / "labels" / "ledger.parquet"
COLUMNS = [
    "piece",
    "orig_hdf5_track_ids",
    "orig_meta_track_idx",
    "orig_label_cacophony",
    "orig_label",
    "start_frame",
    "end_frame",
    "op",
    "heat_K",
    "flag_cold",
    "flag_footprint",
    "flag_duplicate",
    "new_label",
    "rule",
    "cover",
    "changed",
    "reason",
]


@pytest.fixture(scope="module")
def published():
    if not PUBLISHED.exists():
        pytest.skip("published ledger not found; set TVAC_RUNS")
    led = pd.read_parquet(PUBLISHED, columns=["clip", *COLUMNS])
    led = led[led["rule"].notna()].astype({"changed": bool})
    changed = led.loc[led["changed"], "clip"].drop_duplicates()
    rest = led.loc[~led["clip"].isin(changed), "clip"].drop_duplicates()
    clips = pd.concat(
        [changed.sample(40, random_state=0), rest.sample(40, random_state=0)]
    )
    return led[led["clip"].isin(clips)]


def test_rows_match_published_ledger(data_dir, published):
    md = data_dir / "full" / "individual-metadata"
    for clip, want in published.groupby("clip"):
        rows = ledger.clip_rows(
            metadata.load_clip_metadata(md, clip),
            data_dir / "hdf" / f"{clip}.hdf5",
            "none",
            "train",
        )
        got = pd.DataFrame(rows)[COLUMNS].reset_index(drop=True)
        want = want[COLUMNS].sort_values("piece").reset_index(drop=True)
        pd.testing.assert_frame_equal(
            got, want, check_dtype=False, obj=f"clip {clip}"
        )
