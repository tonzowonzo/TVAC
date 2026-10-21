import os
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
from conftest import DATA
from conftest import needs_data

from tvac.data import metadata
from tvac.data import splits


def _tracks():
    rng = np.random.default_rng(1)
    rows = []
    for site in range(60):
        for clip in range(5):
            cid = site * 100 + clip
            for label in rng.choice(["bird", "possum", "rodent"], 3):
                rows.append((cid, site, label))
    for site in (900, 901):
        for clip in range(20):
            for label in ("kiwi", "deer"):
                rows.append((site * 100 + clip, site, label))
    df = pd.DataFrame(rows, columns=["clip", "site", "label"])
    df["track"] = df.groupby("clip").cumcount()
    return df


def test_rare_classes_split_by_clip_common_by_site():
    t = _tracks()
    t["split"] = splits.balanced_val_split(t)
    for label in ("kiwi", "deer"):
        is_val = (t["label"] == label) & (t["split"] == "val")
        val_clips = t.loc[is_val, "clip"].nunique()
        assert val_clips == round(0.15 * 40)
    common = t[~t["label"].isin(["kiwi", "deer"])]
    assert common.groupby("site")["split"].nunique().max() == 1
    frac = common["split"].eq("val").groupby(common["label"]).mean()
    assert ((frac >= 0.12) & (frac <= 0.20)).all()


def test_balanced_val_split_ignores_hash_seed(tmp_path):
    t = _tracks()
    t.to_parquet(tmp_path / "t.parquet")
    code = (
        "import pandas as pd, sys; from tvac.data import splits; "
        f"t = pd.read_parquet('{tmp_path / 't.parquet'}'); "
        "sys.stdout.write(''.join(s[0] for s in splits.balanced_val_split(t)))"
    )
    outs = {
        subprocess.run(
            [sys.executable, "-c", code],
            env={**os.environ, "PYTHONHASHSEED": seed},
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        for seed in ("1", "2", "3", "4")
    }
    assert len(outs) == 1


def test_our_split_is_half_of_sites_and_disjoint():
    sites = splits.our_split_sites()
    assert len(sites) == 471
    assert sum(v == "test" for v in sites.values()) == 236


def test_assign_splits():
    t = pd.DataFrame({"clip": [1, 2, 3], "site": [-1, -1, -1]})
    test_site = next(
        s for s, p in splits.our_split_sites().items() if p == "test"
    )
    t.loc[0, "site"] = test_site
    out = splits.assign_splits(t, {1: "test", 2: "train"})
    assert out["test"].tolist() == [True, False, False]
    assert out["official"].tolist() == ["test", "train", "none"]


@pytest.mark.parametrize(("model", "n"), [("v2", 13279), ("b", 29546)])
def test_frozen_val_tracks(model, n):
    assert len(splits.frozen_val_tracks(model)) == n


@needs_data
def test_track_table_reproduces_published_counts():
    t = metadata.track_table(DATA / "full" / "individual-metadata")
    official = splits.official_split(
        DATA
        / "splits_official"
        / "new-zealand-wildlife-thermal-imaging-splits.json"
    )
    t = splits.assign_splits(t, official)
    assert len(t) == 201998
    assert int(t["test"].sum()) == 112163
    assert int((t["official"] == "test").sum()) == 30118
    assert t.groupby("site")["test"].nunique().max() == 1
