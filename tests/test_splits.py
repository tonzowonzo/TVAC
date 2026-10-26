import os
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from tvac.data import metadata
from tvac.data import splits

RARE = ("kiwi", "deer")


def _tracks():
    rng = np.random.default_rng(1)
    rows = []
    for site in range(60):
        for clip in range(5):
            for label in rng.choice(["bird", "possum", "rodent"], 3):
                rows.append((site * 100 + clip, site, label))
    for site, label in [(900, "kiwi"), (901, "kiwi"), (902, "deer")]:
        for clip in range(20):
            rows.append((site * 100 + clip, site, label))
            if clip % 4 == 0:
                rows.append((site * 100 + clip, site, "possum"))
    rows.append((90300, 903, "penguin"))
    df = pd.DataFrame(rows, columns=["clip", "site", "label"])
    df["track"] = df.groupby("clip").cumcount()
    return df


@pytest.fixture
def split_tracks():
    t = _tracks()
    t["split"] = splits.balanced_val_split(t)
    return t


def test_no_clip_has_tracks_in_both_train_and_val(split_tracks):
    assert split_tracks.groupby("clip")["split"].nunique().max() == 1


@pytest.mark.parametrize(("label", "n_clips"), [("kiwi", 40), ("deer", 20)])
def test_rare_classes_send_a_fraction_of_clips_to_val(
    split_tracks, label, n_clips
):
    is_val = (split_tracks["label"] == label) & (split_tracks["split"] == "val")
    assert split_tracks.loc[is_val, "clip"].nunique() == round(0.15 * n_clips)


def test_single_clip_class_stays_in_training(split_tracks):
    penguin = split_tracks[split_tracks["label"] == "penguin"]
    assert penguin["split"].eq("train").all()


def test_common_classes_split_by_whole_site(split_tracks):
    common_sites = split_tracks[split_tracks["site"] < 900]
    assert common_sites.groupby("site")["split"].nunique().max() == 1
    frac = common_sites["split"].eq("val").groupby(common_sites["label"]).mean()
    assert ((frac >= 0.12) & (frac <= 0.20)).all()


def test_balanced_val_split_ignores_hash_seed(tmp_path):
    _tracks().to_parquet(tmp_path / "t.parquet")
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


def test_our_split_is_half_of_sites():
    sites = splits.our_split_sites()
    assert len(sites) == 471
    assert sum(v == "test" for v in sites.values()) == 236


def test_assign_splits():
    sites = splits.our_split_sites()
    test_site = next(s for s, p in sites.items() if p == "test")
    train_site = next(s for s, p in sites.items() if p == "train")
    t = pd.DataFrame(
        {"clip": [1, 2, 3], "site": [test_site, train_site, train_site]}
    )
    out = splits.assign_splits(t, {1: "test", 2: "train"})
    assert out["test"].tolist() == [True, False, False]
    assert out["official"].tolist() == ["test", "train", "none"]


def test_assign_splits_rejects_unknown_sites():
    t = pd.DataFrame({"clip": [1], "site": [-1]})
    with pytest.raises(ValueError, match="not in our split"):
        splits.assign_splits(t, {})


@pytest.mark.parametrize(("model", "n"), [("v2", 13279), ("b", 29546)])
def test_frozen_val_tracks(model, n):
    assert len(splits.frozen_val_tracks(model)) == n


@pytest.fixture(scope="module")
def track_table(data_dir):
    t = metadata.track_table(data_dir / "full" / "individual-metadata")
    official = splits.official_split(
        data_dir
        / "splits_official"
        / "new-zealand-wildlife-thermal-imaging-splits.json"
    )
    return splits.assign_splits(t, official)


def test_track_table_reproduces_published_counts(track_table):
    assert len(track_table) == 201998
    assert int(track_table["test"].sum()) == 112163
    assert int((track_table["official"] == "test").sum()) == 30118


def test_frozen_val_sets_avoid_their_test_sets(track_table):
    keys = list(zip(track_table["clip"], track_table["track"], strict=True))
    in_v2 = pd.Series(keys).isin(splits.frozen_val_tracks("v2")).to_numpy()
    in_b = pd.Series(keys).isin(splits.frozen_val_tracks("b")).to_numpy()
    v2_on_test = track_table[in_v2 & track_table["test"].to_numpy()]
    assert set(v2_on_test["label"]) == {"wallaby"}
    assert v2_on_test["site"].nunique() == 3
    assert not (in_b & (track_table["official"] == "test").to_numpy()).any()


def _pool_table():
    sites = splits.our_split_sites()
    train_site = next(s for s, p in sites.items() if p == "train")
    test_site = next(
        s
        for s, p in sites.items()
        if p == "test" and s not in splits.evaluation_excluded_sites()
    )
    (wallaby_site,) = sorted(splits.evaluation_excluded_sites())[:1]
    return pd.DataFrame(
        {
            "clip": [1, 2, 3, 4, 5],
            "track": [0, 0, 0, 0, 0],
            "site": [
                train_site,
                test_site,
                wallaby_site,
                train_site,
                test_site,
            ],
            "label": ["possum", "possum", "wallaby", "possum", "cat"],
            "test": [False, True, True, False, True],
            "official": ["train", "train", "train", "test", "test"],
        }
    )


def test_training_pools():
    t = _pool_table()
    assert splits.training_pool(t, "official-train").tolist() == [0, 1, 2]
    assert splits.training_pool(t, "both-train").tolist() == [0, 2]
    with pytest.raises(ValueError, match="unknown pool"):
        splits.training_pool(t, "everything")


def test_test_rows_drop_the_wallaby_sites_from_ours():
    t = _pool_table()
    assert splits.test_rows(t, "official").tolist() == [3, 4]
    assert splits.test_rows(t, "ours").tolist() == [1, 4]
    assert splits.test_rows(t, "both").tolist() == [1, 3, 4]


def test_official_halves_split_the_official_test_by_clip():
    dev = sorted(splits.official_test_dev_clips())[:2]
    t = pd.DataFrame(
        {
            "clip": [dev[0], dev[0], dev[1], -1, -2, dev[1]],
            "site": 0,
            "test": False,
            "official": ["test", "test", "test", "test", "test", "train"],
        }
    )
    assert splits.test_rows(t, "official-dev").tolist() == [0, 1, 2]
    assert splits.test_rows(t, "official-heldout").tolist() == [3, 4]
    assert splits.test_rows(t, "official").tolist() == [0, 1, 2, 3, 4]


def test_official_halves_are_camera_disjoint_and_balanced(track_table):
    t = track_table
    dev = splits.test_rows(t, "official-dev")
    held = splits.test_rows(t, "official-heldout")
    assert not np.intersect1d(dev, held).size
    assert (
        np.union1d(dev, held).tolist()
        == splits.test_rows(t, "official").tolist()
    )
    named_dev = set(t["site"].iloc[dev]) - {0}
    named_held = set(t["site"].iloc[held]) - {0}
    assert not named_dev & named_held
    assert 0.45 < len(dev) / (len(dev) + len(held)) < 0.55


def test_published_pools_and_validation_sets(track_table):
    expected = {
        "both-train": (88439, "frozen-v2", 13279),
        "official-train": (171771, "frozen-b", 29546),
    }
    for pool, (n_pool, val, n_val) in expected.items():
        rows = splits.training_pool(track_table, pool)
        assert len(rows) == n_pool
        assert int(splits.val_mask(track_table, rows, val).sum()) == n_val
    ours = splits.test_rows(track_table, "ours")
    both_train = splits.training_pool(track_table, "both-train")
    assert not np.isin(both_train, ours).any()
    assert len(ours) == 77898


@pytest.mark.parametrize(
    ("pool", "predicted", "split", "message"),
    [
        ([0, 2], [1, 3, 4], "ours", None),
        (
            [0, 2],
            [3, 4],
            "ours",
            "1 matched ours test tracks have no prediction",
        ),
        (
            [0, 1, 2],
            [1, 3, 4],
            "ours",
            "trained on tracks of the ours test set",
        ),
        ([0, 1, 2], [3], "ours", "trained on tracks of the ours test set"),
        ([0, 1, 2], [3, 4], "official", None),
    ],
)
def test_check_scorable(pool, predicted, split, message):
    t = _pool_table()
    matched = np.ones(len(t), bool)
    args = (t, np.array(pool), matched, np.array(predicted), split)
    if message is None:
        splits.check_scorable(*args)
    else:
        with pytest.raises(ValueError, match=message):
            splits.check_scorable(*args)


def test_unmatched_tracks_need_no_prediction():
    t = _pool_table()
    matched = np.array([True, False, True, True, True])
    splits.check_scorable(t, np.array([0, 2]), matched, np.array([4]), "ours")


@pytest.mark.parametrize(
    ("official", "ours", "expected"),
    [
        ("train", "train", True),
        ("train", "test", False),
        ("test", "train", False),
        ("none", "train", False),
    ],
)
def test_in_both_train(official, ours, expected):
    assert splits.in_both_train(official, ours) is expected


def test_val_mask_by_clip_for_piece_tables():
    keys = splits.frozen_val_tracks("b")
    val_clip, val_track = sorted(keys)[0]
    other_clip = max(c for c, _ in keys) + 1
    pieces = pd.DataFrame(
        {"clip": [val_clip, val_clip, other_clip], "track": [0, 7, 0]}
    )
    rows = np.arange(3)
    assert splits.val_mask(pieces, rows, "frozen-b-clips").tolist() == [
        True,
        True,
        False,
    ]


def test_val_mask_none_holds_nothing_out():
    tracks = pd.DataFrame({"clip": [1, 2, 3], "track": [0, 0, 1]})
    mask = splits.val_mask(tracks, np.arange(3), "none")
    assert mask.shape == (3,) and not mask.any()
    pieces = tracks.assign(rule=["animal", "fp", "animal"])
    mask = splits.val_mask(pieces, np.arange(3), "none")
    assert mask.shape == (3,) and not mask.any()


def test_val_mask_rejects_track_keys_for_piece_tables():
    pieces = pd.DataFrame({"clip": [1], "track": [0], "rule": ["animal"]})
    with pytest.raises(ValueError, match="-clips"):
        splits.val_mask(pieces, np.arange(1), "frozen-b")
