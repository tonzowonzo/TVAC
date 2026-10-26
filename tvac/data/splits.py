"""Train/test splits and validation splits.

Two test splits are used:

* **ours**: site-disjoint. Half of all camera sites are held out; the site
  lists are frozen in `split_files/our_split_sites.json`.
* **official**: LILA's `new-zealand-wildlife-thermal-imaging-splits.json`,
  assigned by clip. It is not site-disjoint.

The official test split is also cut into two camera-disjoint halves,
**official-dev** (for choosing checkpoints, recipes and post-processing) and
**official-heldout** (for reporting), frozen in
`split_files/official_test_dev_clips.csv.gz`. Clips were linked when they
share a named site or their background fingerprints (mean of the first and
last frame, 32 × 24, standardised) correlate ≥ 0.93; whole linked groups
were assigned by a seeded greedy that balances tracks per class, sensor and
location-less clips. No dev clip has a held-out clip correlating ≥ 0.93
(a random clip-level halving has 68%). Penguin (5 camera groups) and vehicle
cannot be balanced: 123/7 and 385/68 tracks. Three location-less cameras
whose bird errors were studied on the whole test set are forced into dev.

The validation splits used by the published models are frozen in
`split_files/val_<model>.csv.gz` because the code that made them iterated
over a Python set and so depended on the process's hash seed.
"""

import functools
import json
import os
import types
from collections.abc import Mapping
from importlib import resources
from importlib.resources.abc import Traversable
from typing import Literal

import numpy as np
import pandas as pd

ModelName = Literal["v2", "b"]


def _split_file(name: str) -> Traversable:
    return resources.files("tvac.data").joinpath("split_files", name)


@functools.cache
def our_split_sites() -> Mapping[int, str]:
    """Returns site → "train" or "test" for our site-disjoint split.

    Raises:
        ValueError: If a site is listed as both train and test.
    """
    sites = json.loads(_split_file("our_split_sites.json").read_text())
    both = set(sites["train"]) & set(sites["test"])
    if both:
        raise ValueError(f"sites in both train and test: {sorted(both)}")
    return types.MappingProxyType(
        {s: part for part in ("train", "test") for s in sites[part]}
    )


def official_split(path: str | os.PathLike) -> dict[int, str]:
    """Reads LILA's official split file.

    Args:
        path: Path to `new-zealand-wildlife-thermal-imaging-splits.json`.

    Returns:
        clip id → split name (e.g. "train", "test").
    """
    with open(path) as f:
        splits = json.load(f)
    return {c["id"]: part for part, clips in splits.items() for c in clips}


def assign_splits(
    tracks: pd.DataFrame, official: Mapping[int, str]
) -> pd.DataFrame:
    """Adds our and the official split to a track table.

    Args:
        tracks: Track table with `clip` and `site` columns.
        official: Output of `official_split`.

    Returns:
        A copy with `test` (bool, our split) and `official` ("train",
        "test" or "none").

    Raises:
        ValueError: If a site is not in our frozen split.
    """
    sites = our_split_sites()
    unknown = set(tracks["site"]) - set(sites)
    if unknown:
        raise ValueError(f"sites not in our split: {sorted(unknown)[:10]}")
    out = tracks.copy()
    out["test"] = out["site"].map(sites).eq("test")
    out["official"] = (
        out["clip"].map(official).where(lambda s: s.isin(["train", "test"]))
    ).fillna("none")
    return out


def frozen_val_tracks(model: ModelName) -> set[tuple[int, int]]:
    """Returns the (clip, track) pairs in a published model's validation set.

    Both sets were made by the old, hash-seed-dependent version of
    `balanced_val_split`, so some clips have tracks on both sides.

    Args:
        model: "v2" or "b". v2 trained on tracks in the train part of both
            splits plus the official-train wallaby tracks, which all sit at
            the 3 wallaby sites excluded from our split's evaluation. b
            trained on the whole official train split.

    Returns:
        The validation tracks.
    """
    with _split_file(f"val_{model}.csv.gz").open("rb") as f:
        df = pd.read_csv(f, compression="gzip")
    return set(zip(df["clip"].tolist(), df["track"].tolist(), strict=True))


def balanced_val_split(
    tracks: pd.DataFrame,
    rare_sites: int = 15,
    rare_frac: float = 0.15,
    cap: float = 0.20,
    stop: float = 0.12,
    seed: int = 0,
) -> np.ndarray:
    """Splits training tracks into train and validation by whole clips.

    Classes seen at fewer than `rare_sites` sites would vanish from training
    if whole sites went to validation. Sites holding a rare class are
    therefore never sent to validation whole; instead a random `rare_frac`
    of each rare class's clips is. The remaining sites are added in random
    order while no class exceeds `cap` of its tracks in validation, until
    every class has at least `stop`. Every track of a validation clip goes to
    validation.

    Args:
        tracks: Track table with `clip`, `site` and `label` columns.
        rare_sites: Site count below which a class is split by clip.
        rare_frac: Fraction of a rare class's clips sent to validation. A
            class with a single clip keeps it in training.
        cap: Maximum validation fraction of any class from site selection.
        stop: Stop adding sites once every common class reaches this.
        seed: Random seed.

    Returns:
        Array of "train" / "val", aligned with `tracks`.
    """
    rng = np.random.default_rng(seed)
    n_sites = tracks.groupby("label")["site"].nunique()
    rare = sorted(n_sites[n_sites < rare_sites].index)
    is_rare = tracks["label"].isin(rare)

    total = tracks.loc[~is_rare, "label"].value_counts()
    in_val = pd.Series(0, index=total.index)
    per_site = (
        tracks[~is_rare]
        .groupby("site")["label"]
        .value_counts()
        .unstack(fill_value=0)
    )
    sites = np.setdiff1d(
        np.sort(tracks["site"].unique()), tracks.loc[is_rare, "site"]
    )
    rng.shuffle(sites)
    val_sites = []
    for site in sites:
        counts = per_site.loc[site]
        counts = counts[counts > 0]
        if all(in_val[c] + counts[c] <= cap * total[c] for c in counts.index):
            val_sites.append(site)
            in_val[counts.index] += counts
        if (in_val / total).min() >= stop:
            break

    val_clips = set(tracks.loc[tracks["site"].isin(val_sites), "clip"])
    for label in rare:
        clips = np.sort(tracks.loc[tracks["label"] == label, "clip"].unique())
        if len(clips) < 2:
            continue
        n_val = min(len(clips) - 1, max(1, round(rare_frac * len(clips))))
        val_clips.update(rng.choice(clips, n_val, replace=False).tolist())
    return np.where(tracks["clip"].isin(val_clips), "val", "train").astype(
        object
    )


@functools.cache
def evaluation_excluded_sites() -> frozenset[int]:
    """Sites left out of our split's evaluation.

    These are the 3 sites where wallaby occurs, all in our test half. v2
    trains on their official-train wallaby tracks, so every track at these
    sites (34,265, all classes) is excluded from our split's evaluation.
    """
    sites = json.loads(_split_file("our_split_excluded_sites.json").read_text())
    return frozenset(sites["wallaby_sites"])


Pool = Literal["official-train", "both-train"]


def training_pool(tracks: pd.DataFrame, pool: Pool) -> np.ndarray:
    """Rows a model may train or validate on.

    Args:
        tracks: Track table with `test`, `official`, `label` and `site`.
        pool: "official-train" (model B: Cacophony's whole training split)
            or "both-train" (model v2: the training part of both splits,
            plus official-train wallaby tracks, all at the wallaby sites).

    Returns:
        Row indices.

    Raises:
        ValueError: For an unknown pool.
    """
    official_train = tracks["official"] == "train"
    if pool == "official-train":
        keep = official_train
    elif pool == "both-train":
        keep = (~tracks["test"] & official_train) | (
            (tracks["label"] == "wallaby") & official_train
        )
    else:
        raise ValueError(f"unknown pool {pool}")
    return np.where(keep.to_numpy())[0]


TestSplit = Literal[
    "official", "official-dev", "official-heldout", "ours", "both"
]


@functools.cache
def official_test_dev_clips() -> frozenset[int]:
    """Clips of the official test split's dev half."""
    with _split_file("official_test_dev_clips.csv.gz").open("rb") as f:
        df = pd.read_csv(f, compression="gzip")
    return frozenset(df["clip"].tolist())


def test_rows(tracks: pd.DataFrame, split: TestSplit) -> np.ndarray:
    """Test rows of the official split or a half of it, ours, or both.

    Ours leaves out the excluded wallaby sites.
    """
    official = (tracks["official"] == "test").to_numpy()
    dev = tracks["clip"].isin(official_test_dev_clips()).to_numpy()
    ours = (
        tracks["test"] & ~tracks["site"].isin(evaluation_excluded_sites())
    ).to_numpy()
    mask = {
        "official": official,
        "official-dev": official & dev,
        "official-heldout": official & ~dev,
        "ours": ours,
        "both": official | ours,
    }[split]
    return np.where(mask)[0]


def in_both_train(official: str, our_split: str) -> bool:
    """A clip in the training part of both splits (safe to fit probes on)."""
    return official == "train" and our_split == "train"


ValSplit = Literal[
    "frozen-v2",
    "frozen-b",
    "frozen-v2-clips",
    "frozen-b-clips",
    "balanced",
    "none",
]


def val_mask(
    tracks: pd.DataFrame, rows: np.ndarray, val: ValSplit
) -> np.ndarray:
    """Which pool rows are validation.

    Args:
        tracks: Track table.
        rows: Pool rows, from `training_pool`.
        val: A published frozen set of tracks, the clips holding one
            ("-clips", for tables of repaired pieces rather than tracks), a
            new `balanced_val_split`, or "none" to train on the whole pool
            with settings frozen from an earlier validated run.

    Returns:
        Bool array aligned with `rows`.

    Raises:
        ValueError: If a piece table (one with a `rule` column) is given a
            track-keyed frozen set, whose keys would match an arbitrary
            subset of each validation clip's pieces.
    """
    if val == "none":
        return np.zeros(len(rows), bool)
    pool = tracks.iloc[rows]
    if val == "balanced":
        return balanced_val_split(pool) == "val"
    if "rule" in pool.columns and not val.endswith("-clips"):
        raise ValueError(
            "a piece table needs a '-clips' or 'balanced' validation set"
        )
    model = val.removeprefix("frozen-").removesuffix("-clips")
    keys = frozen_val_tracks(model)
    if val.endswith("-clips"):
        clips = {c for c, _ in keys}
        return pool["clip"].isin(clips).to_numpy()
    pairs = zip(pool["clip"], pool["track"], strict=True)
    return np.array([p in keys for p in pairs], bool)


def check_scorable(
    tracks: pd.DataFrame,
    pool: np.ndarray,
    matched: np.ndarray,
    predicted: np.ndarray,
    split: TestSplit,
) -> None:
    """Checks a model can be scored fairly on a test split.

    Args:
        tracks: Track table.
        pool: Rows the model trained or validated on.
        matched: Bool per row: the track has an input crop.
        predicted: Rows with test predictions.
        split: A test split.

    Raises:
        ValueError: If the model trained on tracks of that split (only
            possible for ours: model B trains on our test sites), or if a
            matched test track has no prediction.
    """
    wanted = test_rows(tracks, split)
    if np.isin(pool, wanted).any():
        raise ValueError(f"the model trained on tracks of the {split} test set")
    missing = np.setdiff1d(wanted[matched[wanted]], predicted)
    if len(missing):
        raise ValueError(
            f"{len(missing)} matched {split} test tracks have no prediction"
        )
