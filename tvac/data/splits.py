"""Train/test splits and validation splits.

Two test splits are used:

* **ours**: site-disjoint. Half of all camera sites are held out; the site
  lists are frozen in `splits/our_split_sites.json`.
* **official**: LILA's `new-zealand-wildlife-thermal-imaging-splits.json`,
  assigned by clip. It is not site-disjoint.

The validation splits used by the published models are frozen in
`splits/val_<model>.csv.gz` because the code that made them iterated over a
Python set and so depended on the process's hash seed.
"""

import functools
import json
import os
from importlib import resources
from typing import Literal

import numpy as np
import pandas as pd

ModelName = Literal["v2", "b"]


def _split_file(name: str) -> resources.abc.Traversable:
    return resources.files("tvac.data").joinpath("splits", name)


@functools.cache
def our_split_sites() -> dict[int, str]:
    """Returns site → "train" or "test" for our site-disjoint split."""
    sites = json.loads(_split_file("our_split_sites.json").read_text())
    return {s: part for part in ("train", "test") for s in sites[part]}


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
    tracks: pd.DataFrame, official: dict[int, str]
) -> pd.DataFrame:
    """Adds our and the official split to a track table.

    Args:
        tracks: Track table with `clip` and `site` columns.
        official: Output of `official_split`.

    Returns:
        A copy with `test` (bool, our split; sites not in the frozen lists
        count as train) and `official` ("train", "test" or "none").
    """
    sites = our_split_sites()
    out = tracks.copy()
    out["test"] = out["site"].map(sites).eq("test")
    out["official"] = (
        out["clip"].map(official).where(lambda s: s.isin(["train", "test"]))
    ).fillna("none")
    return out


def frozen_val_tracks(model: ModelName) -> set[tuple[int, int]]:
    """Returns the (clip, track) pairs in a published model's validation set.

    Args:
        model: "v2" (trained on both splits' train sets) or "b" (trained on
            the official train split).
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
    """Splits training tracks into train and validation.

    Classes seen at fewer than `rare_sites` sites would vanish from training
    if whole sites went to validation, so for those a random `rare_frac` of
    their clips goes to validation instead. For every other class, whole
    sites are added in random order while no class exceeds `cap` of its
    tracks in validation, until every class has at least `stop`.

    Args:
        tracks: Track table with `clip`, `site` and `label` columns.
        rare_sites: Site count below which a class is split by clip.
        rare_frac: Fraction of a rare class's clips sent to validation.
        cap: Maximum validation fraction of any common class.
        stop: Stop adding sites once every common class reaches this.
        seed: Random seed.

    Returns:
        Array of "train" / "val", aligned with `tracks`.
    """
    rng = np.random.default_rng(seed)
    n_sites = tracks.groupby("label")["site"].nunique()
    rare = sorted(n_sites[n_sites < rare_sites].index)
    split = np.full(len(tracks), "train", dtype=object)
    for label in rare:
        clips = np.sort(tracks.loc[tracks["label"] == label, "clip"].unique())
        n_val = max(1, round(rare_frac * len(clips)))
        val_clips = rng.choice(clips, n_val, replace=False)
        is_val = (tracks["label"] == label) & tracks["clip"].isin(val_clips)
        split[is_val.to_numpy()] = "val"

    common = tracks[~tracks["label"].isin(rare)]
    total = common["label"].value_counts()
    in_val = pd.Series(0, index=total.index)
    per_site = (
        common.groupby("site")["label"].value_counts().unstack(fill_value=0)
    )
    sites = np.sort(common["site"].unique())
    rng.shuffle(sites)
    chosen = []
    for site in sites:
        counts = per_site.loc[site]
        counts = counts[counts > 0]
        if all(in_val[c] + counts[c] <= cap * total[c] for c in counts.index):
            chosen.append(site)
            in_val[counts.index] += counts
        if (in_val / total).min() >= stop:
            break
    is_val = ~tracks["label"].isin(rare) & tracks["site"].isin(chosen)
    split[is_val.to_numpy()] = "val"
    return split
