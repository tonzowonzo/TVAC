"""LILA per-clip metadata and the table of labelled tracks."""

import json
import os
from collections.abc import Iterator
from typing import Any

import pandas as pd

from tvac.data import classes

MIN_POINTS = 9


def load_clip_metadata(
    metadata_dir: str | os.PathLike, clip_id: int
) -> dict[str, Any]:
    """Loads `<clip_id>_metadata.json`."""
    path = os.path.join(metadata_dir, f"{clip_id}_metadata.json")
    with open(path) as f:
        return json.load(f)


def iter_clip_metadata(
    metadata_dir: str | os.PathLike,
) -> Iterator[dict[str, Any]]:
    """Yields every clip's metadata, in file-name order."""
    names = sorted(os.listdir(metadata_dir))
    for name in (n for n in names if n.endswith("_metadata.json")):
        with open(os.path.join(metadata_dir, name)) as f:
            yield json.load(f)


def labelled_tracks(clip: dict[str, Any]) -> list[dict[str, Any]]:
    """Lists the tracks of one clip that have a single modelled class.

    Args:
        clip: One clip's metadata.

    Returns:
        One row per usable track: clip, track (index in the metadata),
        label, raw_label ("|"-joined raw tags), site and n_tracks_clip.
        Tracks with fewer than `MIN_POINTS` points, ambiguous tags or an
        unmodelled class are left out, as are clips without a frame size.
    """
    if not clip.get("width"):
        return []
    rows = []
    for i, t in enumerate(clip["tracks"]):
        if len(t.get("points", [])) < MIN_POINTS:
            continue
        raw = sorted({g["label"] for g in t["tags"]})
        label = classes.track_class(raw)
        if label is None:
            continue
        rows.append(
            dict(
                clip=clip["id"],
                track=i,
                label=label,
                raw_label="|".join(raw),
                site=clip["location"],
                n_tracks_clip=len(clip["tracks"]),
            )
        )
    return rows


def track_table(metadata_dir: str | os.PathLike) -> pd.DataFrame:
    """Builds the table of labelled tracks for the whole dataset.

    Args:
        metadata_dir: The LILA `individual-metadata` directory.

    Returns:
        One row per track from `labelled_tracks`, sorted by clip and track.
    """
    rows = [
        r
        for clip in iter_clip_metadata(metadata_dir)
        for r in labelled_tracks(clip)
    ]
    columns = ["clip", "track", "label", "raw_label", "site", "n_tracks_clip"]
    return (
        pd.DataFrame(rows, columns=columns)
        .sort_values(["clip", "track"])
        .reset_index(drop=True)
    )
