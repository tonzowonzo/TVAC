"""LILA per-clip metadata and the table of labelled tracks."""

import gzip
import json
import multiprocessing
import os
from collections.abc import Iterator
from typing import Any

import numpy as np
import pandas as pd

from tvac.data import classes
from tvac.data import hdf5

MIN_POINTS = 9
LABEL_SOURCES = {"metadata": "label", "hdf5": "label_hdf5"}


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


def _clip_tag_labels(
    job: tuple[str, str, int, list[int]],
) -> tuple[int, list[str | None], str | None]:
    metadata_dir, hdf_dir, clip_id, track_ids = job
    try:
        meta = load_clip_metadata(metadata_dir, clip_id)
        points = [meta["tracks"][k]["points"][0] for k in track_ids]
        clip = hdf5.read_clip(
            os.path.join(hdf_dir, f"{clip_id}.hdf5"), frames=False
        )
        return clip_id, hdf5.tag_labels(clip, points), None
    except Exception as e:  # noqa: BLE001 - recorded, the run continues
        error = f"{type(e).__name__}: {e}"[:200]
        return clip_id, [None] * len(track_ids), error


def hdf5_labels(
    tracks: pd.DataFrame,
    metadata_dir: str | os.PathLike,
    hdf_dir: str | os.PathLike,
    workers: int = 1,
) -> tuple[pd.Series, dict[int, str]]:
    """Cacophony's own label for every track, from its HDF5 human tags.

    Args:
        tracks: Track table with `clip` and `track` (index in the metadata).
        metadata_dir: The LILA `individual-metadata` directory.
        hdf_dir: Directory of `<clip_id>.hdf5` files.
        workers: Processes to read clips with.

    Returns:
        A Series aligned with `tracks` (class or None, see
        `hdf5.tag_labels`), and clip id → error for clips that could not be
        read; their tracks are None.
    """
    positions = tracks.groupby("clip").indices
    clip_tracks = tracks["track"].to_numpy()
    jobs = [
        (str(metadata_dir), str(hdf_dir), int(c), clip_tracks[i].tolist())
        for c, i in positions.items()
    ]
    labels = np.full(len(tracks), None, dtype=object)
    errors = {}
    if workers > 1:
        with multiprocessing.Pool(workers) as p:
            results = list(p.imap_unordered(_clip_tag_labels, jobs, 32))
    else:
        results = [_clip_tag_labels(job) for job in jobs]
    for clip_id, clip_labels, error in results:
        labels[positions[clip_id]] = clip_labels
        if error:
            errors[clip_id] = error
    return pd.Series(labels, index=tracks.index, dtype=object), errors


TAG_FILE_NOTICE = (
    "# Cacophony's own human tags for each LILA track, read from the raw "
    "HDF5 files and changed: mapped to TVAC's classes by "
    "tvac.data.classes.track_class.\n"
    "# Source: The Cacophony Project, New Zealand Wildlife Thermal Imaging "
    "(LILA BC), under the Community Data License Agreement - Permissive 1.0, "
    "https://cdla.dev/permissive-1-0/\n"
)


def write_tag_file(tracks: pd.DataFrame, path: str | os.PathLike) -> None:
    """Writes `clip`, `track` and `label_hdf5` as a gzipped CSV.

    The file starts with `TAG_FILE_NOTICE`, the licence's notice of change
    and attribution.
    """
    body = tracks[["clip", "track", "label_hdf5"]].to_csv(index=False)
    with gzip.open(path, "wt", encoding="utf-8", newline="") as f:
        f.write(TAG_FILE_NOTICE + body)


def read_tag_file(path: str | os.PathLike, tracks: pd.DataFrame) -> pd.Series:
    """`label_hdf5` for each track from a file written by `write_tag_file`.

    Args:
        path: The tag file.
        tracks: Track table with `clip` and `track`.

    Returns:
        A Series aligned with `tracks`; None for tracks the file does not
        list or lists without a label.

    Raises:
        ValueError: If the file lists a track twice.
    """
    tags = pd.read_csv(path, comment="#", dtype={"label_hdf5": object})
    if tags.duplicated(["clip", "track"]).any():
        raise ValueError(f"{path} lists a track more than once")
    lookup = tags.set_index(["clip", "track"])["label_hdf5"]
    keys = pd.MultiIndex.from_frame(tracks[["clip", "track"]])
    labels = lookup.reindex(keys).to_numpy(dtype=object, copy=True)
    labels[pd.isna(labels)] = None
    return pd.Series(labels, index=tracks.index, dtype=object)


def label_indices(tracks: pd.DataFrame, source: str = "metadata") -> np.ndarray:
    """Each track's class index from one label column.

    Args:
        tracks: Track table.
        source: "metadata" (LILA's labels, `label`) or "hdf5" (Cacophony's
            own tags, `label_hdf5`, from `build_tracks.py --hdf5-labels` or
            `--tag-file`).

    Returns:
        int array, -1 where the track has no label in that column.

    Raises:
        KeyError: If the table has no such column.
        ValueError: If a label is not one of `classes.CLASSES`.
    """
    column = LABEL_SOURCES[source]
    if column not in tracks:
        hint = " --hdf5-labels or --tag-file" if source == "hdf5" else ""
        raise KeyError(
            f"no {column} column; build the table with build_tracks.py{hint}"
        )
    labels = tracks[column]
    known = labels.notna().to_numpy()
    unknown = set(labels[known]) - set(classes.CLASSES)
    if unknown:
        raise ValueError(f"labels outside the class list: {sorted(unknown)}")
    out = np.full(len(tracks), -1)
    out[known] = labels[known].map(classes.CLASSES.index).to_numpy()
    return out
