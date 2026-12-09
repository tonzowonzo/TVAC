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


def _clip_tags(
    job: tuple[str, str, int, list[int]],
) -> tuple[int, list[tuple[str, ...] | None], str | None]:
    metadata_dir, hdf_dir, clip_id, track_ids = job
    try:
        meta = load_clip_metadata(metadata_dir, clip_id)
        points = [meta["tracks"][k]["points"][0] for k in track_ids]
        clip = hdf5.read_clip(
            os.path.join(hdf_dir, f"{clip_id}.hdf5"), frames=False
        )
        return clip_id, hdf5.track_tags(clip, points), None
    except Exception as e:  # noqa: BLE001 - recorded, the run continues
        error = f"{type(e).__name__}: {e}"[:200]
        return clip_id, [None] * len(track_ids), error


def hdf5_tags(
    tracks: pd.DataFrame,
    metadata_dir: str | os.PathLike,
    hdf_dir: str | os.PathLike,
    workers: int = 1,
) -> tuple[pd.Series, dict[int, str]]:
    """The raw HDF5 human tags of every track.

    Args:
        tracks: Track table with `clip` and `track` (index in the metadata).
        metadata_dir: The LILA `individual-metadata` directory.
        hdf_dir: Directory of `<clip_id>.hdf5` files.
        workers: Processes to read clips with.

    Returns:
        A Series aligned with `tracks` (tuple of tags, or None where no HDF5
        track matches, see `hdf5.track_tags`), and clip id → error for clips
        that could not be read; their tracks are None.
    """
    positions = tracks.groupby("clip").indices
    clip_tracks = tracks["track"].to_numpy()
    jobs = [
        (str(metadata_dir), str(hdf_dir), int(c), clip_tracks[i].tolist())
        for c, i in positions.items()
    ]
    tags = np.full(len(tracks), None, dtype=object)
    errors = {}
    if workers > 1:
        with multiprocessing.Pool(workers) as p:
            results = list(p.imap_unordered(_clip_tags, jobs, 32))
    else:
        results = [_clip_tags(job) for job in jobs]
    for clip_id, clip_tags, error in results:
        for i, t in zip(positions[clip_id], clip_tags, strict=True):
            tags[i] = t
        if error:
            errors[clip_id] = error
    return pd.Series(tags, index=tracks.index, dtype=object), errors


def labels_from_tags(tags: pd.Series) -> pd.Series:
    """Each track's class (`classes.track_class`) from its raw tags."""
    labels = [None if t is None else classes.track_class(t) for t in tags]
    return pd.Series(labels, index=tags.index, dtype=object)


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
    tags, errors = hdf5_tags(tracks, metadata_dir, hdf_dir, workers)
    return labels_from_tags(tags), errors


TAG_SEPARATOR = "|"
TAG_FILE_NOTICE = (
    "# Cacophony's own human tags for each LILA track, read from the raw "
    "HDF5 files and changed: matched to the metadata's tracks and joined "
    "with '|'.\n"
    "# Source: The Cacophony Project, New Zealand Wildlife Thermal Imaging "
    "(LILA BC). Published under the Community Data License Agreement - "
    "Permissive 1.0, https://cdla.dev/permissive-1-0/\n"
)


def write_tag_file(tracks: pd.DataFrame, path: str | os.PathLike) -> None:
    """Writes `clip`, `track` and the raw tags as a gzipped CSV.

    The file starts with `TAG_FILE_NOTICE`, the licence's notice of change
    and attribution. Tracks without a matching HDF5 track and tracks without
    tags are both written with empty tags. The bytes depend only on the
    rows.

    Args:
        tracks: Table with `clip`, `track` and `hdf5_tags` (tuples or None,
            from `hdf5_tags`).
        path: Output file, gzipped whatever its name.

    Raises:
        ValueError: If a track is listed twice or a tag contains `#` or
            `TAG_SEPARATOR`.
    """
    if tracks.duplicated(["clip", "track"]).any():
        raise ValueError("a track is listed more than once")
    joined = []
    for tags in tracks["hdf5_tags"]:
        tags = () if tags is None else tuple(tags)
        if any(TAG_SEPARATOR in t or "#" in t for t in tags):
            raise ValueError(f"cannot write tags {tags}")
        joined.append(TAG_SEPARATOR.join(tags))
    body = pd.DataFrame(
        {"clip": tracks["clip"], "track": tracks["track"], "human_tags": joined}
    ).to_csv(index=False)
    with (
        open(path, "wb") as raw,
        gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as f,
    ):
        f.write((TAG_FILE_NOTICE + body).encode("utf-8"))


def read_tag_file(path: str | os.PathLike, tracks: pd.DataFrame) -> pd.Series:
    """`label_hdf5` for each track from a file written by `write_tag_file`.

    Args:
        path: The tag file.
        tracks: Track table with `clip` and `track`.

    Returns:
        A Series aligned with `tracks`: each track's tags mapped by
        `classes.track_class`, None where they do not give a single class.

    Raises:
        ValueError: If the file lists a track twice or misses one of
            `tracks`.
    """
    rows = pd.read_csv(
        path,
        comment="#",
        compression="gzip",
        dtype={"human_tags": str},
        keep_default_na=False,
    )
    if rows.duplicated(["clip", "track"]).any():
        raise ValueError(f"{path} lists a track more than once")
    lookup = rows.set_index(["clip", "track"])["human_tags"]
    keys = pd.MultiIndex.from_frame(tracks[["clip", "track"]])
    missing = ~keys.isin(lookup.index)
    if missing.any():
        raise ValueError(f"{int(missing.sum())} tracks are not in {path}")
    tags = [
        tuple(s.split(TAG_SEPARATOR)) if s else () for s in lookup.reindex(keys)
    ]
    return labels_from_tags(pd.Series(tags, index=tracks.index, dtype=object))


def label_indices(
    tracks: pd.DataFrame,
    source: str = "metadata",
    class_set: tuple[str, ...] = classes.CLASSES,
) -> np.ndarray:
    """Each track's class index from one label column.

    Args:
        tracks: Track table.
        source: "metadata" (LILA's labels, `label`) or "hdf5" (Cacophony's
            own tags, `label_hdf5`, from `build_tracks.py --hdf5-labels` or
            `--tag-file`).
        class_set: Target class vocabulary (default: 17-class `CLASSES`).

    Returns:
        int array, -1 where the track has no label in that column.

    Raises:
        KeyError: If the table has no such column.
        ValueError: If a label is not one of `class_set`.
    """
    column = LABEL_SOURCES[source]
    if column not in tracks:
        hint = " --hdf5-labels or --tag-file" if source == "hdf5" else ""
        raise KeyError(
            f"no {column} column; build the table with build_tracks.py{hint}"
        )
    labels = tracks[column]
    known = labels.notna().to_numpy()
    unknown = set(labels[known]) - set(class_set)
    if unknown:
        raise ValueError(f"labels outside the class list: {sorted(unknown)}")
    out = np.full(len(tracks), -1)
    out[known] = labels[known].map(class_set.index).to_numpy()
    return out
