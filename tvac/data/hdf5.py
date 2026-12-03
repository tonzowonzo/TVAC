"""Reading Cacophony's raw HDF5 clips and their track boxes.

Each clip file holds `frames/thermals` (uint16, frames × 120 × 160) and, per
track, `tracks/<id>/regions` with one row per frame:
`[x1, y1, x2, y2, frame, mass, _]`.
"""

import dataclasses
import os
from collections.abc import Sequence

import h5py
import numpy as np

from tvac.data import classes

CENTRE_TOLERANCE_PX = 1.01


@dataclasses.dataclass(frozen=True, eq=False)
class HdfTrack:
    """One Cacophony track as stored in the HDF5 file.

    Attributes:
        id: Cacophony track id.
        regions: int64 array (n_frames, 7) of boxes, one row per frame.
        human_tags: Raw human tags, possibly empty.
        ai_tag: Cacophony's own classifier tag, if any.
        human_confidence: Confidence of the human tag, NaN if absent.
    """

    id: int
    regions: np.ndarray
    human_tags: tuple[str, ...]
    ai_tag: str | None
    human_confidence: float = float("nan")


@dataclasses.dataclass(frozen=True, eq=False)
class Clip:
    """One raw thermal clip.

    Attributes:
        id: LILA clip id.
        thermals: uint16 array (n_frames, height, width).
        ffc_frames: Frames recorded during flat-field correction.
        start_time: ISO 8601 start time with the camera's UTC offset.
        model: Camera model, e.g. "lepton3" or "lepton3.5".
        tracks: The clip's tracks in HDF5 key order, i.e. sorted by id as
            a string ("10" before "2").
    """

    id: int
    thermals: np.ndarray
    ffc_frames: np.ndarray
    start_time: str
    model: str
    tracks: tuple[HdfTrack, ...]


def _as_str(value: object) -> str:
    if isinstance(value, (bytes, np.bytes_)):
        return bytes(value).decode("utf-8", errors="replace")
    return str(value)


def _human_tags(attrs: h5py.AttributeManager) -> tuple[str, ...]:
    tags = tuple(_as_str(t) for t in np.atleast_1d(attrs.get("human_tags", [])))
    if not tags and attrs.get("human_tag") is not None:
        tags = (_as_str(attrs["human_tag"]),)
    return tags


def read_clip(path: str | os.PathLike, frames: bool = True) -> Clip:
    """Reads a clip file.

    Args:
        path: Path to `<clip_id>.hdf5`.
        frames: If False, skips loading the thermal frames and returns an
            empty array for them.

    Returns:
        The clip.
    """
    with h5py.File(path, "r") as f:
        thermals = (
            f["frames/thermals"][:]
            if frames
            else np.empty((0, 0, 0), np.uint16)
        )
        tracks = (
            tuple(
                HdfTrack(
                    id=int(g.attrs.get("id", -1)),
                    regions=g["regions"][:].astype(np.int64),
                    human_tags=_human_tags(g.attrs),
                    human_confidence=float(
                        g.attrs.get("human_tag_confidence", np.nan)
                    ),
                    ai_tag=(
                        str(g.attrs["ai_tag"]) if "ai_tag" in g.attrs else None
                    ),
                )
                for g in (f["tracks"][k] for k in f["tracks"])
            )
            if "tracks" in f
            else ()
        )
        return Clip(
            id=int(f.attrs["clip_id"]),
            thermals=thermals,
            ffc_frames=np.asarray(f.attrs.get("ffc_frames", []), np.int64),
            start_time=str(f.attrs["start_time"]),
            model=str(f.attrs.get("model", "")),
            tracks=tracks,
        )


def match_track(
    tracks: tuple[HdfTrack, ...], first_point: tuple[float, float, int]
) -> HdfTrack | None:
    """Finds the HDF5 track that matches a LILA metadata track.

    Matches on the box centre at the first point's frame, not on start and
    end frames, which are off by one in the metadata of older clips.

    Args:
        tracks: The clip's HDF5 tracks.
        first_point: `(x, y, frame)` of the metadata track's first point.

    Returns:
        Among the tracks with a box centred within `CENTRE_TOLERANCE_PX` of
        the point on that frame, the longest of those starting on that frame,
        else of those starting within one frame of it, else of all (the first
        in `tracks` on a tie); None if no track is centred there.
    """
    x0, y0, f0 = first_point
    centred = []
    for t in tracks:
        hit = t.regions[t.regions[:, 4] == int(f0)]
        if not len(hit):
            continue
        cx = (hit[0, 0] + hit[0, 2]) / 2
        cy = (hit[0, 1] + hit[0, 3]) / 2
        if (
            abs(cx - x0) < CENTRE_TOLERANCE_PX
            and abs(cy - y0) < CENTRE_TOLERANCE_PX
        ):
            centred.append(t)
    exact = [t for t in centred if int(t.regions[0, 4]) == int(f0)]
    near = [t for t in centred if abs(int(t.regions[0, 4]) - int(f0)) <= 1]
    best = None
    for t in exact or near or centred:
        if best is None or len(t.regions) > len(best.regions):
            best = t
    return best


def track_tags(
    clip: Clip, first_points: Sequence[tuple[float, float, int]]
) -> list[tuple[str, ...] | None]:
    """The raw human tags of the HDF5 track behind each metadata track.

    Args:
        clip: The clip, from `read_clip` (frames are not needed).
        first_points: `(x, y, frame)` of each metadata track's first point.

    Returns:
        Per point, the matched track's tags, or None if no track matches.
    """
    out = []
    for point in first_points:
        t = match_track(clip.tracks, point)
        out.append(None if t is None else t.human_tags)
    return out


def tag_labels(
    clip: Clip, first_points: Sequence[tuple[float, float, int]]
) -> list[str | None]:
    """Cacophony's own label for each metadata track, from the HDF5 tags.

    LILA's metadata collapses hierarchical tags ("bird/kiwi" becomes
    "bird"); the HDF5 file keeps them.

    Args:
        clip: The clip, from `read_clip` (frames are not needed).
        first_points: `(x, y, frame)` of each metadata track's first point.

    Returns:
        Per point, the class (`classes.track_class`) of the matched HDF5
        track's human tags, or None if no track matches or the tags are not
        a single modelled class.
    """
    return [
        None if tags is None else classes.track_class(tags)
        for tags in track_tags(clip, first_points)
    ]
