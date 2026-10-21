"""Transfers human track labels from Cacophony's tracks onto new tracks.

Rules, for each new track, in order:

* `animal`: overlaps human-labelled animal tracks of one class on at least
  `COVER` of its frames → that class (`conflict` if several classes).
* `clip-animal` / `fp` / `fp-but-hot`: overlaps only false-positive tracks.
  If it is hot and the clip's human label names exactly one animal, it takes
  that animal; if it is cold or the clip names none, false-positive;
  otherwise (hot, several animals named) excluded.
* `new-fp`: overlaps nothing, the clip names no animal and it is not hot.
* `other` / `unmatched`: everything else, excluded.
"""

import dataclasses
from collections.abc import Iterable

import numpy as np

from tvac.data import classes
from tvac.data import crops
from tvac.data import hdf5

COVER = 0.5
IOU = 0.3
NEAR_PX = 5.0
HOT_K = 1.0
HOT_SAMPLES = 24
EXCLUDED = "unlabelled"


@dataclasses.dataclass(frozen=True, eq=False)
class LabelledTrack:
    """An original Cacophony track with its mapped human label.

    Attributes:
        id: Cacophony track id.
        regions: int64 boxes (n, 7).
        label: Mapped class or tag; "ambiguous" if the tags map to several,
            "untagged" if there are none.
    """

    id: int
    regions: np.ndarray
    label: str


@dataclasses.dataclass(frozen=True)
class Transfer:
    """The label given to one new track.

    Attributes:
        label: Class, or `EXCLUDED`.
        rule: Which rule decided it.
        cover: Largest fraction of the track's frames on a matching track.
        hot_k: The track's heat (K, from `hotness`); NaN if no frames were
            given, 0.0 if none of its boxes is inside the clip.
    """

    label: str
    rule: str
    cover: float
    hot_k: float


def labelled_tracks(clip: hdf5.Clip) -> list[LabelledTrack]:
    """The clip's original tracks with mapped human labels, in file order."""
    out = []
    for t in clip.tracks:
        tags = {classes.map_tag(tag) for tag in t.human_tags}
        if len(tags) == 1:
            (label,) = tags
        else:
            label = "ambiguous" if tags else "untagged"
        out.append(LabelledTrack(t.id, t.regions, label))
    return out


def frame_match(a: np.ndarray, b: np.ndarray) -> float:
    """Fraction of a's boxes overlapped by b's box on the same frame.

    Boxes overlap at IoU ≥ `IOU` or with centres within `NEAR_PX`, so tiny
    boxes still match.
    """
    by_frame = {int(r[4]): r for r in b}
    hit = 0
    for r in a:
        o = by_frame.get(int(r[4]))
        if o is None:
            continue
        ix = max(0, min(r[2], o[2]) - max(r[0], o[0]))
        iy = max(0, min(r[3], o[3]) - max(r[1], o[1]))
        inter = ix * iy
        union = (r[2] - r[0]) * (r[3] - r[1]) + (o[2] - o[0]) * (o[3] - o[1])
        union -= inter
        dx = (r[0] + r[2] - o[0] - o[2]) / 2
        dy = (r[1] + r[3] - o[1] - o[3]) / 2
        near = np.hypot(dx, dy) <= NEAR_PX
        hit += (union > 0 and inter / union >= IOU) or near
    return hit / max(len(a), 1)


def hotness(regions: np.ndarray, thermals: np.ndarray, scale: float) -> float:
    """Median box heat (K above frame median) over `HOT_SAMPLES` boxes.

    Args:
        regions: Track boxes.
        thermals: Raw frames.
        scale: Raw units per kelvin.

    Returns:
        The median, or 0.0 if no box is inside the clip.
    """
    n = min(HOT_SAMPLES, len(regions))
    idx = np.linspace(0, len(regions) - 1, n).round().astype(int)
    v = []
    for x1, y1, x2, y2, frame in regions[idx, :5]:
        if frame >= thermals.shape[0]:
            continue
        f = thermals[frame].astype(np.float32)
        box = crops.box_pixels(f, x1, y1, x2, y2)
        if box.size:
            v.append((box.max() - np.median(f)) / scale)
    return float(np.median(v)) if v else 0.0


def transfer(
    new_tracks: Iterable[np.ndarray],
    old: list[LabelledTrack],
    clip_animals: set[str],
    thermals: np.ndarray | None = None,
    scale: float = 100.0,
) -> list[Transfer]:
    """Labels new tracks from the clip's original labelled tracks.

    Args:
        new_tracks: Box arrays of the new tracks.
        old: Original tracks, from `labelled_tracks`.
        clip_animals: Animal classes named by the clip's human label.
        thermals: Raw frames for heat; without them heat is NaN and only
            the overlap rules apply.
        scale: Raw units per kelvin.

    Returns:
        One `Transfer` per new track.
    """
    out = []
    for nt in new_tracks:
        covers = [(frame_match(nt, o.regions), o.label) for o in old]
        animal = [
            (c, label)
            for c, label in covers
            if label in classes.ANIMALS and c >= COVER
        ]
        fp = [
            (c, label)
            for c, label in covers
            if label == "false-positive" and c >= COVER
        ]
        other = [
            (c, label)
            for c, label in covers
            if label not in classes.ANIMALS
            and label != "false-positive"
            and c >= COVER
        ]
        hot = hotness(nt, thermals, scale) if thermals is not None else np.nan
        if animal:
            cover, label = max(animal)
            if len({lab for _, lab in animal}) == 1:
                res = (label, "animal", cover)
            else:
                res = (EXCLUDED, "conflict", cover)
        elif fp and not other:
            cover = max(fp)[0]
            if hot >= HOT_K and len(clip_animals) == 1:
                res = (next(iter(clip_animals)), "clip-animal", cover)
            elif hot < HOT_K or not clip_animals:
                res = ("false-positive", "fp", cover)
            else:
                res = (EXCLUDED, "fp-but-hot", cover)
        elif (
            not any(c >= COVER for c, _ in covers)
            and not clip_animals
            and (np.isnan(hot) or hot < HOT_K)
        ):
            res = ("false-positive", "new-fp", 0.0)
        else:
            cover = max([c for c, _ in covers], default=0.0)
            res = (EXCLUDED, "other" if other else "unmatched", cover)
        label, rule, cover = res
        out.append(Transfer(label=label, rule=rule, cover=cover, hot_k=hot))
    return out
