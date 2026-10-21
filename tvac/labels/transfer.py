"""Transfers human track labels from Cacophony's tracks onto new tracks.

Rules, for each new track, in order (`Rules` switches the v2 changes):

* `animal`: overlaps human-labelled animal tracks of one class on at least
  `COVER` of its frames → that class (`conflict` if several classes).
  v2: a cold piece cut off a longer track is excluded instead
  (`animal-cold`), and cover counts frames matched by any track of a class,
  so merged fragments keep it.
* `clip-animal` / `fp` / `fp-but-hot`: overlaps only false-positive tracks.
  If it is hot and the clip's human label names exactly one animal, it takes
  that animal; if it is cold or the clip names none, false-positive;
  otherwise (hot, several animals named) excluded. v2 keeps it a false
  positive when the species is one heat says nothing about
  (`fp-no-heat-evidence`, insects), and asks the full-frame animal-ness
  probe: rejected → false-positive (`clip-animal-rejected`), no evidence →
  excluded (`clip-animal-unverified`). An optional block on flips while the
  species is already tracked at the same time (`fp-species-tracked`) was
  tested and is off: it removed second individuals and duplicate tracks.
* `new-fp`: overlaps nothing, the clip names no animal and it is not hot.
* `other` / `unmatched`: everything else, excluded.
"""

import dataclasses
from collections.abc import Iterable
from collections.abc import Sequence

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


@dataclasses.dataclass(frozen=True)
class Rules:
    """A version of the transfer rules.

    Attributes:
        version: Name stored in the ledger.
        cover_per_class: Cover counts frames matched by any track of a class
            (v1: the best single track).
        exclude_cold_tails: Cold pieces cut off a longer animal track are
            excluded; whole tracks keep their label.
        cold_ok: Classes never excluded for being cold (insects sit at
            ambient temperature).
        block_tracked_species: No false-positive → animal flip while an
            `animal` piece of that species overlaps it in time.
        flip_classes: Classes a false-positive → animal flip may assign.
        min_animalness: Animal-ness a flip needs; None skips the check.
    """

    version: str = "v1"
    cover_per_class: bool = False
    exclude_cold_tails: bool = False
    cold_ok: frozenset[str] = frozenset({"insect"})
    block_tracked_species: bool = False
    flip_classes: frozenset[str] = classes.ANIMALS
    min_animalness: float | None = None


RULES_V1 = Rules()
RULES_V2 = Rules(
    version="v2",
    cover_per_class=True,
    exclude_cold_tails=True,
    flip_classes=classes.ANIMALS - {"insect"},
    min_animalness=0.5,
)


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
        cover: Largest fraction of the track's frames matched by one
            original track (v1) or by any track of one class (v2).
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


def frame_hits(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Which of a's boxes are overlapped by b's box on the same frame.

    Boxes overlap at IoU ≥ `IOU` or with centres within `NEAR_PX`, so tiny
    boxes still match.
    """
    by_frame = {int(r[4]): r for r in b}
    hits = np.zeros(len(a), bool)
    for i, r in enumerate(a):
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
        hits[i] = (union > 0 and inter / union >= IOU) or near
    return hits


def frame_match(a: np.ndarray, b: np.ndarray) -> float:
    """Fraction of a's boxes overlapped by b's box on the same frame."""
    return float(frame_hits(a, b).mean()) if len(a) else 0.0


def _covers(
    nt: np.ndarray, old: list[LabelledTrack], per_class: bool
) -> list[tuple[float, str]]:
    if not per_class:
        return [(frame_match(nt, o.regions), o.label) for o in old]
    hits: dict[str, np.ndarray] = {}
    for o in old:
        h = frame_hits(nt, o.regions)
        hits[o.label] = hits[o.label] | h if o.label in hits else h
    return [
        (float(h.mean()) if len(h) else 0.0, lab) for lab, h in hits.items()
    ]


def _overlaps_in_time(a: np.ndarray, b: np.ndarray) -> bool:
    return a[0, 4] <= b[-1, 4] and b[0, 4] <= a[-1, 4]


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
    rules: Rules = RULES_V1,
    animalness: Sequence[float] | None = None,
    cut_off: Sequence[bool] | None = None,
) -> list[Transfer]:
    """Labels new tracks from the clip's original labelled tracks.

    Args:
        new_tracks: Box arrays of the new tracks.
        old: Original tracks, from `labelled_tracks`.
        clip_animals: Animal classes named by the clip's human label.
        thermals: Raw frames for heat; without them heat is NaN and only
            the overlap rules apply.
        scale: Raw units per kelvin.
        rules: Rule version.
        animalness: Full-frame animal-ness per new track (NaN if unknown);
            needed when `rules.min_animalness` is set.
        cut_off: Per new track, whether repair cut it off a longer original
            track; needed when `rules.exclude_cold_tails` is set.

    Returns:
        One `Transfer` per new track.

    Raises:
        ValueError: If the rules need animal-ness or cut-off flags and none
            are given.
    """
    new_tracks = list(new_tracks)
    if rules.min_animalness is not None and animalness is None:
        raise ValueError(f"rules {rules.version} need animal-ness")
    if rules.exclude_cold_tails and cut_off is None:
        raise ValueError(f"rules {rules.version} need cut-off flags")
    cut_off = cut_off if cut_off is not None else [False] * len(new_tracks)
    first = [
        _first_pass(nt, old, clip_animals, thermals, scale, rules, cut)
        for nt, cut in zip(new_tracks, cut_off, strict=True)
    ]
    tracked = [
        (nt, t.label)
        for nt, t in zip(new_tracks, first, strict=True)
        if t.rule == "animal"
    ]
    out = []
    for i, (nt, t) in enumerate(zip(new_tracks, first, strict=True)):
        if t.rule == "clip-animal":
            t = _check_flip(nt, t, tracked, rules, animalness, i)
        out.append(t)
    return out


def _first_pass(
    nt: np.ndarray,
    old: list[LabelledTrack],
    clip_animals: set[str],
    thermals: np.ndarray | None,
    scale: float,
    rules: Rules,
    cut: bool,
) -> Transfer:
    covers = _covers(nt, old, rules.cover_per_class)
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
        if len({lab for _, lab in animal}) > 1:
            res = (EXCLUDED, "conflict", cover)
        elif (
            rules.exclude_cold_tails
            and cut
            and hot < HOT_K
            and label not in rules.cold_ok
        ):
            res = (EXCLUDED, "animal-cold", cover)
        else:
            res = (label, "animal", cover)
    elif fp and not other:
        cover = max(fp)[0]
        if hot >= HOT_K and len(clip_animals) == 1:
            (species,) = clip_animals
            if species in rules.flip_classes:
                res = (species, "clip-animal", cover)
            else:
                res = ("false-positive", "fp-no-heat-evidence", cover)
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
    return Transfer(label=label, rule=rule, cover=cover, hot_k=hot)


def _check_flip(
    nt: np.ndarray,
    t: Transfer,
    tracked: list[tuple[np.ndarray, str]],
    rules: Rules,
    animalness: Sequence[float] | None,
    i: int,
) -> Transfer:
    if rules.block_tracked_species and any(
        label == t.label and _overlaps_in_time(nt, other)
        for other, label in tracked
    ):
        return dataclasses.replace(
            t, label="false-positive", rule="fp-species-tracked"
        )
    if rules.min_animalness is None:
        return t
    a = animalness[i]
    if np.isnan(a):
        return dataclasses.replace(
            t, label=EXCLUDED, rule="clip-animal-unverified"
        )
    if a < rules.min_animalness:
        return dataclasses.replace(
            t, label="false-positive", rule="clip-animal-rejected"
        )
    return t
