"""Modelled classes and Cacophony's tag-to-class mapping."""

import functools
import json
import os
import pathlib
import types
from collections.abc import Iterable
from collections.abc import Mapping
from collections.abc import Sequence
from importlib import resources

CACOPHONY_CLASSES = (
    "bird",
    "cat",
    "deer",
    "dog",
    "false-positive",
    "hedgehog",
    "human",
    "kiwi",
    "leporidae",
    "mustelid",
    "penguin",
    "possum",
    "rodent",
    "sheep",
    "vehicle",
    "wallaby",
)
CLASSES = tuple(sorted((*CACOPHONY_CLASSES, "insect")))
ANIMALS = frozenset(CLASSES) - {"false-positive"}
V8_EXTRA_CLASSES = ("chicken", "weka")
CACOPHONY_V8_CLASSES = tuple(sorted((*CACOPHONY_CLASSES, *V8_EXTRA_CLASSES)))
V8_CLASSES = tuple(sorted((*CACOPHONY_V8_CLASSES, "insect")))


@functools.cache
def regroup() -> Mapping[str, str]:
    """Returns Cacophony's tag-to-class mapping.

    Generated from `get_mappings` in Cacophony's classifier-pipeline, e.g.
    rat and mouse map to rodent, stoat and ferret to mustelid.
    """
    path = resources.files("tvac.data").joinpath("cacophony_regroup.json")
    return types.MappingProxyType(json.loads(path.read_text()))


def map_tag(tag: str, *, preserve: Iterable[str] = ()) -> str:
    """Maps one Cacophony tag to its class, or returns it unchanged.

    Args:
        tag: Raw Cacophony human tag.
        preserve: Optional class names kept as-is instead of regrouping
            (e.g. `chicken` and `weka` in `V8_CLASSES`).
    """
    if tag in preserve:
        return tag
    return regroup().get(tag, tag)


def track_class(
    tags: Iterable[str],
    *,
    class_set: Sequence[str] = CLASSES,
) -> str | None:
    """Maps a track's human tags to a single modelled class.

    Args:
        tags: The raw human tags on one track.
        class_set: Target class vocabulary (`CLASSES` for 17-class LILA/v7,
            `V8_CLASSES` or `CACOPHONY_V8_CLASSES` for 18/19-class v8).

    Returns:
        The class, or None if the tags map to several classes, to an
        unmodelled class, or there are no tags.
    """
    allowed = frozenset(class_set)
    mapped = {map_tag(t, preserve=allowed) for t in tags}
    if len(mapped) != 1:
        return None
    (label,) = mapped
    return label if label in allowed else None


def for_run(run_dir: str | os.PathLike[str]) -> tuple[str, ...]:
    """Returns the class vocabulary for a run directory.

    Reads `<run_dir>/classes.json` when present (e.g. 19-class `V8_CLASSES`
    written by `scripts/prepare_cptv.py`), falling back to the 17-class
    `CLASSES` for LILA/v7 runs.
    """
    path = pathlib.Path(run_dir) / "classes.json"
    if path.is_file():
        return tuple(str(c) for c in json.loads(path.read_text()))
    return CLASSES


def by_count(n_classes: int) -> tuple[str, ...]:
    """Returns the standard class tuple matching an output head width."""
    if n_classes == len(CLASSES):
        return CLASSES
    if n_classes == len(V8_CLASSES):
        return V8_CLASSES
    if n_classes == len(CACOPHONY_V8_CLASSES):
        return CACOPHONY_V8_CLASSES
    if n_classes == len(CACOPHONY_CLASSES):
        return CACOPHONY_CLASSES
    raise ValueError(f"unsupported class count: {n_classes}")
