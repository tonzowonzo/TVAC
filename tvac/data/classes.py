"""Modelled classes and Cacophony's tag-to-class mapping."""

import functools
import json
import types
from collections.abc import Iterable
from collections.abc import Mapping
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
# Every class a track can have other than a tracking failure.
ANIMALS = frozenset(CLASSES) - {"false-positive"}


@functools.cache
def regroup() -> Mapping[str, str]:
    """Returns Cacophony's tag-to-class mapping.

    Generated from `get_mappings` in Cacophony's classifier-pipeline, e.g.
    rat and mouse map to rodent, stoat and ferret to mustelid.
    """
    path = resources.files("tvac.data").joinpath("cacophony_regroup.json")
    return types.MappingProxyType(json.loads(path.read_text()))


def map_tag(tag: str) -> str:
    """Maps one Cacophony tag to its class, or returns it unchanged."""
    return regroup().get(tag, tag)


def track_class(tags: Iterable[str]) -> str | None:
    """Maps a track's human tags to a single modelled class.

    Args:
        tags: The raw human tags on one track.

    Returns:
        The class, or None if the tags map to several classes, to an
        unmodelled class, or there are no tags.
    """
    mapped = {map_tag(t) for t in tags}
    if len(mapped) != 1:
        return None
    (label,) = mapped
    return label if label in CLASSES else None
