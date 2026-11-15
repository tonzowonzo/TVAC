"""How a split's calls are scored, shared by evaluate.py and compare.py."""

import numpy as np

from tvac.data import classes
from tvac.evaluation import metrics

CACOPHONY = tuple(classes.CLASSES.index(c) for c in metrics.CACOPHONY_RECALL)
INSECT = classes.CLASSES.index("insect")
FALSE_POSITIVE = classes.CLASSES.index("false-positive")


def on_cacophony(split: str) -> bool:
    """Whether `split` is the Cacophony split or one of its halves."""
    return split.startswith("cacophony")


def scored_calls(
    labels: np.ndarray, pred: np.ndarray, split: str
) -> tuple[np.ndarray, np.ndarray, list[int], np.ndarray]:
    """The labelled tracks of a split as its mean recall scores them.

    On the Cacophony split and its halves an insect call counts as
    false-positive and the mean is over Cacophony's 16 classes; elsewhere
    it is over the classes present.

    Args:
        labels: Class index per track, below 0 where unlabelled.
        pred: Called class index per track.
        split: Split name as evaluate.py reports it ("cacophony",
            "cacophony-dev", "cacophony-heldout", "ours").

    Returns:
        (labels, calls, classes averaged, mask of the labelled tracks).
    """
    keep = labels >= 0
    yt, pt = labels[keep], pred[keep]
    if on_cacophony(split):
        return (
            yt,
            metrics.fold_insect(pt, INSECT, FALSE_POSITIVE),
            list(CACOPHONY),
            keep,
        )
    return yt, pt, np.unique(yt).tolist(), keep


def without_insect_tracks(
    labels: np.ndarray, pred: np.ndarray, split: str
) -> tuple[np.ndarray, np.ndarray]:
    """Drops insect-labelled tracks on the Cacophony split, for precision.

    Cacophony's 16-class table has no insect class, so its insect tracks
    are left out of precision and F1 there.
    """
    if not on_cacophony(split):
        return labels, pred
    return labels[labels != INSECT], pred[labels != INSECT]
