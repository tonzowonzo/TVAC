"""Clip- and visit-level scores: which species a camera user is told about.

A clip's truth is the set of classes among its tracks' labels other than
false-positive and insect, and a system's answer is the set of such classes
it called on them. A visit chains a camera's clips while each starts within
ten minutes of the previous one's start, after Cacophony's visit rule (which
counts from the previous recording's end). See docs/results.md, "Clip and
visit level".

These visits are for scoring. Visit smoothing (`tvac.fusion.pooling`) has
its own neighbourhood: clips of a site that start within five minutes.
"""

from collections.abc import Sequence

import numpy as np
import pandas as pd

VISIT_GAP_S = 600


def visit_ids(
    units: np.ndarray,
    clips: np.ndarray,
    starts: np.ndarray,
    gap_s: float = VISIT_GAP_S,
) -> np.ndarray:
    """A visit per track.

    Args:
        units: Camera unit per track (`tvac.evaluation.cameras`).
        clips: Clip id per track.
        starts: Clip start per track, seconds; NaN where unknown.
        gap_s: Longest gap between the starts of consecutive clips of a
            visit.

    Returns:
        int64 visit index per track. A clip with no start time is a visit
        of its own.
    """
    table = pd.DataFrame({"unit": units, "clip": clips, "t": starts})
    per_clip = table.groupby("clip", sort=False).first()
    per_clip = per_clip.sort_values(["unit", "t", "clip"])
    t = per_clip["t"].to_numpy(dtype=float)
    unit = per_clip["unit"].to_numpy()
    new = np.ones(len(per_clip), bool)
    new[1:] = (
        (unit[1:] != unit[:-1])
        | ~np.isfinite(t[1:])
        | ~np.isfinite(t[:-1])
        | (t[1:] - t[:-1] > gap_s)
    )
    visit = pd.Series(np.cumsum(new) - 1, index=per_clip.index)
    return visit.loc[np.asarray(clips)].to_numpy(dtype=np.int64)


def _sets(
    index: np.ndarray, n_groups: int, classes_of: np.ndarray, n_classes: int
) -> np.ndarray:
    """Whether each group has a track of each class: bool (groups, classes)."""
    out = np.zeros((n_groups, n_classes), bool)
    out[index, classes_of] = True
    return out


def group_sets(
    groups: np.ndarray,
    labels: np.ndarray,
    pred: np.ndarray,
    n_classes: int,
    ignored: Sequence[int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-group boolean truth and call matrices, with `ignored` cleared.

    Returns:
        `(unique_groups, truth, called)`, where `truth` and `called` are
        bool arrays of shape `(len(unique_groups), n_classes)`.

    Raises:
        ValueError: If a label or call is not a class index.
    """
    for name, values in (("labels", labels), ("calls", pred)):
        if len(values) and not (0 <= values.min() <= values.max() < n_classes):
            raise ValueError(f"{name} outside the {n_classes} classes")
    unique, index = np.unique(groups, return_inverse=True)
    n_groups = len(unique)
    truth = _sets(index, n_groups, labels, n_classes)
    called = _sets(index, n_groups, pred, n_classes)
    truth[:, list(ignored)] = False
    called[:, list(ignored)] = False
    return unique, truth, called


def scores_from_sets(
    truth: np.ndarray, called: np.ndarray
) -> dict[str, float | int]:
    """Computes `set_scores` from pre-built `(groups, classes)` bool arrays."""
    present = truth.any(0)
    hit = (truth & called).sum(0)[present]
    n_true = truth.sum(0)[present]
    n_called = called.sum(0)[present]
    recall = hit / n_true
    precision = np.divide(
        hit, n_called, out=np.zeros(len(hit)), where=n_called > 0
    )
    total = precision + recall
    f1 = np.divide(
        2 * precision * recall, total, out=np.zeros(len(hit)), where=total > 0
    )
    empty = ~truth.any(1)

    def percent(values: np.ndarray) -> float:
        return 100 * float(values.mean()) if len(values) else float("nan")

    return {
        "recall": percent(recall),
        "precision": percent(precision),
        "f1": percent(f1),
        "empty_reported_empty": percent(~called[empty].any(1)),
        "exactly_right": percent((truth == called).all(1)),
        "groups": len(truth),
        "empty": int(empty.sum()),
    }


def set_scores(
    groups: np.ndarray,
    labels: np.ndarray,
    pred: np.ndarray,
    n_classes: int,
    ignored: Sequence[int],
) -> dict[str, float | int]:
    """Scores the class sets reported per group (clip or visit).

    Recall, precision and F1 are per class over groups, then averaged over
    the classes some group truly holds; a class never called has precision
    0. A group is empty when all its tracks' labels are `ignored` ones.

    Args:
        groups: Group (clip or visit) per track.
        labels: True class per track.
        pred: Called class per track.
        n_classes: Number of classes.
        ignored: Classes that are not reported (false-positive, insect).

    Returns:
        `recall`, `precision` and `f1` in percent (NaN if no class
        occurs), `empty_reported_empty` and `exactly_right` in percent
        (NaN without such groups), `groups` and `empty`, the counts.

    Raises:
        ValueError: If a label or call is not a class index (an unlabelled
            track, or a system's abstention, must be left out or mapped
            to an ignored class first).
    """
    _, truth, called = group_sets(groups, labels, pred, n_classes, ignored)
    return scores_from_sets(truth, called)
