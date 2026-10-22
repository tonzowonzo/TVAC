"""Mean per-class recall, site bootstrap and Cacophony's published recalls."""

from collections.abc import Callable
from collections.abc import Sequence

import numpy as np

# Cacophony's published per-class recall (%) on the official test split and
# the % of each class's tracks their classifier left unidentified.
CACOPHONY_RECALL = {
    "bird": (82, 7),
    "cat": (64, 6),
    "deer": (31, 14),
    "dog": (47, 11),
    "false-positive": (97, 1),
    "hedgehog": (74, 6),
    "human": (74, 6),
    "kiwi": (78, 5),
    "leporidae": (80, 6),
    "mustelid": (58, 8),
    "penguin": (86, 4),
    "possum": (77, 7),
    "rodent": (87, 3),
    "sheep": (30, 16),
    "vehicle": (84, 4),
    "wallaby": (88, 4),
}


def mean_recall(
    labels: np.ndarray,
    pred: np.ndarray,
    classes: Sequence[int] | None = None,
    min_n: int = 1,
) -> float:
    """Mean per-class recall (balanced accuracy).

    Args:
        labels: True class indices.
        pred: Predicted class indices.
        classes: Classes to average over; default every class with at least
            `min_n` tracks. Classes absent from `labels` are skipped.
        min_n: Minimum tracks for a class to count when `classes` is None.

    Returns:
        Mean recall in [0, 1], or NaN if no class qualifies.
    """
    if classes is None:
        found, counts = np.unique(labels, return_counts=True)
        classes = found[counts >= min_n]
    recalls = [
        (pred[labels == c] == c).mean() for c in classes if (labels == c).any()
    ]
    return float(np.mean(recalls)) if recalls else float("nan")


def fold_insect(
    pred: np.ndarray, insect: int, false_positive: int
) -> np.ndarray:
    """Scores insect predictions as false-positive.

    Cacophony's published 16-class table has no insect class, and to a
    camera user an insect call is not a false alarm, so the 16-class
    comparison does not count it as an error on a false-positive track.
    The fold is applied to the output label, not the probabilities: the
    question is whether a call is a false alarm, not how a 16-class model
    would have split the probability mass.

    Args:
        pred: Predicted class indices.
        insect: Index of the insect class.
        false_positive: Index of the false-positive class.

    Returns:
        A copy of `pred` with `insect` replaced by `false_positive`.
    """
    return np.where(pred == insect, false_positive, pred)


def cacophony_mean(best_case: bool = False) -> float:
    """Cacophony's 16-class mean recall (%).

    Args:
        best_case: Recall over only the tracks they did not leave
            unidentified.

    Returns:
        The mean, in percent.
    """
    vals = [
        r / (1 - u / 100) if best_case else r
        for r, u in CACOPHONY_RECALL.values()
    ]
    return float(np.mean(vals))


def site_bootstrap(
    sites: np.ndarray, n: int = 300, seed: int = 1
) -> list[np.ndarray]:
    """Index resamples that draw whole sites with replacement.

    A resample can miss a class held by few sites; `mean_recall` then
    averages over the classes present.

    Args:
        sites: Site per row.
        n: Number of resamples.
        seed: Random seed.

    Returns:
        Row-index arrays, one per resample.
    """
    unique = np.unique(sites)
    rows = {s: np.where(sites == s)[0] for s in unique}
    rng = np.random.default_rng(seed)
    return [
        np.concatenate([rows[s] for s in rng.choice(unique, len(unique))])
        for _ in range(n)
    ]


def paired_delta(
    stat: Callable[[np.ndarray], float],
    other: Callable[[np.ndarray], float],
    resamples: list[np.ndarray],
) -> tuple[float, float]:
    """95% interval of `stat` − `other` over the same resamples.

    Args:
        stat: Score of the first model on a resample's row indices.
        other: Score of the second model.
        resamples: Output of `site_bootstrap`.

    Returns:
        (2.5th, 97.5th) percentiles, ignoring NaN resamples.
    """
    d = [stat(i) - other(i) for i in resamples]
    return float(np.nanpercentile(d, 2.5)), float(np.nanpercentile(d, 97.5))
