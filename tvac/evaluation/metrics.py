"""Per-class scores, site bootstrap and Cacophony's published recalls."""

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
    if not len(labels):
        return float("nan")
    if labels.min() >= 0:
        n_classes = int(labels.max()) + 1
        n_true = np.bincount(labels, minlength=n_classes)
        hit = np.bincount(labels[pred == labels], minlength=n_classes)
        if classes is None:
            keep = np.flatnonzero(n_true >= min_n)
        else:
            cls = np.asarray(classes, dtype=int)
            keep = cls[(cls >= 0) & (cls < n_classes)]
            keep = keep[n_true[keep] > 0]
        return (
            float((hit[keep] / n_true[keep]).mean())
            if len(keep)
            else float("nan")
        )
    cls_list: Sequence[int] | np.ndarray
    if classes is None:
        found, counts = np.unique(labels, return_counts=True)
        cls_list = found[counts >= min_n]
    else:
        cls_list = classes
    recalls = [
        (pred[labels == c] == c).mean() for c in cls_list if (labels == c).any()
    ]
    return float(np.mean(recalls)) if recalls else float("nan")


def macro_scores(
    labels: np.ndarray,
    pred: np.ndarray,
    classes: Sequence[int] | None = None,
    min_n: int = 1,
) -> tuple[float, float, float]:
    """Mean per-class precision, recall and F1.

    Classes are chosen as in `mean_recall`; a class nothing is predicted as
    has precision 0. Calls of classes outside them only cost recall.

    Returns:
        (precision, recall, F1) in [0, 1], or NaNs if no class qualifies.
    """
    if not len(labels):
        return float("nan"), float("nan"), float("nan")
    if labels.min() >= 0:
        n_classes = int(max(labels.max(), pred.max())) + 1
        n_true = np.bincount(labels, minlength=n_classes)
        hit = np.bincount(labels[pred == labels], minlength=n_classes)
        n_pred = np.bincount(pred[pred >= 0], minlength=n_classes)
        if classes is None:
            keep = np.flatnonzero(n_true >= min_n)
        else:
            cls = np.asarray(classes, dtype=int)
            keep = cls[(cls >= 0) & (cls < n_classes)]
            keep = keep[n_true[keep] > 0]
        if not len(keep):
            return float("nan"), float("nan"), float("nan")
        h = hit[keep]
        p = np.divide(
            h, n_pred[keep], out=np.zeros(len(keep)), where=n_pred[keep] > 0
        )
        r = h / n_true[keep]
        total = p + r
        f1 = np.divide(
            2 * p * r, total, out=np.zeros(len(keep)), where=total > 0
        )
        return float(p.mean()), float(r.mean()), float(f1.mean())
    cls_list: Sequence[int] | np.ndarray
    if classes is None:
        found, counts = np.unique(labels, return_counts=True)
        cls_list = found[counts >= min_n]
    else:
        cls_list = classes
    rows: list[tuple[float, float, float]] = []
    for c in cls_list:
        n_true = (labels == c).sum()
        if not n_true:
            continue
        hit = ((pred == c) & (labels == c)).sum()
        n_pred = (pred == c).sum()
        pr = float(hit / n_pred) if n_pred else 0.0
        rc = float(hit / n_true)
        rows.append((pr, rc, 2 * pr * rc / (pr + rc) if hit else 0.0))
    if not rows:
        return float("nan"), float("nan"), float("nan")
    p_mean, r_mean, f1_mean = np.mean(rows, axis=0)
    return float(p_mean), float(r_mean), float(f1_mean)


def fold_insect(
    pred: np.ndarray, insect: int, false_positive: int
) -> np.ndarray:
    """Scores insect predictions as false-positive.

    For comparison with Cacophony's 16-class table, which has no insect
    class. Applied to predicted labels, not probabilities.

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
    order = np.argsort(sites, kind="stable")
    unique, starts = np.unique(sites[order], return_index=True)
    groups = np.split(order, starts[1:]) if len(unique) else []
    rows = dict(zip(unique.tolist(), groups, strict=True))
    rng = np.random.default_rng(seed)
    return [
        np.concatenate([rows[s] for s in rng.choice(unique, len(unique))])
        for _ in range(n)
    ]


def interval(
    stat: Callable[[np.ndarray], float], resamples: list[np.ndarray]
) -> tuple[float, float]:
    """95% interval of `stat` over resamples.

    Args:
        stat: Score on a resample's row indices.
        resamples: Output of `site_bootstrap`.

    Returns:
        (2.5th, 97.5th) percentiles, ignoring NaN resamples.
    """
    values = [stat(i) for i in resamples]
    return (
        float(np.nanpercentile(values, 2.5)),
        float(np.nanpercentile(values, 97.5)),
    )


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
    return interval(lambda i: stat(i) - other(i), resamples)
